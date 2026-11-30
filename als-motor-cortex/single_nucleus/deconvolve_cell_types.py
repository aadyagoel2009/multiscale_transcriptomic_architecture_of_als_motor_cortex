#!/usr/bin/env python3
"""Estimate bulk cell-type composition using the Pineda BA4 reference."""
from __future__ import annotations
import os
import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.optimize import nnls
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Anchor the Jet project root to its parent, never to the current working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
# These are the exact Ocean input paths used by the existing mapping pipeline.
BULK = (
    Path(
        os.environ.get(
            "ALS_BULK_DATA",
            Path(__file__).resolve().parents[1] / "data" / "Postmortem_Tissue_Core",
        )
    )
    .expanduser()
    .resolve()
)
NUCLEI = (
    Path(
        os.environ.get(
            "ALS_NUCLEUS_DATA",
            Path(__file__).resolve().parents[1] / "single_nucleus" / "data",
        )
    )
    .expanduser()
    .resolve()
)
# Both result folders stay under the Jet project root (NOT inside SCRIPT_DIR).
PREVIOUS = ROOT / "results_motor_cortex" / "single_nucleus_program_mapping"
OUTPUT = ROOT / "results_motor_cortex" / "cell_type_deconvolution"
TISSUE_FILES = [
    "BA4_Motor_Cortex_counts.csv",
    "Cortex_Motor_BA4_counts.csv",
    "Cortex_Motor_Unspecified_counts.csv",
    "Lateral_Motor_Cortex_counts.csv",
    "Medial_Motor_Cortex_counts.csv",
    "Motor_Cortex_counts.csv",
    "Motor_Cortex_Lateral_counts.csv",
    "Motor_Cortex_Medial_counts.csv",
    "Primary_Motor_Cortex_L_counts.csv",
    "Primary_Motor_Cortex_M_counts.csv",
]
CELL_TYPES = [
    "Excitatory",
    "Inhibitory",
    "Astrocytes",
    "Microglia",
    "Oligodendrocytes",
    "OPCs",
    "Vascular",
]
MIN_NUCLEI = 20
MIN_REFERENCE_DONORS = 4
MIN_MARKERS_PER_TYPE = 12
MAX_MARKERS_PER_TYPE = 80
LOG = logging.getLogger("deconvolution")


def fail(message):
    raise RuntimeError(message)


def clean_genes(values):
    idx = pd.Index(values).astype(str).str.strip().str.upper()
    # Retain literal gene symbols; never strip suffixes without a verified mapping.
    return idx


def cell_category(cell_class, cell_type):
    c, t = str(cell_class).strip().lower(), str(cell_type).strip().lower()
    if c == "ex":
        return "Excitatory"
    if c == "in":
        return "Inhibitory"
    if c == "glia":
        return {
            "astro": "Astrocytes",
            "micro": "Microglia",
            "oligo": "Oligodendrocytes",
            "opc": "OPCs",
        }.get(t)
    if c == "vasc" and t in {"endo", "mural", "fibro"}:
        return "Vascular"
    # T cells / unknown types are explicitly omitted, never silently put into vascular.
    return None


def build_metadata(long_df, samples):
    # Only inspect relevant columns: original long_df can be millions of rows.
    use = ["patient_id", "data_file_id", "tissue"]
    missing = [x for x in use if x not in long_df]
    if missing:
        fail(f"Original long_df lacks {missing}; cannot verify donors/region.")
    names = ["sample_id"] + use if "sample_id" in long_df else use
    meta = long_df[names].drop_duplicates().copy()
    if "sample_id" not in meta:
        meta["sample_id"] = (
            meta.patient_id.astype(str) + "|" + meta.data_file_id.astype(str)
        )
    meta.sample_id = meta.sample_id.astype(str).str.strip()
    if meta.sample_id.duplicated().any():
        bad = meta.loc[meta.sample_id.duplicated(False), "sample_id"].head(5).tolist()
        fail(f"A bulk sample has conflicting donor/region metadata: {bad}")
    meta = meta.set_index("sample_id")
    if set(samples) != set(meta.index):
        missing = sorted(set(samples) - set(meta.index))
        fail(f"Bulk label/sample IDs not exactly matched to metadata: {missing[:5]}")
    meta = meta.loc[samples]
    if meta[["patient_id", "tissue"]].isna().any().any():
        fail("Some bulk samples have missing donor IDs or tissue annotations.")
    meta["donor"] = meta.patient_id.astype(str).str.strip()
    meta["tissue"] = meta.tissue.astype(str).str.strip()
    return meta[["donor", "tissue", "data_file_id"]]


def orient_matrix(df, samples, name):
    if not isinstance(df, pd.DataFrame):
        fail(f"{name} is not a pandas DataFrame.")
    row, col = pd.Index(df.index.map(str)), pd.Index(df.columns.map(str))
    if row.has_duplicates or col.has_duplicates:
        fail(f"Duplicated row/column IDs in {name}.")
    if set(col) == set(samples) and len(col) == len(samples):
        x = df.copy()
        x.columns = col
    elif set(row) == set(samples) and len(row) == len(samples):
        x = df.T.copy()
        x.columns = row
    else:
        fail(
            f"{name} does not match the exact {len(samples)} original sample IDs. "
            f"Rows: {list(row[:3])}; columns: {list(col[:3])}."
        )
    x = x.loc[:, samples]
    x.index = clean_genes(x.index)
    if x.index.str.startswith("ENSG").mean() > 0.5:
        fail(
            f"{name} contains Ensembl IDs. Use the ORIGINAL pipeline counts_symbol, not raw IDs."
        )
    x = x.loc[~x.index.isin(["", "NAN", "NONE"])].groupby(level=0, sort=False).sum()
    a = x.to_numpy(dtype=np.float64)
    if not np.isfinite(a).all() or (a < 0).any():
        fail(f"{name}: invalid counts.")
    return x


def load_bulk(root, bulk_dir):
    sys.path.insert(0, str(root))
    from load_data import build_data_multiindex_matrix
    from prepare_data import prepare_data_for_clustering

    labels = pd.read_csv(root / "results_motor_cortex/labels_k7.csv", index_col=0)
    k = next((c for c in ("cluster", "label", "subtype") if c in labels), None)
    if k is None:
        fail(f"No cluster column in labels_k7.csv: {list(labels)}")
    labels.index = labels.index.map(str)
    if labels.index.has_duplicates:
        fail("Duplicate sample IDs in labels_k7.csv")
    y = pd.to_numeric(labels[k], errors="raise").astype(int)
    if set(y.unique()) != set(range(1, 8)):
        fail(f"Expected C1-C7 labels; got {sorted(y.unique())}.")
    samples = y.index.tolist()
    LOG.info(
        "Loading original 10 bulk count files and original preprocessing; GSVA may take time."
    )
    long_df, counts, _ = build_data_multiindex_matrix(bulk_dir, TISSUE_FILES)
    meta = build_metadata(long_df, samples)
    del long_df
    prepared = prepare_data_for_clustering(counts)
    if not hasattr(prepared, "counts_symbol"):
        fail(
            "prepare_data output has no counts_symbol. Inspect original prepare_data.py; "
            "do not silently substitute logCPM or Ensembl counts."
        )
    symbol = orient_matrix(prepared.counts_symbol, samples, "original counts_symbol")
    paths = prepared.pathway_activity.T.copy()
    paths.index = paths.index.map(str)
    paths.columns = paths.columns.map(str)
    if paths.index.has_duplicates or paths.columns.has_duplicates:
        fail("Duplicate IDs in original GSVA matrix.")
    if set(paths.index) != set(samples) or len(paths) != len(samples):
        fail("Original GSVA sample IDs do not match original labels_k7.csv.")
    paths = paths.loc[samples].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(paths.to_numpy(dtype=float)).all():
        fail("Non-finite original GSVA values.")
    libraries = symbol.sum(axis=0).to_numpy(dtype=float)
    if (libraries <= 0).any():
        fail("Zero-count bulk samples.")
    bulk_cpm = symbol.to_numpy(dtype=np.float32) * (1e6 / libraries)[None, :]
    genes = pd.Index(symbol.index)
    del counts, prepared, symbol
    LOG.info(
        "Bulk ready: %s genes x %s samples; %s GSVA pathways.",
        len(genes),
        len(samples),
        paths.shape[1],
    )
    return genes, bulk_cpm, paths, y, meta


def load_pineda_reference(data_dir, inventory_file):
    if not inventory_file.is_file():
        fail(
            f"Missing existing audited inventory: {inventory_file}. "
            "Run the completed mapping audit first; do not invent donor/group labels."
        )
    inv = pd.read_csv(
        inventory_file, dtype={"sample_id": str, "donor": str, "group": str}
    )
    needed = {"sample_id", "donor", "group", "matrix_orientation", "gene_column"}
    if not needed.issubset(inv):
        fail(f"Inventory missing: {sorted(needed-set(inv.columns))}")
    if inv.sample_id.duplicated().any() or inv.donor.duplicated().any():
        fail("Expected exactly one validated BA4 sample per donor.")
    if len(inv) != 49 or inv.group.value_counts().to_dict() != {
        "ALS": 17,
        "C9ALS": 16,
        "PN": 16,
    }:
        fail("Audited inventory is not the expected 49-donor Pineda BA4 set.")
    if (
        "s01_region" not in inv
        or not inv.s01_region.astype(str).str.upper().eq("BA4").all()
    ):
        fail("Inventory does not certify all selected samples as BA4.")
    sum_ref = None
    reference_genes = None
    donor_counts = {
        group: np.zeros(len(CELL_TYPES), dtype=int) for group in ("PN", "ALL")
    }
    detected = None
    summary = []
    excluded = []
    for j, r in enumerate(inv.itertuples(index=False), 1):
        folder = data_dir / r.sample_id
        paths = [
            folder / "counts_fil.mtx",
            folder / "row_metadata.tsv",
            folder / "col_metadata.tsv",
        ]
        if not all(p.is_file() for p in paths):
            fail(f"Missing Pineda files for {r.sample_id}: {paths}")
        feat = pd.read_csv(paths[1], sep="\t", low_memory=False)
        ann = pd.read_csv(paths[2], sep="\t", low_memory=False)
        if r.gene_column not in feat:
            fail(f"Missing verified gene column {r.gene_column}: {paths[1]}")
        if not {"CellClass", "CellType"}.issubset(ann):
            fail(
                f"{paths[2]} has no direct CellClass/CellType; do not guess S03 mapping."
            )
        names = clean_genes(feat[r.gene_column])
        valid = ~names.isin(["", "NAN", "NONE"])
        if reference_genes is None:
            reference_genes = pd.Index(sorted(names[valid].unique()))
            if reference_genes.str.startswith("ENSG").mean() > 0.5:
                fail(
                    "Reference gene annotation appears Ensembl-only; gene symbols required."
                )
            sum_ref = {
                g: np.zeros((len(reference_genes), len(CELL_TYPES)), dtype=float)
                for g in ("PN", "ALL")
            }
            detected = {
                g: np.zeros((len(reference_genes), len(CELL_TYPES)), dtype=np.int32)
                for g in ("PN", "ALL")
            }
        else:
            if set(names[valid]) != set(reference_genes):
                fail(
                    f"Gene sets differ between Pineda samples: {r.sample_id}. "
                    "Verify downloaded matrices; do not align by assumed row positions."
                )
        gene_lookup = reference_genes.get_indexer(names)
        if (gene_lookup[valid] < 0).any():
            fail(f"Gene match failed: {r.sample_id}")
        ctype = np.array(
            [cell_category(c, t) for c, t in zip(ann.CellClass, ann.CellType)],
            dtype=object,
        )
        excluded.append(
            {
                "sample_id": r.sample_id,
                "excluded_nuclei": int(pd.isna(ctype).sum()),
                "total_nuclei": len(ctype),
            }
        )
        m = mmread(str(paths[0]))
        if not sparse.issparse(m):
            fail(f"Not a sparse count matrix: {paths[0]}")
        if r.matrix_orientation == "nucleus_by_gene":
            m = m.T
        elif r.matrix_orientation != "gene_by_nucleus":
            fail(f"Unknown verified matrix orientation: {r.matrix_orientation}")
        if m.shape != (len(feat), len(ann)):
            fail(
                f"Pineda matrix dimensions mismatch metadata: {r.sample_id}: {m.shape}"
            )
        m = m.tocsc()
        for z, label in enumerate(CELL_TYPES):
            ids = np.flatnonzero(ctype == label)
            summary.append(
                {
                    "sample_id": r.sample_id,
                    "donor": r.donor,
                    "group": r.group,
                    "cell_type": label,
                    "n_nuclei": int(len(ids)),
                    "used_in_reference": bool(len(ids) >= MIN_NUCLEI),
                }
            )
            if len(ids) < MIN_NUCLEI:
                continue
            vec = np.asarray(m[:, ids].sum(axis=1)).ravel()
            if not np.isfinite(vec).all() or (vec < 0).any():
                fail("Bad Pineda counts.")
            vec = np.bincount(
                gene_lookup[valid], weights=vec[valid], minlength=len(reference_genes)
            )
            lib = vec.sum()
            if lib <= 0:
                fail(f"Empty cell-type pseudobulk: {r.sample_id}, {label}")
            cpm = vec * (1e6 / lib)
            for g in ("PN", "ALL") if r.group == "PN" else ("ALL",):
                sum_ref[g][:, z] += cpm
                detected[g][:, z] += cpm >= 1
                donor_counts[g][z] += 1
        del m
        LOG.info("Pineda reference: %02d/49 %s (%s)", j, r.sample_id, r.group)
    for g in ("PN", "ALL"):
        if (donor_counts[g] < MIN_REFERENCE_DONORS).any():
            fail(
                f"Insufficient {g} reference donors for some classes: "
                f"{dict(zip(CELL_TYPES, donor_counts[g]))}"
            )
        sum_ref[g] = sum_ref[g] / donor_counts[g][None, :]
    return (
        reference_genes,
        sum_ref,
        detected,
        donor_counts,
        pd.DataFrame(summary),
        pd.DataFrame(excluded),
    )


def marker_selection(genes, ref, det, donors):
    # Only common bulk+reference genes may be markers. Marker selection is blind to C1-C7 labels.
    x = ref.loc[genes].to_numpy(dtype=float)
    detected = det.loc[genes].to_numpy(dtype=int)
    score = np.empty_like(x)
    for j in range(len(CELL_TYPES)):
        others = np.max(np.delete(x, j, axis=1), axis=1)
        score[:, j] = np.log2((x[:, j] + 1) / (others + 1))
    owner = np.argmax(score, axis=1)
    selected = []
    rows = []
    for j, label in enumerate(CELL_TYPES):
        valid = (
            (owner == j)
            & (x[:, j] >= 2)
            & (score[:, j] >= 0.5)
            & (detected[:, j] >= max(3, int(np.ceil(donors[j] * 0.25))))
        )
        candidates = np.flatnonzero(valid)
        candidates = candidates[np.argsort(-score[candidates, j])][
            :MAX_MARKERS_PER_TYPE
        ]
        if len(candidates) < MIN_MARKERS_PER_TYPE:
            fail(
                f"Only {len(candidates)} specific matched marker genes for {label}. "
                "Inspect reference and gene overlap; do not loosen thresholds silently."
            )
        for k in candidates:
            selected.append(k)
            rows.append(
                {
                    "gene": genes[k],
                    "marker_type": label,
                    "specificity_log2_vs_max_other": score[k, j],
                    "reference_CPM": x[k, j],
                    "donors_detected_CPM_ge_1": detected[k, j],
                }
            )
    marker = pd.DataFrame(rows)
    if marker.gene.duplicated().any():
        fail("Duplicate selected markers.")
    return marker


def fit_fractions(ref, bulk, marker, common_genes, reference_name):
    # Index matches already verified, and exactly the SAME selected markers for PN vs ALL.
    idx = pd.Index(common_genes).get_indexer(marker.gene)
    if (idx < 0).any():
        fail("Marker indexing failure.")
    a = ref.loc[marker.gene, CELL_TYPES].to_numpy(dtype=float)
    b = bulk[idx, :]
    weights = 1 / np.sqrt(np.maximum(a.mean(axis=1), 1))
    aw = a * weights[:, None]
    fractions = np.empty((b.shape[1], len(CELL_TYPES)))
    fits = []
    for i in range(b.shape[1]):
        target = b[:, i] * weights
        coefficients, _ = nnls(aw, target)
        if coefficients.sum() <= 0:
            fail(f"NNLS coefficients all zero for bulk sample index {i}")
        fractions[i] = coefficients / coefficients.sum()
        residual = target - aw @ coefficients
        den = np.sum((target - target.mean()) ** 2)
        r2 = 1 - np.sum(residual**2) / den if den > 0 else np.nan
        fits.append(
            {
                "reference": reference_name,
                "marker_R2": r2,
                "weighted_RMSE": float(np.sqrt(np.mean(residual**2))),
                "NNLS_coefficient_sum": float(coefficients.sum()),
            }
        )
    if not np.isfinite(fractions).all() or not np.allclose(
        fractions.sum(axis=1), 1, atol=1e-6
    ):
        fail("Invalid estimated fractions.")
    return fractions, pd.DataFrame(fits)


def design_matrix(meta, labels, proportions):
    # Drop a component because seven proportions sum to 1. Include recorded tissue,
    # NOT guessed sequencing batches or clinical covariates.
    region = pd.get_dummies(
        meta.tissue.astype(str), drop_first=True, dtype=float
    ).to_numpy()
    n = len(labels)
    base = np.column_stack([np.ones(n), region])
    comp = proportions[:, :-1]
    subtype = pd.get_dummies(labels.astype(int), drop_first=True, dtype=float)
    if subtype.shape[1] != 6:
        fail("Need all seven original subtypes for variance partition.")
    labels_matrix = subtype.to_numpy()
    return (
        base,
        np.column_stack([base, comp]),
        np.column_stack([base, labels_matrix]),
        np.column_stack([base, comp, labels_matrix]),
    )


def sse_fit(design, y):
    if np.linalg.matrix_rank(design) != design.shape[1]:
        fail(
            "Composition+subtype+recorded tissue design is rank-deficient; "
            "cannot separate effects. Inspect labels versus tissue and fractions."
        )
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    errors = y - design @ beta
    return np.sum(errors**2, axis=0), errors


def variance_partition(paths, meta, labels, frac):
    y = paths.to_numpy(dtype=np.float64)
    base, c, s, cs = design_matrix(meta, labels, frac)
    eb, _ = sse_fit(base, y)
    ec, errors_comp = sse_fit(c, y)
    es, _ = sse_fit(s, y)
    ecs, _ = sse_fit(cs, y)

    def partial(a, b):
        return np.where(a > 1e-12, np.clip((a - b) / a, 0, 1), np.nan)

    table = pd.DataFrame(
        {
            "pathway": paths.columns,
            "composition_R2_given_tissue": partial(eb, ec),
            "subtype_R2_given_tissue": partial(eb, es),
            "subtype_R2_given_tissue_and_composition": partial(ec, ecs),
            "composition_R2_given_tissue_and_subtype": partial(es, ecs),
            "baseline_residual_sum_squares": eb,
            "composition_adjusted_residual_sum_squares": ec,
        }
    )
    residual = pd.DataFrame(errors_comp, index=paths.index, columns=paths.columns)
    summary = pd.DataFrame(
        [
            {
                "n_pathways": len(table),
                "median_composition_R2_given_tissue": table.composition_R2_given_tissue.median(),
                "median_subtype_R2_given_tissue": table.subtype_R2_given_tissue.median(),
                "median_subtype_R2_given_tissue_and_composition": table.subtype_R2_given_tissue_and_composition.median(),
                "n_pathways_subtype_partial_R2_ge_0_1": int(
                    (table.subtype_R2_given_tissue_and_composition >= 0.1).sum()
                ),
                "interpretation": "Descriptive, in-sample, post-selection; NOT independent validation or significance.",
            }
        ]
    )
    return table, residual, summary


def plot_outputs(estimates, out):
    pct = (
        estimates.groupby("subtype")[CELL_TYPES]
        .mean()
        .reindex([f"C{i}" for i in range(1, 8)])
        * 100
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bottom = np.zeros(7)
    for col in CELL_TYPES:
        ax.bar(pct.index, pct[col], bottom=bottom, label=col, width=0.75)
        bottom += pct[col].to_numpy()
    ax.set_ylim(0, 100)
    ax.set_ylabel("Estimated relative RNA contribution (%)")
    ax.set_xlabel("Original bulk subtype (unchanged)")
    ax.set_title("Bulk sample deconvolution: PN single-nucleus reference")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "subtype_composition_stacked.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    im = ax.imshow(pct.T.to_numpy(), aspect="auto", cmap="viridis", vmin=0)
    ax.set_xticks(range(7), pct.index)
    ax.set_yticks(range(len(CELL_TYPES)), CELL_TYPES)
    ax.set_xlabel("Original bulk subtype")
    ax.set_title("Mean estimated RNA contribution by subtype")
    fig.colorbar(im, ax=ax, label="Estimated relative RNA contribution (%)")
    fig.tight_layout()
    fig.savefig(out / "subtype_composition_heatmap.png", dpi=220)
    plt.close(fig)


def main(args):
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out / "run.log"),
        ],
    )
    genes, bulk_cpm, paths, labels, meta = load_bulk(args.root, args.bulk_dir)
    ref_genes, refs, detected, nref, cell_qc, excluded = load_pineda_reference(
        args.nuclei, args.inventory
    )
    cell_qc.to_csv(out / "reference_donor_cell_type_counts.csv", index=False)
    excluded.to_csv(out / "excluded_reference_nuclei.csv", index=False)
    common = genes[genes.isin(ref_genes)]
    if common.size < 3000:
        fail(f"Only {len(common)} genes shared between bulk and reference.")
    bulk_cpm = bulk_cpm[genes.get_indexer(common), :]
    ref_frames = {
        g: pd.DataFrame(refs[g], index=ref_genes, columns=CELL_TYPES).loc[common]
        for g in ("PN", "ALL")
    }
    det_frame = pd.DataFrame(detected["PN"], index=ref_genes, columns=CELL_TYPES)
    markers = marker_selection(common, ref_frames["PN"], det_frame, nref["PN"])
    markers.to_csv(out / "PN_selected_marker_genes.csv", index=False)
    ref_frames["PN"].loc[markers.gene].to_csv(out / "PN_reference_marker_CPM.csv")
    ref_frames["ALL"].loc[markers.gene].to_csv(out / "ALL_reference_marker_CPM.csv")
    fits = {}
    for g in ("PN", "ALL"):
        f, qc = fit_fractions(ref_frames[g], bulk_cpm, markers, common, g)
        estimates = pd.DataFrame(f, columns=CELL_TYPES, index=labels.index)
        estimates.index.name = "sample_id"
        estimates.insert(0, "subtype", labels.map(lambda i: f"C{i}"))
        estimates.insert(0, "tissue", meta.tissue)
        estimates.insert(0, "donor", meta.donor)
        for col in qc:
            estimates[col] = qc[col].to_numpy()
        estimates.to_csv(out / f"bulk_estimates_{g}_reference.csv")
        fits[g] = (f, estimates)
    pn, est = fits["PN"]
    print("PN fit R2 distribution:", est.marker_R2.describe().to_dict())
    summary = est.groupby("subtype")[CELL_TYPES].agg(["mean", "std", "count"])
    summary.to_csv(out / "composition_by_subtype_PN_reference.csv")
    comparison = (fits["PN"][1][CELL_TYPES] - fits["ALL"][1][CELL_TYPES]).abs()
    comparison.to_csv(out / "PN_vs_ALL_reference_absolute_difference.csv")
    comparison.describe().to_csv(out / "PN_vs_ALL_reference_difference_summary.csv")
    vp, resid, global_summary = variance_partition(paths, meta, labels, pn)
    vp.to_csv(out / "pathway_variance_partition.csv", index=False)
    resid.to_csv(out / "GSVA_residuals_after_tissue_and_composition.csv")
    global_summary.to_csv(out / "descriptive_analysis_summary.csv", index=False)
    plot_outputs(est, out)
    report = {
        "n_bulk_samples": len(labels),
        "n_bulk_donors": int(meta.donor.nunique()),
        "n_shared_genes": len(common),
        "n_selected_markers": len(markers),
        "markers_per_cell_type": markers.marker_type.value_counts().to_dict(),
        "pineda_reference_donors": dict(zip(CELL_TYPES, map(int, nref["PN"]))),
        "all_reference_donors": dict(zip(CELL_TYPES, map(int, nref["ALL"]))),
        "bulk_regions": meta.tissue.value_counts().to_dict(),
        "bulk_subtypes": labels.value_counts().sort_index().to_dict(),
        "PN_marker_R2_median": float(est.marker_R2.median()),
        "PN_marker_R2_below_0_3": int((est.marker_R2 < 0.3).sum()),
        "warnings": [
            "Fractions are relative RNA contribution proxies, not measured cell counts.",
            "Source reference is BA4; original bulk includes several motor-cortex region labels.",
            "PN reference is small and cohort/processing factors may affect deconvolution.",
            "Genes selected using PN cell specificity only; no bulk subtype information used.",
            "Subtype variance partition is in-sample and post-selection, NOT independent validation.",
            "No P values because originally discovered subtype labels and pathway data are reused.",
            "T cells and unrecognized cell annotations excluded from the reference.",
            "Residualization does not establish cell-intrinsic expression; no re-clustering is done.",
        ],
    }
    (out / "run_summary.json").write_text(json.dumps(report, indent=2, default=str))
    LOG.info("FINISHED. Results in %s", out)
    LOG.info(
        "Key files: bulk_estimates_PN_reference.csv, pathway_variance_partition.csv, "
        "descriptive_analysis_summary.csv, subtype_composition_stacked.png"
    )


def check_paths(args):
    """Quick, read-only check of every input path before the full cluster run."""
    required_files = {
        "existing single-nucleus mapper": args.root
        / "figure_scripts"
        / "figure_03_localization.py",
        "existing single-nucleus runner": SCRIPT_DIR / "summarize_localization.py",
        "bulk loader": args.root / "load_data.py",
        "bulk preprocessing": args.root / "prepare_data.py",
        "original C1-C7 labels": args.root / "results_motor_cortex" / "labels_k7.csv",
        "audited BA4 sample inventory": args.inventory,
    }
    required_dirs = {
        "original Target ALS bulk data": args.bulk_dir,
        "Pineda BA4 nucleus data": args.nuclei,
    }
    missing = []
    print("Script directory:", SCRIPT_DIR)
    print("Project root:", args.root)
    for name, path in required_dirs.items():
        found = path.is_dir()
        print(f"{'OK' if found else 'MISSING'} {name}: {path}")
        if not found:
            missing.append(str(path))
    for name, path in required_files.items():
        found = path.is_file()
        print(f"{'OK' if found else 'MISSING'} {name}: {path}")
        if not found:
            missing.append(str(path))
    if args.bulk_dir.is_dir():
        for name in TISSUE_FILES:
            path = args.bulk_dir / name
            if not path.is_file():
                missing.append(str(path))
        print(
            f"Bulk input count files: {len(TISSUE_FILES) - sum(not (args.bulk_dir / name).is_file() for name in TISSUE_FILES)}/{len(TISSUE_FILES)} present"
        )
    if args.inventory.is_file() and args.nuclei.is_dir():
        sample_ids = pd.read_csv(
            args.inventory, usecols=["sample_id"], dtype=str
        ).sample_id
        for sample in sample_ids:
            folder = args.nuclei / sample
            for name in ("counts_fil.mtx", "row_metadata.tsv", "col_metadata.tsv"):
                path = folder / name
                if not path.is_file():
                    missing.append(str(path))
        print(
            f"Checked three required files for each of {len(sample_ids)} audited samples."
        )
    print("Output folder (created by the full run):", args.outdir)
    if missing:
        fail(
            "Input path check failed; missing inputs:\n  "
            + "\n  ".join(missing[:25])
            + ("\n  ..." if len(missing) > 25 else "")
        )
    print("PATH CHECK PASSED: all required inputs found.")


def self_test():
    # Sanity-check marker discovery and NNLS on an exactly specified synthetic mixture.
    rng = np.random.default_rng(7)
    n = 350
    g = pd.Index([f"GENE{i}" for i in range(n)])
    r = np.full((n, len(CELL_TYPES)), 3.0)
    for j in range(len(CELL_TYPES)):
        r[j * 50 : (j + 1) * 50, j] = 200.0
    ref = pd.DataFrame(r, index=g, columns=CELL_TYPES)
    det = pd.DataFrame(np.full_like(r, 16, dtype=int), index=g, columns=CELL_TYPES)
    m = marker_selection(g, ref, det, np.full(len(CELL_TYPES), 16))
    true = rng.dirichlet(np.full(len(CELL_TYPES), 3), size=35)
    bulk = r @ true.T
    actual, _ = fit_fractions(ref, bulk, m, g, "SYNTHETIC")
    error = np.max(np.abs(actual - true))
    assert len(m) == 350 and error < 1e-6, (len(m), error)
    y = np.column_stack([rng.normal(size=35) for _ in range(15)])
    meta = pd.DataFrame({"tissue": ["BA4"] * 18 + ["Lateral"] * 17})
    labels = pd.Series(np.tile(np.arange(1, 8), 5))
    _, _, result = variance_partition(pd.DataFrame(y), meta, labels, actual)
    assert int(result.n_pathways.iloc[0]) == 15
    assert all(cell_category("Glia", x) for x in ("Astro", "Micro", "Oligo", "OPC"))
    assert cell_category("Vasc", "T_Cell") is None
    print(
        f"SELF-TEST PASSED: {len(m)} markers; max synthetic fraction error {error:.3g}; "
        "variance partition + cell labels passed."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--bulk-dir", type=Path, default=BULK)
    p.add_argument("--nuclei", type=Path, default=NUCLEI)
    p.add_argument(
        "--inventory", type=Path, default=PREVIOUS / "qc/sample_inventory.csv"
    )
    p.add_argument("--outdir", type=Path, default=OUTPUT)
    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--check-paths",
        action="store_true",
        help="Verify all input paths and print output location; no analysis performed.",
    )
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.check_paths:
        check_paths(a)
    else:
        try:
            main(a)
        except Exception:
            a.outdir.mkdir(parents=True, exist_ok=True)
            (a.outdir / "last_error.txt").write_text(traceback.format_exc())
            raise
