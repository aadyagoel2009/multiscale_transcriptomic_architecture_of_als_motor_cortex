#!/usr/bin/env python3
"""Test donor-level program localization and the effect of shared C1/C3 genes."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figure_scripts import figure_03_localization as base

PROGRAMS = [f"C{i}" for i in range(1, 8)]
PRIMARY = [
    ("C7", "Ex", "Glia"),
    ("C7", "Ex", "Vasc"),
    ("C4", "Vasc", "Ex"),
    ("C4", "Glia", "Ex"),
]
OVERLAP_PARTS = ["C1_full", "C1_unique", "C1_C3_shared", "C3_unique", "C3_full"]
CLASS_ORDER = ["Ex", "In", "Glia", "Vasc"]
LOG = logging.getLogger("targeted_localization")


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=base.OUT,
        help="Existing single_nucleus_program_mapping results directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=base.NUCLEUS_DIR,
        help="Existing Pineda BA4 folder containing per-sample counts_fil.mtx.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="New output folder (default: RESULTS/targeted_validation).",
    )
    parser.add_argument(
        "--min-nuclei",
        type=int,
        default=None,
        help="Per-donor, per-population threshold (default: original run config, usually 20).",
    )
    parser.add_argument(
        "--min-donors",
        type=int,
        default=6,
        help="Minimum paired donors for formal exploratory tests (default 6).",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=5000,
        help="Donor-level bootstrap replicates for paired mean 95%% CIs.",
    )
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument(
        "--only-localization",
        action="store_true",
        help="Run first check only; does not read original nucleus matrices.",
    )
    return parser.parse_args()


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    LOG.info("Saved %s (%d rows)", path, len(frame))


def donor_id(frame):
    frame = frame.copy()
    frame["donor"] = frame["donor"].astype(str).str.strip()
    if frame["donor"].eq("").any() or frame["donor"].eq("nan").any():
        raise RuntimeError(
            "Missing donor IDs; refusing to use nuclei as independent observations."
        )
    return frame


def load_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError("Missing completed-pipeline input: " + str(path))
    data = pd.read_csv(path, dtype={"donor": str, "sample_id": str}, low_memory=False)
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise RuntimeError(f"{path}: missing required columns {missing}")
    if "donor" in required:
        data = donor_id(data)
    return data


def check_groups(data):
    grouped = data.groupby("donor", dropna=False)["group"].nunique(dropna=False)
    if (grouped != 1).any():
        raise RuntimeError(
            "Conflicting disease-group labels for donor(s): "
            + ", ".join(grouped[grouped != 1].index)
        )


def wilcoxon_bootstrap(differences, min_donors, n_boot, seed):
    d = np.asarray(differences, dtype=float)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Paired differences must be nonempty, finite and donor-level.")
    n = len(d)
    rng = np.random.default_rng(seed)
    # Resample DONORS, not nuclei. Chunk to avoid allocating a giant matrix.
    replicate_means = np.empty(n_boot, dtype=float)
    offset = 0
    while offset < n_boot:
        chunk = min(512, n_boot - offset)
        ids = rng.integers(0, n, size=(chunk, n))
        replicate_means[offset : offset + chunk] = d[ids].mean(axis=1)
        offset += chunk
    lo, hi = np.quantile(replicate_means, [0.025, 0.975])
    p = np.nan
    status = "DESCRIPTIVE_INSUFFICIENT_DONORS"
    if n >= min_donors:
        if np.all(d == 0):
            p, status = 1.0, "ALL_ZERO"
        else:
            try:
                p = float(
                    wilcoxon(
                        d, zero_method="wilcox", alternative="two-sided", method="auto"
                    ).pvalue
                )
                status = "ESTIMABLE" if np.isfinite(p) else "UNESTIMABLE_TEST"
            except ValueError:
                status = "UNESTIMABLE_TEST"
    return dict(
        n_donors=n,
        mean_difference=float(d.mean()),
        median_difference=float(np.median(d)),
        sd_difference=float(np.std(d, ddof=1)) if n > 1 else np.nan,
        ci95_low=float(lo),
        ci95_high=float(hi),
        n_positive=int(np.sum(d > 0)),
        n_negative=int(np.sum(d < 0)),
        n_zero=int(np.sum(d == 0)),
        positive_fraction=float(np.mean(d > 0)),
        p_wilcoxon=p,
        test_status=status,
    )


def fdr_column(data, p="p_wilcoxon"):
    data = data.copy()
    data["fdr_bh"] = np.nan
    eligible = data[p].notna() & np.isfinite(data[p].astype(float))
    if eligible.any():
        data.loc[eligible, "fdr_bh"] = multipletests(
            data.loc[eligible, p].to_numpy(float), method="fdr_bh"
        )[1]
    return data


def pair_table(donor_class, planned, min_nuclei, min_donors, bootstrap, seed, label):
    """One record per donor/class; one paired difference per donor/contrast."""
    required = [
        "donor",
        "group",
        "cell_class",
        "n_nuclei",
        *sorted({t[0] for t in planned}),
    ]
    if missing := set(required) - set(donor_class.columns):
        raise RuntimeError(f"Missing donor-class columns: {missing}")
    check_groups(donor_class)
    data = donor_class.loc[donor_class.n_nuclei.ge(min_nuclei)].copy()
    if data.duplicated(["donor", "cell_class"]).any():
        raise RuntimeError(
            "Duplicate donor/cell-class rows; donor-level paired analysis would be invalid."
        )
    rows, detail = [], []
    for idx, (program, positive, negative) in enumerate(planned):
        a = data.loc[
            data.cell_class.eq(positive), ["donor", "group", program, "n_nuclei"]
        ].rename(columns={program: "score_positive", "n_nuclei": "n_nuclei_positive"})
        b = data.loc[
            data.cell_class.eq(negative), ["donor", "group", program, "n_nuclei"]
        ].rename(columns={program: "score_negative", "n_nuclei": "n_nuclei_negative"})
        b = b.drop(columns="group")
        paired = a.merge(b, on="donor", validate="one_to_one")
        paired = paired.dropna(subset=["score_positive", "score_negative"]).sort_values(
            "donor"
        )
        if not len(paired):
            raise RuntimeError(
                f"No eligible donors for {program} {positive}-{negative}; check minimum nuclei."
            )
        paired["program"] = program
        paired["contrast"] = f"{positive} - {negative}"
        paired["difference"] = paired.score_positive - paired.score_negative
        paired["analysis"] = label
        detail.append(paired)
        stats = wilcoxon_bootstrap(paired.difference, min_donors, bootstrap, seed + idx)
        rows.append(
            dict(
                analysis=label,
                program=program,
                contrast=f"{positive} - {negative}",
                positive_class=positive,
                negative_class=negative,
                **stats,
            )
        )
    return fdr_column(pd.DataFrame(rows)), pd.concat(detail, ignore_index=True)


def subgroup_direction(pairs):
    out = []
    for (label, program, contrast, group), d in pairs.groupby(
        ["analysis", "program", "contrast", "group"], sort=False
    ):
        out.append(
            dict(
                analysis=label,
                program=program,
                contrast=contrast,
                group=group,
                n_donors=d.donor.nunique(),
                mean_difference=d.difference.mean(),
                median_difference=d.difference.median(),
                n_positive=int((d.difference > 0).sum()),
                fraction_positive=(d.difference > 0).mean(),
            )
        )
    return pd.DataFrame(out)


def localization_plot(tests, pairs, out, seed):
    fig, ax = plt.subplots(figsize=(10, 5.1))
    groups = ["ALS", "C9ALS", "PN"]
    colors = {"ALS": "#2166ac", "C9ALS": "#d6604d", "PN": "#4d9221"}
    rng = np.random.default_rng(seed)
    for idx, test in enumerate(tests.itertuples(index=False)):
        eligible = pairs[
            (pairs.program == test.program) & (pairs.contrast == test.contrast)
        ]
        for group in groups:
            d = eligible[eligible.group == group]
            if not d.empty:
                jitter = rng.uniform(-0.13, 0.13, size=len(d))
                ax.scatter(
                    idx + jitter,
                    d.difference,
                    s=21,
                    alpha=0.58,
                    c=colors[group],
                    edgecolors="none",
                    label=group if idx == 0 else None,
                    zorder=2,
                )
        ax.plot(
            [idx, idx], [test.ci95_low, test.ci95_high], c="#111111", lw=2.3, zorder=5
        )
        ax.scatter(
            [idx],
            [test.mean_difference],
            s=94,
            c="white",
            edgecolors="black",
            linewidths=1.8,
            zorder=6,
        )
        ax.text(
            idx,
            test.ci95_high,
            f"  {test.n_positive}/{test.n_donors} >0",
            rotation=90,
            va="bottom",
            ha="left",
            fontsize=7,
        )
    ax.axhline(0, c="#555555", ls="--", lw=1)
    ax.set_xlim(-0.55, len(tests) - 0.45)
    ax.set_xticks(
        range(len(tests)),
        [f"{r.program}: {r.contrast}" for r in tests.itertuples(index=False)],
        rotation=12,
        ha="right",
    )
    ax.set_ylabel(
        "Paired difference in mean log1p(CP10K)\n(positive class minus negative class)"
    )
    ax.set_title("Donor-level consistency of prespecified cellular localization")
    ax.legend(title="Donor group", frameon=False, ncol=3, loc="best")
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            out / f"figure_1_donor_localization.{ext}", dpi=230, bbox_inches="tight"
        )
    plt.close(fig)


def load_signatures(results):
    sig = {}
    for c in ("C1", "C3"):
        file = results / "signatures" / f"{c}_harmonized_genes.csv"
        d = load_csv(file, ["gene"])
        genes = d.gene.astype(str).str.strip().str.upper()
        if genes.eq("").any() or genes.duplicated().any():
            raise RuntimeError(f"Blank/duplicate signature genes in {file}")
        sig[c] = set(genes)
        if not sig[c]:
            raise RuntimeError(f"Empty signature {c}")
    overlap = sig["C1"] & sig["C3"]
    a_only, b_only = sig["C1"] - overlap, sig["C3"] - overlap
    if not overlap or not a_only or not b_only:
        raise RuntimeError(
            "C1/C3 overlap or unique gene partitions absent; a unique-gene check is not estimable."
        )
    partition = pd.DataFrame(
        [
            dict(
                gene=g,
                membership=(
                    "C1_C3_shared"
                    if g in overlap
                    else "C1_unique"
                    if g in a_only
                    else "C3_unique"
                ),
            )
            for g in sorted(sig["C1"] | sig["C3"])
        ]
    )
    score_sets = {
        "C1_full": sig["C1"],
        "C1_unique": a_only,
        "C1_C3_shared": overlap,
        "C3_unique": b_only,
        "C3_full": sig["C3"],
    }
    return score_sets, partition


def rebuild_overlap_scores(results, data_dir, out, min_nuclei):
    inventory = load_csv(
        results / "qc" / "sample_inventory.csv",
        [
            "sample_id",
            "donor",
            "group",
            "n_genes",
            "n_nuclei",
            "matrix_orientation",
            "gene_column",
            "cell_class_column",
            "cell_type_column",
        ],
    )
    if inventory.sample_id.duplicated().any() or inventory.donor.duplicated().any():
        # One sample per donor in this study. Stop if a changed dataset requires
        # more complicated aggregation/reconciliation.
        raise RuntimeError(
            "This cohort should have one unique sample per donor; inventory violates this."
        )
    check_groups(inventory)
    score_sets, partition = load_signatures(results)
    save(partition, out / "tables" / "c1_c3_gene_partition.csv")
    overlap_n = len(score_sets["C1_C3_shared"])
    counts = {name: len(genes) for name, genes in score_sets.items()}
    LOG.info("C1/C3 partitions: %s", counts)
    sample_scores, checks = [], []
    for idx, item in enumerate(inventory.itertuples(index=False), 1):
        sample = str(item.sample_id)
        folder = data_dir / sample
        LOG.info(
            "Recomputing C1/C3 partition scores: %s (%d/%d)",
            sample,
            idx,
            len(inventory),
        )
        for file in ("counts_fil.mtx", "row_metadata.tsv", "col_metadata.tsv"):
            if not (folder / file).is_file():
                raise FileNotFoundError(
                    f"{sample}: missing original file {folder/file}"
                )
        gene_meta = base.read_tsv(folder / "row_metadata.tsv")
        nucleus_meta = base.read_tsv(folder / "col_metadata.tsv")
        for column, frame in (
            (item.gene_column, gene_meta),
            (item.cell_class_column, nucleus_meta),
            (item.cell_type_column, nucleus_meta),
        ):
            if column not in frame:
                raise RuntimeError(
                    f"{sample}: original annotation column not found: {column}"
                )
        mat = mmread(str(folder / "counts_fil.mtx"))
        if not sparse.issparse(mat):
            raise RuntimeError(f"{sample}: expected sparse matrix, not dense counts")
        if item.matrix_orientation == "nucleus_by_gene":
            mat = mat.T
        elif item.matrix_orientation != "gene_by_nucleus":
            raise RuntimeError(
                f"{sample}: unknown orientation: {item.matrix_orientation}"
            )
        if mat.shape != (len(gene_meta), len(nucleus_meta)):
            raise RuntimeError(
                f"{sample}: original feature/nucleus dimensions changed: {mat.shape}"
            )
        if (len(gene_meta), len(nucleus_meta)) != (
            int(item.n_genes),
            int(item.n_nuclei),
        ):
            raise RuntimeError(
                f"{sample}: inventory disagrees with the actual original matrix/metadata"
            )
        # IMPORTANT: call the original scoring implementation with exactly the
        # same full-library normalization, gene-symbol collapsing and log1p.
        scores, coverage = base.sparse_scores(
            mat,
            base.clean(gene_meta[item.gene_column]).fillna("").to_numpy(),
            score_sets,
            min_genes=1,
        )
        for name, v in coverage.items():
            if v["n_detected"] != counts[name]:
                raise RuntimeError(f"{sample}: lost {name} genes unexpectedly: {v}")
        classes = base.clean(nucleus_meta[item.cell_class_column])
        types = base.clean(nucleus_meta[item.cell_type_column])
        keep = (classes.notna() & types.notna()).to_numpy(dtype=bool)
        scores = scores.loc[keep].reset_index(drop=True)
        scores.insert(0, "cell_type", types.loc[keep].astype(str).to_numpy())
        scores.insert(0, "cell_class", classes.loc[keep].astype(str).to_numpy())
        scores.insert(0, "group", str(item.group))
        scores.insert(0, "donor", str(item.donor))
        scores.insert(0, "sample_id", sample)
        existing = load_csv(
            results / "program_scores" / f"{sample}_scores.csv.gz",
            ["sample_id", "donor", "group", "cell_class", "cell_type", "C1", "C3"],
        )
        if len(existing) != len(scores):
            raise RuntimeError(
                f"{sample}: original per-nucleus score count differs from reconstructed count"
            )
        for column in ("sample_id", "donor", "group", "cell_class", "cell_type"):
            if not (
                existing[column].astype(str).to_numpy()
                == scores[column].astype(str).to_numpy()
            ).all():
                raise RuntimeError(
                    f"{sample}: original per-nucleus {column} differs / rows out of order"
                )
        deviations = {}
        for original, computed in (("C1", "C1_full"), ("C3", "C3_full")):
            diff = np.abs(
                existing[original].to_numpy(dtype=float)
                - scores[computed].to_numpy(dtype=float)
            )
            deviations[original] = float(np.max(diff))
            if deviations[original] > 2e-5:
                raise RuntimeError(
                    f"{sample}: recomputed {original} does not reproduce original scores "
                    f"(max |difference| = {deviations[original]:.7g}). STOP; do not interpret results."
                )
        for full, unique in (("C1_full", "C1_unique"), ("C3_full", "C3_unique")):
            weighted = (
                overlap_n * scores["C1_C3_shared"] + counts[unique] * scores[unique]
            ) / counts[full]
            if float(np.max(np.abs(weighted - scores[full]))) > 2e-5:
                raise RuntimeError(
                    f"{sample}: gene partition reconstruction failed for {full}"
                )
        checks.append(
            dict(
                sample_id=sample,
                donor=str(item.donor),
                n_nuclei_scored=len(scores),
                max_absolute_error_C1=deviations["C1"],
                max_absolute_error_C3=deviations["C3"],
                partition_reconstruction="PASS",
            )
        )
        # No per-nucleus file is exported: retain only donor/sample-level summaries.
        gcols = ["sample_id", "donor", "group", "cell_class", "cell_type"]
        d = scores.groupby(gcols, as_index=False)[OVERLAP_PARTS].mean()
        n = (
            scores.groupby(gcols, as_index=False)
            .size()
            .rename(columns={"size": "n_nuclei"})
        )
        sample_scores.append(d.merge(n, on=gcols, validate="one_to_one"))
        del mat, scores, existing, gene_meta, nucleus_meta
    save(pd.DataFrame(checks), out / "qc" / "original_score_reconstruction_qc.csv")
    sample_type = pd.concat(sample_scores, ignore_index=True)
    save(sample_type, out / "tables" / "overlap_sample_celltype_scores.csv")
    keys = ["donor", "group", "cell_class", "cell_type"]
    donor_type = sample_type.groupby(keys, as_index=False)[OVERLAP_PARTS].mean()
    donor_count = sample_type.groupby(keys, as_index=False).n_nuclei.sum()
    donor_type = donor_type.merge(donor_count, on=keys, validate="one_to_one")
    save(donor_type, out / "tables" / "overlap_donor_celltype_scores.csv")
    sample_keys = ["sample_id", "donor", "group", "cell_class"]
    totals = sample_type.groupby(sample_keys, as_index=False).n_nuclei.sum()
    means = []
    for key, d in sample_type.groupby(sample_keys, sort=False):
        vals = dict(zip(sample_keys, key))
        w = d.n_nuclei.to_numpy(dtype=float)
        for part in OVERLAP_PARTS:
            vals[part] = float(np.average(d[part].to_numpy(dtype=float), weights=w))
        means.append(vals)
    sample_class = pd.DataFrame(means).merge(
        totals, on=sample_keys, validate="one_to_one"
    )
    dkeys = ["donor", "group", "cell_class"]
    donor_class = sample_class.groupby(dkeys, as_index=False)[OVERLAP_PARTS].mean()
    donor_total = sample_class.groupby(dkeys, as_index=False).n_nuclei.sum()
    donor_class = donor_class.merge(donor_total, on=dkeys, validate="one_to_one")
    save(donor_class, out / "tables" / "overlap_donor_cellclass_scores.csv")
    summary = dict(
        C1_genes=counts["C1_full"],
        C3_genes=counts["C3_full"],
        shared_genes=overlap_n,
        C1_unique_genes=counts["C1_unique"],
        C3_unique_genes=counts["C3_unique"],
        fraction_of_C1_shared=overlap_n / counts["C1_full"],
        fraction_of_C3_shared=overlap_n / counts["C3_full"],
        jaccard_overlap=overlap_n / len(score_sets["C1_full"] | score_sets["C3_full"]),
        n_samples=len(inventory),
        n_scored_nuclei=int(sum(x["n_nuclei_scored"] for x in checks)),
        max_original_score_error_C1=max(x["max_absolute_error_C1"] for x in checks),
        max_original_score_error_C3=max(x["max_absolute_error_C3"] for x in checks),
        score_reconstruction="PASS",
    )
    (out / "qc" / "overlap_gene_summary.json").write_text(json.dumps(summary, indent=2))
    return donor_class, summary


def overlap_analysis(donor_class, min_nuclei, min_donors, bootstrap, seed, out):
    # The two unique-gene tests specifically examine whether their CELL-CLASS
    # localization contrasts differ; they do not compare raw set means or imply
    # that nuclei can be assigned to mutually exclusive molecular subtypes.
    plan = [
        (part, a, b)
        for part in OVERLAP_PARTS
        for a, b in [("Ex", "Glia"), ("Vasc", "Ex")]
    ]
    exploratory, detail = pair_table(
        donor_class,
        plan,
        min_nuclei,
        min_donors,
        bootstrap,
        seed,
        "overlap_partition_within_set",
    )
    save(exploratory, out / "tables" / "overlap_within_set_localization_tests.csv")
    save(detail, out / "tables" / "overlap_within_set_donor_differences.csv")
    # Unique-set contrast comparison uses one matched pair per donor (difference
    # of differences) in the SAME log1p(CP10K) units. Do not compare raw scores.
    unique = detail[detail.program.isin(["C1_unique", "C3_unique"])].copy()
    rows, paired_rows = [], []
    for idx, contrast in enumerate(["Ex - Glia", "Vasc - Ex"]):
        x = unique[(unique.program == "C1_unique") & (unique.contrast == contrast)][
            ["donor", "group", "difference"]
        ].rename(columns={"difference": "C1_unique_class_difference"})
        y = unique[(unique.program == "C3_unique") & (unique.contrast == contrast)][
            ["donor", "difference"]
        ].rename(columns={"difference": "C3_unique_class_difference"})
        p = x.merge(y, on="donor", validate="one_to_one").sort_values("donor")
        if not len(p):
            raise RuntimeError(
                "No eligible donors for unique-gene comparison: " + contrast
            )
        p["contrast"] = contrast
        p["difference_of_differences"] = (
            p.C1_unique_class_difference - p.C3_unique_class_difference
        )
        paired_rows.append(p)
        stat = wilcoxon_bootstrap(
            p.difference_of_differences, min_donors, bootstrap, seed + 100 + idx
        )
        rows.append(
            dict(contrast=contrast, comparison="C1_unique minus C3_unique", **stat)
        )
    difference_tests = fdr_column(pd.DataFrame(rows))
    save(
        difference_tests,
        out / "tables" / "unique_signature_localization_difference_tests.csv",
    )
    save(
        pd.concat(paired_rows, ignore_index=True),
        out / "tables" / "unique_signature_donor_differences.csv",
    )
    return exploratory, difference_tests


def overlap_figure(donor_class, min_nuclei, out):
    d = donor_class.loc[donor_class.n_nuclei >= min_nuclei]
    profiles = d.groupby("cell_class")[OVERLAP_PARTS].agg(["mean", "count"])
    requested = [cl for cl in CLASS_ORDER if cl in profiles.index]
    if len(requested) < 3:
        LOG.warning(
            "Skipping C1/C3 profile figure: fewer than three cell classes with eligible donors."
        )
        return
    means = pd.DataFrame(
        {p: [profiles.loc[c, (p, "mean")] for c in requested] for p in OVERLAP_PARTS},
        index=requested,
    ).T
    counts = pd.DataFrame(
        {
            p: [int(profiles.loc[c, (p, "count")]) for c in requested]
            for p in OVERLAP_PARTS
        },
        index=requested,
    ).T
    # A separate z-score within each GENE SET shows relative localization.
    # Its magnitude must NOT be compared as absolute gene expression between sets.
    std = means.std(axis=1, ddof=0).replace(0, np.nan)
    row_z = means.sub(means.mean(axis=1), axis=0).div(std, axis=0).fillna(0)
    labels = {
        "C1_full": "C1 full",
        "C1_unique": "C1-only genes",
        "C1_C3_shared": "Shared genes",
        "C3_unique": "C3-only genes",
        "C3_full": "C3 full",
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    image = ax.imshow(
        row_z.to_numpy(), cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto"
    )
    ax.set_xticks(np.arange(len(requested)), requested)
    ax.set_yticks(np.arange(len(OVERLAP_PARTS)), [labels[x] for x in OVERLAP_PARTS])
    for i, part in enumerate(OVERLAP_PARTS):
        for j, cell_class in enumerate(requested):
            ax.text(
                j,
                i,
                f"n={counts.loc[part, cell_class]}",
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "white" if abs(row_z.loc[part, cell_class]) >= 1.05 else "black"
                ),
            )
    ax.set_title("C1/C3 cell-class localization after removing shared genes")
    fig.colorbar(
        image, ax=ax, label="Within-gene-set class-mean z-score (display only)"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            out / f"figure_2_C1_C3_unique_shared_localization.{ext}",
            dpi=230,
            bbox_inches="tight",
        )
    plt.close(fig)
    save(
        means.reset_index(names="gene_set"),
        out.parent / "tables" / "overlap_class_means_raw_scores.csv",
    )
    save(
        row_z.reset_index(names="gene_set"),
        out.parent / "tables" / "overlap_class_profiles_standardized_for_figure.csv",
    )


def report(out, loc, overlap_summary=None, overlap_within=None, overlap_diffs=None):
    lines = [
        "# Targeted follow-up: C1–C7 single-nucleus mapping",
        "",
        "This is a computational summary, not a manuscript conclusion. Donors, not nuclei, are independent units.",
        "",
        "## Check 1: donor-paired localization (prespecified four comparisons)",
        "Mean differences and bootstrap CIs use original log1p(CP10K) score units.",
        "Tests are two-sided paired Wilcoxon; BH correction is across these four comparisons.",
        "",
    ]
    for r in loc.itertuples(index=False):
        lines.append(
            f"- {r.program}, {r.contrast}: n={r.n_donors} donors, mean Δ={r.mean_difference:+.5f}, "
            f"95% bootstrap CI [{r.ci95_low:+.5f}, {r.ci95_high:+.5f}], "
            f"{r.n_positive}/{r.n_donors} positive; Wilcoxon p={r.p_wilcoxon:.4g}, "
            f"BH FDR={r.fdr_bh:.4g} ({r.test_status})."
        )
    lines += [
        "",
        "The same-donor comparison limits between-donor confounding, but cannot remove cell-type-specific measurement bias. "
        "All disease-group breakdowns are descriptive and must not be interpreted as new disease associations.",
        "",
    ]
    if overlap_summary is not None:
        s = overlap_summary
        lines += [
            "## Check 2: C1/C3 shared-gene sensitivity",
            f"- Harmonized C1: {s['C1_genes']} genes; C3: {s['C3_genes']} genes; "
            f"shared: {s['shared_genes']} ({s['fraction_of_C1_shared']:.1%} of C1; "
            f"{s['fraction_of_C3_shared']:.1%} of C3); C1 only: {s['C1_unique_genes']}; "
            f"C3 only: {s['C3_unique_genes']}.",
            f"- Original C1/C3 per-nucleus scores reproduced on {s['n_samples']} samples "
            f"({s['n_scored_nuclei']} annotated nuclei): max absolute reconstruction errors "
            f"C1={s['max_original_score_error_C1']:.2g}, C3={s['max_original_score_error_C3']:.2g}.",
            "- The overlap-subset score means are recalculated from the SAME raw counts with the ORIGINAL sparse_scores() function.",
            "- Within-set localization comparisons test each full, shared, or unique signature against cell classes; "
            "their 10 exploratory p-values are BH-adjusted together.",
            "",
        ]
        for r in overlap_diffs.itertuples(index=False):
            lines.append(
                f"- Unique-gene localization difference ({r.contrast}): "
                f"C1-only minus C3-only paired class contrast, n={r.n_donors}, "
                f"mean ΔΔ={r.mean_difference:+.5f}, CI [{r.ci95_low:+.5f}, "
                f"{r.ci95_high:+.5f}], Wilcoxon p={r.p_wilcoxon:.4g}, "
                f"BH across two prespecified unique-set comparisons={r.fdr_bh:.4g}."
            )
        lines += [
            "",
            "The signature sets have different sizes and gene detection distributions. "
            "Do not compare their raw means as if they were calibrated or infer mutually exclusive C1/C3 nucleus identities.",
            "",
        ]
    else:
        lines += ["## Check 2: not run (--only-localization).", ""]
    lines += [
        "## Figures",
        "- Figure 1: individual donor localization differences and bootstrap intervals; adds donor replication information absent from the existing pooled heatmaps.",
        "- Figure 2 (when check 2 is run): original, shared and unique gene-set cell-class profiles; standardized ONLY within a set for visual display.",
        "- No new global C1–C7 heatmap or exploratory disease-effect figure is generated: existing outputs already contain these.",
        "",
        "## Interpretation guardrails",
        "- This analysis concerns expression/localization of BULK-DERIVED signatures, not nucleus-assigned molecular subtypes.",
        "- Paired donor comparisons cannot establish causal cell-type specificity or distinguish all disease effects from batch effects.",
        "- Missing genes, particularly the original C3 mitochondrial RNAs removed during harmonization, limit extrapolation to the unharmonized bulk signature.",
        "- Before manuscript use, inspect reconstruction QC and original sample/group provenance.",
    ]
    (out / "TARGETED_RESULTS_README.md").write_text("\n".join(lines) + "\n")


def main():
    args = args_parser()
    if (
        args.min_donors < 2
        or args.bootstrap < 100
        or (args.min_nuclei is not None and args.min_nuclei < 1)
    ):
        raise ValueError(
            "Require --min-donors >=2, --bootstrap >=100 and --min-nuclei >=1."
        )
    results = args.results.expanduser().resolve()
    out = (args.output or results / "targeted_validation").expanduser().resolve()
    if out == results or out == args.data_dir.expanduser().resolve():
        raise RuntimeError(
            "Output must be a NEW subfolder, not the original input directory."
        )
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "qc").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out / "qc" / "targeted_analysis.log", mode="w"),
        ],
        force=True,
    )
    config_file = results / "qc" / "full_run_config.json"
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    min_nuclei = (
        args.min_nuclei
        if args.min_nuclei is not None
        else int(config.get("min_nuclei", 20))
    )
    LOG.info(
        "Using completed analysis %s; min nuclei per donor population=%d",
        results,
        min_nuclei,
    )
    LOG.info("CHECK 1: donor-paired, within-program localization")
    donor = load_csv(
        results / "cell_type_analysis" / "donor_cellclass_mean_scores.csv",
        ["donor", "group", "cell_class", "n_nuclei", *PROGRAMS],
    )
    check_groups(donor)
    tests, differences = pair_table(
        donor,
        PRIMARY,
        min_nuclei,
        args.min_donors,
        args.bootstrap,
        args.seed,
        "prespecified_cell_class_localization",
    )
    save(tests, out / "tables" / "donor_localization_tests.csv")
    save(differences, out / "tables" / "donor_localization_paired_values.csv")
    save(
        subgroup_direction(differences),
        out / "tables" / "donor_localization_by_group_descriptive.csv",
    )
    localization_plot(tests, differences, out / "figures", args.seed)
    summary = within = diffs = None
    if not args.only_localization:
        LOG.info(
            "CHECK 2: original counts -> original scorer -> independent C1/C3 gene partitions"
        )
        overlap_donor, summary = rebuild_overlap_scores(
            results, args.data_dir.expanduser().resolve(), out, min_nuclei
        )
        within, diffs = overlap_analysis(
            overlap_donor, min_nuclei, args.min_donors, args.bootstrap, args.seed, out
        )
        overlap_figure(overlap_donor, min_nuclei, out / "figures")
    report(out, tests, summary, within, diffs)
    LOG.info("TARGETED FOLLOW-UP FINISHED: %s", out)
    LOG.info("Read: %s", out / "TARGETED_RESULTS_README.md")


if __name__ == "__main__":
    main()
