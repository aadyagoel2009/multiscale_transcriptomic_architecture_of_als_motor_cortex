#!/usr/bin/env python3
"""ALS motor cortex: one-click cell-type marker audit (NOT fraction deconvolution).

PLACE THIS SCRIPT NEXT TO deconvolve_cell_types.py:
  ./single_nucleus/
Then press Run. No command-line arguments are required.

WHY THIS STEP: the previous deconvolution's median held-out R2 was ~0.08
and marker/estimator estimates disagreed. More fraction fitting to the same
reference cannot resolve a bulk-vs-snRNA platform mismatch without matched
samples or an independent composition benchmark. This script investigates
which *observed marker signals* are reproducible in the actual bulk tissue,
WITHOUT interpreting them as fractions.

Uses the existing validated bulk loader, fixed subtype labels and the marker
pool selected from PN nuclei in the PREVIOUS linear-validation analysis.
Marker genes and QC are fixed before subtype labels are inspected.

Outputs ONLY to:
  ../results_motor_cortex/cell_type_deconvolution/marker_signature_audit/
It never overwrites earlier results or changes C1-C7 labels.

Main findings are descriptive, because C1-C7 were originally discovered using
these same bulk transcriptomes. Marker scores neither estimate cell proportions
nor establish cell-intrinsic expression or composition independence.
"""
from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = (
    ROOT / "results_motor_cortex" / "cell_type_deconvolution" / "linear_validation"
)
OUT = (
    ROOT / "results_motor_cortex" / "cell_type_deconvolution" / "marker_signature_audit"
)
BASE = HERE / "deconvolve_cell_types.py"

CELL_TYPES = [
    "Excitatory",
    "Inhibitory",
    "Astrocytes",
    "Microglia",
    "Oligodendrocytes",
    "OPCs",
    "Vascular",
]
MIN_BULK_CPM = 1.0
MIN_SAMPLES_EXPRESSED = 0.20
MIN_MARKERS_PER_HALF = 12
BOOTSTRAPS = 200
SEED = 20260921
EPS = 1e-10
LOG = logging.getLogger("marker_signature_audit")


def fail(message):
    raise RuntimeError(message)


def require_inputs():
    needed = [
        BASE,
        PREVIOUS / "reference_only_marker_pool.csv",
        PREVIOUS / "QC_SUMMARY.json",
        PREVIOUS / "heldout_gene_mismatch.csv",
        PREVIOUS / "fit_by_bulk_tissue.csv",
        ROOT / "results_motor_cortex" / "labels_k7.csv",
        ROOT / "load_data.py",
        ROOT / "prepare_data.py",
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        fail(
            "Missing required original inputs:\n  "
            + "\n  ".join(missing)
            + "\nDo not copy/rename guessed files: keep the original paths."
        )
    return needed


def clean_gene(g):
    return str(g).strip().upper()


def load_marker_pool():
    m = pd.read_csv(PREVIOUS / "reference_only_marker_pool.csv")
    required = {
        "gene",
        "cell_type",
        "rank_in_cell_type",
        "reference_cpm",
        "log2_specificity",
    }
    if not required.issubset(m):
        fail(
            "Previous marker pool lacks required columns: "
            + str(sorted(required - set(m)))
        )
    m["gene"] = m.gene.map(clean_gene)
    if m.gene.duplicated().any():
        fail("Reference marker pool includes a gene in multiple classes.")
    if set(m.cell_type.unique()) != set(CELL_TYPES):
        fail("Reference marker types differ from the original seven classes.")
    m["rank_in_cell_type"] = pd.to_numeric(m.rank_in_cell_type, errors="raise").astype(
        int
    )
    expected = set(range(1, 61))
    for typ, g in m.groupby("cell_type"):
        if set(g.rank_in_cell_type) != expected:
            fail(
                f"{typ}: expected the original 60 ranked markers; found {len(g)}. "
                "Do not substitute a new panel."
            )
    return m.sort_values(["cell_type", "rank_in_cell_type"]).reset_index(drop=True)


def load_original_bulk():
    # Reuse the prior working loader instead of inventing a new way of aligning
    # counts, gene identifiers, donor metadata or the original C1-C7 labels.
    sys.path.insert(0, str(HERE))
    import deconvolve_cell_types as base

    if base.CELL_TYPES != CELL_TYPES:
        fail("Cell annotations in the original script have changed.")
    if not base.BULK.is_dir():
        fail(f"Original Target ALS count directory missing: {base.BULK}")
    LOG.info("Loading original bulk data (original preprocessing may rerun GSVA).")
    genes, cpm, _pathways, labels, meta = base.load_bulk(ROOT, base.BULK)
    genes = pd.Index(genes.map(clean_gene))
    if genes.has_duplicates:
        fail("Duplicate gene symbols after original preprocessing.")
    if cpm.shape != (len(genes), len(labels)):
        fail("Bulk CPM dimensions do not match verified samples.")
    if not np.isfinite(cpm).all() or (cpm < 0).any():
        fail("Bulk CPM has invalid entries.")
    if (
        len(labels) != 600
        or meta.donor.nunique() != 348
        or set(labels.unique()) != set(range(1, 8))
    ):
        fail("Original cohort/labels changed. Stop and inspect before interpreting.")
    return genes, np.asarray(cpm, dtype=np.float64), labels, meta


def prepare_scores(genes, cpm, markers):
    """Prepare QC and marker scores WITHOUT looking at any subtype labels."""
    idx = genes.get_indexer(markers.gene)
    m = markers.copy()
    m["found_in_original_bulk"] = idx >= 0
    m["bulk_fraction_cpm_ge_1"] = np.nan
    m["bulk_median_cpm"] = np.nan
    m["bulk_mean_log2_cpm_plus_1"] = np.nan
    m["bulk_sd_log2_cpm_plus_1"] = np.nan
    available = idx >= 0
    logval = np.full((len(m), cpm.shape[1]), np.nan)
    if available.any():
        vals = cpm[idx[available], :]
        lg = np.log2(vals + 1)
        logval[available] = lg
        m.loc[available, "bulk_fraction_cpm_ge_1"] = (vals >= MIN_BULK_CPM).mean(axis=1)
        m.loc[available, "bulk_median_cpm"] = np.median(vals, axis=1)
        m.loc[available, "bulk_mean_log2_cpm_plus_1"] = lg.mean(axis=1)
        m.loc[available, "bulk_sd_log2_cpm_plus_1"] = lg.std(axis=1, ddof=1)
    # Pure-cell reference CPM vs mixed-bulk CPM is NOT a technology-bias estimate.
    # Keep it only as a marker detectability/expression audit.
    m["log2_bulk_median_over_pure_cell_ref_NOT_batch_effect"] = np.log2(
        (m.bulk_median_cpm + 1.0) / (m.reference_cpm + 1.0)
    )
    m["passes_bulk_expression_QC"] = (
        m.found_in_original_bulk
        & m.bulk_fraction_cpm_ge_1.ge(MIN_SAMPLES_EXPRESSED)
        & m.bulk_sd_log2_cpm_plus_1.gt(EPS)
    )
    # Gene standardization is done across BULK samples using only expression;
    # no C1-C7 label is used. Scores are unitless, not cell fractions.
    z = np.full_like(logval, np.nan)
    keep = m.passes_bulk_expression_QC.to_numpy()
    z[keep] = (logval[keep] - logval[keep].mean(axis=1, keepdims=True)) / logval[
        keep
    ].std(axis=1, ddof=1, keepdims=True)
    full, odd, even, top, bottom = {}, {}, {}, {}, {}
    counts = []
    for typ in CELL_TYPES:
        t = m.cell_type.eq(typ).to_numpy() & keep
        r = m.rank_in_cell_type.to_numpy()
        half_a = t & (r % 2 == 1)
        half_b = t & (r % 2 == 0)
        ranked_a = t & (r <= 30)
        ranked_b = t & (r > 30)
        n_a, n_b = half_a.sum(), half_b.sum()
        ok = n_a >= MIN_MARKERS_PER_HALF and n_b >= MIN_MARKERS_PER_HALF
        counts.append(
            {
                "cell_type": typ,
                "markers_original": int(markers.cell_type.eq(typ).sum()),
                "markers_QC_passed": int(t.sum()),
                "odd_markers": int(n_a),
                "even_markers": int(n_b),
                "score_eligible": bool(ok),
                "top30_markers": int(ranked_a.sum()),
                "bottom30_markers": int(ranked_b.sum()),
            }
        )
        if not ok:
            LOG.warning(
                "%s: only %d/%d QC-passing odd/even markers. Score withheld.",
                typ,
                n_a,
                n_b,
            )
            full[typ] = odd[typ] = even[typ] = top[typ] = bottom[typ] = np.full(
                cpm.shape[1], np.nan
            )
            continue
        full[typ] = np.nanmean(z[t], axis=0)
        odd[typ] = np.nanmean(z[half_a], axis=0)
        even[typ] = np.nanmean(z[half_b], axis=0)
        top[typ] = (
            np.nanmean(z[ranked_a], axis=0)
            if ranked_a.sum() >= 10
            else np.full(cpm.shape[1], np.nan)
        )
        bottom[typ] = (
            np.nanmean(z[ranked_b], axis=0)
            if ranked_b.sum() >= 10
            else np.full(cpm.shape[1], np.nan)
        )
    return (
        m,
        pd.DataFrame(full),
        pd.DataFrame(odd),
        pd.DataFrame(even),
        pd.DataFrame(top),
        pd.DataFrame(bottom),
        pd.DataFrame(counts),
    )


def residualize_by_tissue(values, tissue):
    """Remove only per-tissue mean for descriptive across-tissue comparisons."""
    t = pd.Series(tissue).reset_index(drop=True)
    v = pd.DataFrame(values).reset_index(drop=True)
    if len(v) != len(t):
        fail("Tissue/sample alignment failed.")
    return v - v.groupby(t).transform("mean")


def safe_corr(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10 or np.std(a[mask]) <= EPS or np.std(b[mask]) <= EPS:
        return np.nan
    return float(spearmanr(a[mask], b[mask]).statistic)


def marker_reliability(full, odd, even, top, bottom, meta, counts):
    tissues = meta.tissue.to_numpy()
    adjust_o = residualize_by_tissue(odd, tissues)
    adjust_e = residualize_by_tissue(even, tissues)
    adjust_t = residualize_by_tissue(top, tissues)
    adjust_b = residualize_by_tissue(bottom, tissues)
    donors = meta.donor.to_numpy()
    rows = []
    for typ in CELL_TYPES:

        def donor_avg(x):
            return (
                pd.DataFrame({"donor": donors, "score": x})
                .groupby("donor")
                .score.mean()
                .to_numpy()
            )

        rows.append(
            {
                "cell_type": typ,
                "odd_even_spearman_across_samples": safe_corr(
                    odd[typ].to_numpy(), even[typ].to_numpy()
                ),
                "odd_even_spearman_tissue_adjusted": safe_corr(
                    adjust_o[typ].to_numpy(), adjust_e[typ].to_numpy()
                ),
                "odd_even_spearman_donor_balanced": safe_corr(
                    donor_avg(adjust_o[typ].to_numpy()),
                    donor_avg(adjust_e[typ].to_numpy()),
                ),
                "top30_bottom30_spearman_tissue_adjusted": safe_corr(
                    adjust_t[typ].to_numpy(), adjust_b[typ].to_numpy()
                ),
            }
        )
    return pd.DataFrame(rows).merge(counts, on="cell_type", validate="one_to_one")


def design(tissue, subtype):
    """Fixed-effect tissue adjustment; no hypothesis testing on discovered labels."""
    a = pd.get_dummies(pd.Series(tissue, dtype="category"), dtype=float).to_numpy()
    c = pd.get_dummies(pd.Series(subtype, dtype="category"), dtype=float).to_numpy()
    # Intercept encoded by full tissue indicators; subtype last category omitted.
    return a, np.column_stack([a, c[:, :-1]])


def partial_r2(y, tissue, subtype):
    mask = np.isfinite(y)
    if mask.sum() < 40 or np.unique(subtype[mask]).size < 7:
        return np.nan
    x0, x1 = design(tissue[mask], subtype[mask])
    y = y[mask]
    rss0 = np.square(y - x0 @ np.linalg.lstsq(x0, y, rcond=None)[0]).sum()
    rss1 = np.square(y - x1 @ np.linalg.lstsq(x1, y, rcond=None)[0]).sum()
    return float(np.clip((rss0 - rss1) / rss0, 0, 1)) if rss0 > EPS else np.nan


def donor_bootstrap_partials(
    adjusted_scores, tissue, subtype, donor, rng, n=BOOTSTRAPS
):
    """Whole-donor bootstrap for uncertainty; descriptive, not valid p-values."""
    unique = pd.Index(pd.unique(donor))
    groups = {d: np.flatnonzero(donor == d) for d in unique}
    array = adjusted_scores.to_numpy(float)
    draws = np.full((n, array.shape[1]), np.nan)
    # Use *raw* score matrix when passed (we always pass raw in main).
    for b in range(n):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        take = np.concatenate([groups[d] for d in chosen])
        for k in range(array.shape[1]):
            draws[b, k] = partial_r2(array[take, k], tissue[take], subtype[take])
        if (b + 1) % 50 == 0:
            LOG.info("Whole-donor bootstrap: %d/%d", b + 1, n)
    return draws


def audit_prior_mismatch(pool):
    prev = json.loads((PREVIOUS / "QC_SUMMARY.json").read_text())
    mismatch = pd.read_csv(PREVIOUS / "heldout_gene_mismatch.csv")
    required = {
        "gene",
        "cell_type",
        "median_log2_observed_over_predicted",
        "median_abs_log2_error",
    }
    if not required.issubset(mismatch):
        fail("Prior held-out mismatch file does not have its expected columns.")
    mismatch["gene"] = mismatch.gene.map(clean_gene)
    mismatch["large_median_disagreement"] = (
        mismatch.median_log2_observed_over_predicted.abs() > 1
    )
    by = mismatch.groupby("cell_type", sort=False).agg(
        n_heldout=("gene", "count"),
        n_large_median_disagreement=("large_median_disagreement", "sum"),
        median_abs_log2_bias=(
            "median_log2_observed_over_predicted",
            lambda x: float(np.median(np.abs(x))),
        ),
        median_abs_log2_sample_error=("median_abs_log2_error", "median"),
    )
    by["fraction_large_median_disagreement"] = (
        by.n_large_median_disagreement / by.n_heldout
    )
    by.to_csv(OUT / "previous_reference_mismatch_by_cell_class.csv")
    mismatch.to_csv(OUT / "previous_heldout_gene_mismatch_annotated.csv", index=False)
    tissue_fit = pd.read_csv(
        PREVIOUS / "fit_by_bulk_tissue.csv", header=[0, 1], index_col=0
    )
    # Retain the exact original measurements and their column labels.
    tissue_fit.to_csv(OUT / "previous_fit_by_bulk_tissue.csv")
    return prev, by


def plot_heatmap(summary):
    matrix = summary.pivot(
        index="cell_type", columns="subtype", values="mean_tissue_adjusted_marker_score"
    )
    matrix = matrix.reindex(index=CELL_TYPES, columns=[f"C{i}" for i in range(1, 8)])
    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    im = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-0.7, vmax=0.7)
    ax.set_yticks(np.arange(len(CELL_TYPES)), CELL_TYPES)
    ax.set_xticks(np.arange(7), matrix.columns)
    ax.set_xlabel("Original bulk subtype (fixed)")
    ax.set_title("Cell-type marker expression across ALS bulk subtypes")
    fig.colorbar(im, ax=ax, label="Mean tissue-adjusted bulk marker score (unitless)")
    fig.tight_layout()
    fig.savefig(OUT / "cell_marker_scores_by_subtype_DESCRIPTIVE.png", dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUT / "analysis.log", mode="w"),
        ],
        force=True,
    )
    require_inputs()
    markers = load_marker_pool()
    previous, mismatch = audit_prior_mismatch(markers)
    LOG.info(
        "Previous deconvolution QC passed: %s. No fractions will be reused as facts.",
        previous.get("QC_checks_all_pass"),
    )
    genes, bulk, labels, meta = load_original_bulk()
    score_marker, full, odd, even, top, bottom, counts = prepare_scores(
        genes, bulk, markers
    )
    score_marker.to_csv(OUT / "marker_gene_expression_QC.csv", index=False)
    counts.to_csv(OUT / "marker_counts_and_eligibility.csv", index=False)
    samples = labels.index.to_numpy()
    if len(full) != len(samples):
        fail("Sample alignment failed.")
    for name, frame in [
        ("full", full),
        ("odd", odd),
        ("even", even),
        ("top30", top),
        ("bottom30", bottom),
    ]:
        frame.index = pd.Index(samples, name="sample_id")
        frame.to_csv(OUT / f"bulk_marker_scores_{name}.csv")
    reliability = marker_reliability(full, odd, even, top, bottom, meta, counts)
    reliability.to_csv(OUT / "marker_split_reliability.csv", index=False)
    eligible = set(counts.loc[counts.score_eligible, "cell_type"])
    tissues = meta.tissue.to_numpy(dtype=str)
    donor = meta.donor.to_numpy(dtype=str)
    subtype = labels.to_numpy(dtype=int)
    adjusted = residualize_by_tissue(full, tissues)
    adjusted.index = pd.Index(samples, name="sample_id")
    adjusted.to_csv(OUT / "bulk_marker_scores_tissue_adjusted_DESCRIPTIVE.csv")
    records = []
    for typ in CELL_TYPES:
        if typ not in eligible:
            continue
        df = pd.DataFrame(
            {
                "donor": donor,
                "subtype": [f"C{x}" for x in subtype],
                "score": adjusted[typ].to_numpy(),
            }
        )
        # Each donor contributes at most once to a donor x subtype mean.
        df = df.groupby(["donor", "subtype"], as_index=False).score.mean()
        grp = df.groupby("subtype").score.agg(["mean", "std", "count"])
        for group in [f"C{i}" for i in range(1, 8)]:
            if group not in grp.index:
                continue
            r = grp.loc[group]
            records.append(
                {
                    "cell_type": typ,
                    "subtype": group,
                    "mean_tissue_adjusted_marker_score": float(r["mean"]),
                    "sd_across_donor_subtype_means": float(r["std"]),
                    "n_donors_in_subtype": int(r["count"]),
                }
            )
    summary = pd.DataFrame(records)
    summary.to_csv(OUT / "subtype_marker_associations_DESCRIPTIVE.csv", index=False)
    if len(summary):
        plot_heatmap(summary)
    obs = np.array(
        [
            partial_r2(full[c].to_numpy(), tissues, subtype)
            if c in eligible
            else np.nan
            for c in CELL_TYPES
        ]
    )
    LOG.info(
        "Bootstrapping whole donors for descriptive subtype association uncertainty."
    )
    draws = donor_bootstrap_partials(
        full, tissues, subtype, donor, np.random.default_rng(SEED)
    )
    rows = []
    for j, typ in enumerate(CELL_TYPES):
        finite = draws[:, j][np.isfinite(draws[:, j])]
        rows.append(
            {
                "cell_type": typ,
                "in_sample_subtype_partial_R2_after_tissue": float(obs[j]),
                "donor_bootstrap_10pct": float(np.quantile(finite, 0.1))
                if len(finite) > 20
                else np.nan,
                "donor_bootstrap_90pct": float(np.quantile(finite, 0.9))
                if len(finite) > 20
                else np.nan,
                "n_valid_bootstraps": len(finite),
                "interpretation": "Descriptive marker association; NOT cell fractions, independence or independent validation.",
            }
        )
    pd.DataFrame(rows).to_csv(
        OUT / "tissue_adjusted_subtype_marker_partial_R2_DESCRIPTIVE.csv", index=False
    )
    qc = {
        "n_bulk_samples": len(samples),
        "n_bulk_donors": len(np.unique(donor)),
        "n_bulk_tissue_annotations": len(np.unique(tissues)),
        "n_marker_genes_reference": len(markers),
        "n_marker_genes_qc_passed": int(score_marker.passes_bulk_expression_QC.sum()),
        "previous_deconvolution_qc_passed": bool(
            previous.get("QC_checks_all_pass", False)
        ),
        "previous_heldout_R2": previous.get("median_heldout_R2"),
        "previous_large_median_heldout_bias_fraction": previous.get(
            "fraction_heldout_genes_over_twofold_median_bias"
        ),
        "markers_per_class": counts.set_index("cell_type").to_dict("index"),
        "odd_even_tissue_adjusted_correlations": reliability.set_index(
            "cell_type"
        ).odd_even_spearman_tissue_adjusted.to_dict(),
        "outputs_are_fraction_estimates": False,
        "note": "Only subtype-blind bulk marker expression association and previous reference mismatch audit. "
        "High split reliability shows a reproducible marker expression pattern, NOT true cell abundance. "
        "No claims about how much of C1-C7 is explained by actual composition are supported.",
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(qc, indent=2, default=str))
    report = [
        "CELL-TYPE MARKER AUDIT: NOT DECONVOLUTION",
        "=" * 51,
        f"Bulk samples: {len(samples)}; donors: {len(np.unique(donor))}.",
        f'Previous reference QC passed: {qc["previous_deconvolution_qc_passed"]}.',
        f'Bulk expression-QC markers: {qc["n_marker_genes_qc_passed"]}/{len(markers)}.',
        "",
        "Tissue-adjusted split-panel correlations (Spearman; consistency only):",
        *[
            f"  {r.cell_type}: {r.odd_even_spearman_tissue_adjusted:.3f}"
            for r in reliability.itertuples(index=False)
        ],
        "",
        "Important:",
        "Scores measure bulk cell-associated marker expression; they are NOT cell percentages.",
        "A stable marker score does not establish how much of a subtype is compositional.",
        "Subtype labels originate in the same expression data: association is post-selection.",
        "Reference-vs-bulk disagreement may reflect composition, biology and/or technology;",
        "without matched data the causes cannot be separated conclusively.",
        "",
        "Main files: marker_split_reliability.csv, previous_reference_mismatch_by_cell_class.csv,",
        "subtype_marker_associations_DESCRIPTIVE.csv, tissue_adjusted_subtype_marker_partial_R2_DESCRIPTIVE.csv,",
        "cell_marker_scores_by_subtype_DESCRIPTIVE.png, SUMMARY.json.",
        "Previous deconvolution results have not been overwritten.",
    ]
    (OUT / "READ_ME_FIRST.txt").write_text("\n".join(report) + "\n")
    LOG.info("FINISHED. %s", OUT)
    print("\n" + "\n".join(report))


def self_test():
    rng = np.random.default_rng(42)
    genes = pd.Index([f"GENE{i}" for i in range(420)])
    cells = np.repeat(CELL_TYPES, 60)
    ranks = np.tile(np.arange(1, 61), 7)
    m = pd.DataFrame(
        {
            "gene": genes,
            "cell_type": cells,
            "rank_in_cell_type": ranks,
            "reference_cpm": 10.0,
            "log2_specificity": 1.0,
        }
    )
    x = rng.gamma(2, 5, size=(420, 70))
    _, f, o, e, t, b, c = prepare_scores(genes, x, m)
    assert f.shape == (70, 7) and c.score_eligible.all()
    r = marker_reliability(
        f,
        o,
        e,
        t,
        b,
        pd.DataFrame(
            {"donor": np.repeat(np.arange(35), 2), "tissue": np.tile(["a", "b"], 35)}
        ),
        c,
    )
    assert len(r) == 7
    y = rng.normal(size=70) + np.repeat(np.arange(7), 10) * 0.3
    tt = np.tile(["a", "b"], 35).astype(str)
    ss = np.repeat(np.arange(7), 10)
    assert 0 <= partial_r2(y, tt, ss) <= 1
    print(
        "SELF-TEST PASSED: gene scores, split-panel reliability, label/tissue partial R2."
    )


if __name__ == "__main__":
    try:
        if "--self-test" in sys.argv:
            self_test()
        else:
            main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "last_error.txt").write_text(traceback.format_exc())
        raise
