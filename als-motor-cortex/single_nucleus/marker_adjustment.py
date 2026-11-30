#!/usr/bin/env python3
"""ALS motor cortex: donor-corrected, one-click marker-adjusted subtype robustness analysis.

PLACE THIS SCRIPT NEXT TO deconvolve_cell_types.py:
  ./single_nucleus/
Then press Run. No command-line arguments are required.

PURPOSE
-------
The previous quantitative cell-fraction deconvolution did not pass transfer/QC checks,
but the bulk cell-type marker scores were reproducible across independent marker splits.
This script therefore asks a narrower, defensible question:

    How much of the pathway-level association with the fixed C1-C7 labels remains
    after accounting for reproducible cell-type-associated marker expression?

IMPORTANT INTERPRETATION
------------------------
* Marker scores are NOT cell fractions.
* Persistence after marker adjustment does NOT prove cell-intrinsic biology or
  composition independence.
* C1-C7 were discovered from these same bulk transcriptomes; this is a robustness
  / sensitivity analysis, NOT independent validation.
* The script never changes or re-derives the original subtype labels.

INPUTS
------
Reuses the already-working original bulk loader and the completed marker audit:
  deconvolve_cell_types.py
  ../results_motor_cortex/cell_type_deconvolution/marker_signature_audit/

OUTPUTS ONLY TO
---------------
  ../results_motor_cortex/cell_type_deconvolution/marker_adjusted_subtype_robustness_donor_fixed/

Donor-corrected results are written to a NEW sibling folder and do not overwrite earlier runs.
"""
from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = HERE / "deconvolve_cell_types.py"
AUDIT = (
    ROOT / "results_motor_cortex" / "cell_type_deconvolution" / "marker_signature_audit"
)
OUT = (
    ROOT
    / "results_motor_cortex"
    / "cell_type_deconvolution"
    / "marker_adjusted_subtype_robustness_donor_fixed"
)

CELL_TYPES = [
    "Excitatory",
    "Inhibitory",
    "Astrocytes",
    "Microglia",
    "Oligodendrocytes",
    "OPCs",
    "Vascular",
]
EPS = 1e-12
N_ONE_PER_DONOR = 100
N_CLUSTER_BOOTSTRAPS = 100
RANDOM_SEED = 20260921
LOG = logging.getLogger("marker_adjusted_subtype_robustness")


def fail(msg: str):
    raise RuntimeError(msg)


def require_inputs():
    needed = [
        BASE,
        AUDIT / "bulk_marker_scores_full.csv",
        AUDIT / "bulk_marker_scores_odd.csv",
        AUDIT / "bulk_marker_scores_even.csv",
        AUDIT / "marker_counts_and_eligibility.csv",
        AUDIT / "marker_gene_expression_QC.csv",
        AUDIT / "marker_split_reliability.csv",
        ROOT / "results_motor_cortex" / "labels_k7.csv",
        ROOT / "load_data.py",
        ROOT / "prepare_data.py",
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        fail("Missing required existing inputs:\n  " + "\n  ".join(missing))


def load_base():
    sys.path.insert(0, str(HERE))
    import deconvolve_cell_types as base

    return base


def load_bulk(base):
    LOG.info(
        "Loading original bulk data, fixed C1-C7 labels, and original GSVA pathways."
    )
    genes, _cpm, pathways, labels, meta = base.load_bulk(ROOT, base.BULK)
    samples = pd.Index(labels.index.astype(str), name="sample_id")
    pathways.index = pathways.index.astype(str)
    if not pathways.index.equals(samples):
        pathways = pathways.loc[samples]
    if pathways.shape[0] != 600 or pathways.shape[1] < 1000:
        fail(f"Unexpected pathway matrix dimensions: {pathways.shape}")
    if labels.nunique() != 7 or set(labels.unique()) != set(range(1, 8)):
        fail("Fixed labels are not C1-C7.")
    if meta.donor.nunique() != 348:
        fail(f"Expected 348 bulk donors, found {meta.donor.nunique()}.")
    return genes, pathways.astype(float), labels.astype(int), meta


def load_score_panel(name: str, samples: pd.Index, eligible: list[str]) -> pd.DataFrame:
    p = AUDIT / f"bulk_marker_scores_{name}.csv"
    x = pd.read_csv(p, index_col=0)
    x.index = x.index.astype(str)
    missing = samples.difference(x.index)
    extra = x.index.difference(samples)
    if len(missing) or len(extra):
        fail(
            f"{p.name}: sample IDs differ from fixed bulk cohort. missing={len(missing)}, extra={len(extra)}"
        )
    x = x.loc[samples, eligible].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(x.to_numpy(float)).all():
        fail(f"{p.name}: non-finite marker scores.")
    return x


def standardize_frame(x: pd.DataFrame) -> pd.DataFrame:
    arr = x.to_numpy(float)
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1)
    if (sd <= EPS).any():
        bad = list(x.columns[sd <= EPS])
        fail(f"Zero-variance marker score(s): {bad}")
    return pd.DataFrame((arr - mu) / sd, index=x.index, columns=x.columns)


def tissue_design(tissue: np.ndarray) -> np.ndarray:
    # Full tissue indicators provide the intercept; avoids arbitrary reference-level dependence.
    return pd.get_dummies(pd.Series(tissue, dtype="category"), dtype=float).to_numpy()


def subtype_design(subtype: np.ndarray) -> np.ndarray:
    # Omit one level because tissue design already spans the intercept.
    d = pd.get_dummies(pd.Series(subtype, dtype="category"), dtype=float).to_numpy()
    if d.shape[1] != 7:
        fail("Subtype design does not contain seven levels.")
    return d[:, :-1]


def residual_ss(
    Y: np.ndarray, X: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Unweighted or donor-balanced weighted RSS, for descriptive partial R2."""
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if (
            w.shape != (Y.shape[0],)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or not (w > 0).any()
        ):
            fail("Invalid nonnegative sample weights.")
        # Scaling all weights by a constant does not change partial R2.
        root_w = np.sqrt(w / np.mean(w[w > 0]))
        X = X * root_w[:, None]
        Y = Y * root_w[:, None]
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ coef
    return np.sum(resid * resid, axis=0)


def partial_r2_from_rss(rss_reduced: np.ndarray, rss_full: np.ndarray) -> np.ndarray:
    out = np.full_like(rss_reduced, np.nan, dtype=float)
    ok = np.isfinite(rss_reduced) & np.isfinite(rss_full) & (rss_reduced > EPS)
    out[ok] = (rss_reduced[ok] - rss_full[ok]) / rss_reduced[ok]
    # Numerical noise can produce values just outside [0,1].
    out[ok] = np.clip(out[ok], 0.0, 1.0)
    return out


def analyze_panel(
    pathways: pd.DataFrame,
    labels: pd.Series,
    tissue: np.ndarray,
    marker_scores: pd.DataFrame,
    panel_name: str,
    weights: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute descriptive subtype partial R2, optionally balancing donors."""
    Y = pathways.to_numpy(float)
    T = tissue_design(tissue)
    S = subtype_design(labels.to_numpy(int))
    M = standardize_frame(marker_scores).to_numpy(float)

    X_tissue = T
    X_tissue_subtype = np.column_stack([T, S])
    X_marker = np.column_stack([T, M])
    X_marker_subtype = np.column_stack([T, M, S])

    for nm, X in [
        ("tissue", X_tissue),
        ("tissue+subtype", X_tissue_subtype),
        ("tissue+markers", X_marker),
        ("tissue+markers+subtype", X_marker_subtype),
    ]:
        if np.linalg.matrix_rank(X) < X.shape[1]:
            fail(
                f"Rank-deficient design for {panel_name}: {nm} ({np.linalg.matrix_rank(X)}/{X.shape[1]})."
            )

    rss_t = residual_ss(Y, X_tissue, weights)
    rss_ts = residual_ss(Y, X_tissue_subtype, weights)
    rss_tm = residual_ss(Y, X_marker, weights)
    rss_tms = residual_ss(Y, X_marker_subtype, weights)

    base = partial_r2_from_rss(rss_t, rss_ts)
    adj = partial_r2_from_rss(rss_tm, rss_tms)
    retention = np.full(len(base), np.nan)
    good = np.isfinite(base) & np.isfinite(adj) & (base > EPS)
    retention[good] = adj[good] / base[good]

    # How much pathway variance is associated with the marker scores beyond tissue alone?
    marker_pr2 = partial_r2_from_rss(rss_t, rss_tm)

    return pd.DataFrame(
        {
            "pathway": pathways.columns.astype(str),
            "baseline_subtype_partial_R2_after_tissue": base,
            "marker_adjusted_subtype_partial_R2": adj,
            "retention_ratio_adjusted_over_baseline": retention,
            "absolute_change_in_subtype_partial_R2": adj - base,
            "marker_score_partial_R2_after_tissue": marker_pr2,
            "marker_panel": panel_name,
        }
    )


def donor_memberships(
    samples: pd.Index, labels: pd.Series, meta: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """One donor can contribute multiple tissues AND multiple subtype labels.

    NEVER average a donor's pathways while assigning it a single subtype.
    """
    donor = meta.loc[samples, "donor"]
    tissue = meta.loc[samples, "tissue"]
    if (
        donor.isna().any()
        or donor.astype(str).str.strip().isin(["", "nan", "None"]).any()
    ):
        fail("Missing donor ID; cannot perform donor-corrected analysis.")
    key = pd.DataFrame(
        {
            "sample_id": samples.astype(str),
            "donor": donor.astype(str).to_numpy(),
            "tissue": tissue.astype(str).to_numpy(),
            "subtype": labels.loc[samples].to_numpy(dtype=int),
        }
    )
    if key.sample_id.duplicated().any():
        fail("Duplicate bulk sample IDs.")
    groups = {
        str(d): np.asarray(idx, dtype=int)
        for d, idx in key.groupby("donor", sort=True).indices.items()
    }
    if len(groups) != 348 or sum(len(idx) for idx in groups.values()) != len(samples):
        fail(
            f"Unexpected donor membership: {len(groups)} donors / {sum(len(i) for i in groups.values())} rows."
        )
    if any((idx < 0).any() or (idx >= len(samples)).any() for idx in groups.values()):
        fail("Invalid donor index alignment.")
    inv = (
        key.groupby("donor", sort=True)
        .agg(
            n_samples=("sample_id", "size"),
            n_tissues=("tissue", "nunique"),
            n_subtypes=("subtype", "nunique"),
            subtypes=("subtype", lambda vals: ",".join(map(str, sorted(set(vals))))),
            sample_ids=("sample_id", lambda vals: ";".join(vals)),
        )
        .reset_index()
    )
    return inv, groups


def equal_donor_weights(groups: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Each donor has total weight 1, whether supplying one or three samples."""
    w = np.zeros(n, dtype=float)
    for rows in groups.values():
        w[rows] = 1.0 / len(rows)
    if not np.isclose(w.sum(), len(groups)) or not (w > 0).all():
        fail("Equal-donor weighting failed.")
    return w


def repeat_one_sample_per_donor(
    groups: dict[str, np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Pick exactly one original sample for every donor, preserving its original label."""
    idx = np.array([rng.choice(rows) for rows in groups.values()], dtype=int)
    if len(idx) != len(groups) or len(np.unique(idx)) != len(groups):
        fail("One-per-donor selection did not return unique rows.")
    return np.sort(idx)


def cluster_bootstrap_weights(
    groups: dict[str, np.ndarray], rng: np.random.Generator, n: int
) -> np.ndarray:
    """Bootstrap WHOLE donors; each draw retains all of that donor's samples and labels.

    For a donor drawn k times, its original samples have weight k/n_samples.
    This is equivalent to replicating the donor block k times with equal donor weight.
    """
    donors = np.array(list(groups))
    draws = rng.choice(donors, size=len(donors), replace=True)
    multiplicity = pd.Series(draws).value_counts().to_dict()
    w = np.zeros(n, dtype=float)
    for donor, rows in groups.items():
        w[rows] = multiplicity.get(donor, 0) / len(rows)
    if not np.isclose(w.sum(), len(donors)):
        fail("Cluster bootstrap did not preserve donor draw count.")
    return w


def resample_summary(df: pd.DataFrame) -> dict:
    base = df.baseline_subtype_partial_R2_after_tissue.to_numpy(float)
    adj = df.marker_adjusted_subtype_partial_R2.to_numpy(float)
    strong = np.isfinite(base) & (base >= 0.10)
    return {
        "median_baseline_subtype_partial_R2": float(np.nanmedian(base)),
        "median_marker_adjusted_subtype_partial_R2": float(np.nanmedian(adj)),
        "fraction_baseline_ge_010_remaining_ge_010": (
            float(np.mean(adj[strong] >= 0.10)) if strong.any() else float("nan")
        ),
        "number_baseline_ge_010": int(strong.sum()),
    }


def repeat_donor_sensitivity(
    pathways: pd.DataFrame,
    labels: pd.Series,
    tissue: np.ndarray,
    scores: pd.DataFrame,
    groups: dict[str, np.ndarray],
    primary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exactly one sample per donor in every draw, no invalid averaging of subtypes."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    base_runs, adj_runs = [], []
    for iteration in range(N_ONE_PER_DONOR):
        idx = repeat_one_sample_per_donor(groups, rng)
        sub = analyze_panel(
            pathways.iloc[idx],
            labels.iloc[idx],
            tissue[idx],
            scores.iloc[idx],
            f"one_per_donor_{iteration + 1}",
        )
        if len(idx) != len(groups):
            fail("A one-per-donor replicate has the wrong number of samples.")
        metrics = resample_summary(sub)
        rows.append(
            {
                "method": "one_sample_per_donor",
                "replicate": iteration + 1,
                "n_rows": len(idx),
                "n_distinct_donors": len(groups),
                **metrics,
            }
        )
        base_runs.append(sub.baseline_subtype_partial_R2_after_tissue.to_numpy(float))
        adj_runs.append(sub.marker_adjusted_subtype_partial_R2.to_numpy(float))
        if (iteration + 1) % 20 == 0:
            LOG.info(
                "One-sample-per-donor analyses: %d/%d", iteration + 1, N_ONE_PER_DONOR
            )
    bas = np.vstack(base_runs)
    adj = np.vstack(adj_runs)
    report = pd.DataFrame(
        {
            "pathway": pathways.columns.astype(str),
            "original_baseline_partial_R2": primary.baseline_subtype_partial_R2_after_tissue,
            "original_marker_adjusted_partial_R2": primary.marker_adjusted_subtype_partial_R2,
            "baseline_median": np.nanmedian(bas, axis=0),
            "baseline_p025": np.nanquantile(bas, 0.025, axis=0),
            "baseline_p975": np.nanquantile(bas, 0.975, axis=0),
            "adjusted_median": np.nanmedian(adj, axis=0),
            "adjusted_p025": np.nanquantile(adj, 0.025, axis=0),
            "adjusted_p975": np.nanquantile(adj, 0.975, axis=0),
            "fraction_replicates_adjusted_ge_010": np.mean(adj >= 0.10, axis=0),
        }
    )
    return pd.DataFrame(rows), report


def bootstrap_donor_sensitivity(
    pathways: pd.DataFrame,
    labels: pd.Series,
    tissue: np.ndarray,
    scores: pd.DataFrame,
    groups: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Donor-block bootstrap of descriptive pathway associations, equal donor weights.

    Percentile bounds capture donor-resampling variation, NOT independent validation.
    """
    rng = np.random.default_rng(RANDOM_SEED + 1)
    n = len(pathways)
    rows, adjusted = [], []
    for iteration in range(N_CLUSTER_BOOTSTRAPS):
        weights = cluster_bootstrap_weights(groups, rng, n)
        result = analyze_panel(
            pathways,
            labels,
            tissue,
            scores,
            f"donor_block_bootstrap_{iteration + 1}",
            weights=weights,
        )
        metrics = resample_summary(result)
        rows.append(
            {
                "method": "donor_block_bootstrap",
                "replicate": iteration + 1,
                "n_rows_in_original": n,
                "n_distinct_donors_drawn": int(
                    sum(np.any(weights[ix] > 0) for ix in groups.values())
                ),
                **metrics,
            }
        )
        adjusted.append(result.marker_adjusted_subtype_partial_R2.to_numpy(float))
        if (iteration + 1) % 20 == 0:
            LOG.info(
                "Donor-block bootstrap analyses: %d/%d",
                iteration + 1,
                N_CLUSTER_BOOTSTRAPS,
            )
    mat = np.vstack(adjusted)
    report = pd.DataFrame(
        {
            "pathway": pathways.columns.astype(str),
            "adjusted_bootstrap_median": np.nanmedian(mat, axis=0),
            "adjusted_bootstrap_p025": np.nanquantile(mat, 0.025, axis=0),
            "adjusted_bootstrap_p975": np.nanquantile(mat, 0.975, axis=0),
            "fraction_bootstrap_adjusted_ge_010": np.mean(mat >= 0.10, axis=0),
        }
    )
    return pd.DataFrame(rows), report


def compute_vif_and_corr(scores: pd.DataFrame):
    Z = standardize_frame(scores)
    corr = Z.corr(method="spearman")
    rows = []
    arr = Z.to_numpy(float)
    for j, col in enumerate(Z.columns):
        y = arr[:, j]
        others = np.delete(arr, j, axis=1)
        X = np.column_stack([np.ones(len(y)), others])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        den = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - pred) ** 2) / den if den > EPS else np.nan
        vif = 1 / (1 - r2) if np.isfinite(r2) and r2 < 1 - 1e-12 else np.inf
        rows.append(
            {
                "cell_type_marker_score": col,
                "R2_from_other_marker_scores": r2,
                "VIF": vif,
            }
        )
    return corr, pd.DataFrame(rows)


def find_reactome_gmt() -> Path | None:
    candidates = []
    for base in [ROOT, HERE]:
        try:
            candidates.extend(
                [p for p in base.glob("*.gmt") if "reactome" in p.name.lower()]
            )
            candidates.extend(
                [p for p in base.glob("*/*.gmt") if "reactome" in p.name.lower()]
            )
        except Exception:
            pass
    # preserve order, unique resolved paths
    seen = []
    for p in candidates:
        if p.is_file() and p.resolve() not in [q.resolve() for q in seen]:
            seen.append(p)
    return seen[0] if len(seen) == 1 else None


def parse_gmt_overlap(
    gmt: Path, pathway_names: pd.Index, marker_qc: pd.DataFrame
) -> pd.DataFrame:
    marker_genes = set(
        marker_qc.loc[marker_qc["passes_bulk_expression_QC"].astype(bool), "gene"]
        .astype(str)
        .str.upper()
    )
    rows = []
    with gmt.open("r", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0]
            genes = {g.upper() for g in parts[2:] if g}
            rows.append(
                {
                    "pathway": name,
                    "n_pathway_genes": len(genes),
                    "n_cell_marker_genes_overlap": len(genes & marker_genes),
                    "fraction_pathway_genes_that_are_cell_markers": len(
                        genes & marker_genes
                    )
                    / len(genes)
                    if genes
                    else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # The GSVA matrix names should match the GMT term names exactly in the original pipeline.
    requested = pd.DataFrame({"pathway": pathway_names.astype(str)})
    return requested.merge(out, on="pathway", how="left", validate="one_to_one")


def summarize_results(
    full: pd.DataFrame,
    odd: pd.DataFrame,
    even: pd.DataFrame,
    donor_bal: pd.DataFrame,
    overlap: pd.DataFrame | None,
) -> dict:
    def metrics(df):
        b = df.baseline_subtype_partial_R2_after_tissue.to_numpy(float)
        a = df.marker_adjusted_subtype_partial_R2.to_numpy(float)
        r = df.retention_ratio_adjusted_over_baseline.to_numpy(float)
        strong = np.isfinite(b) & (b >= 0.10)
        return {
            "n_pathways": int(len(df)),
            "median_baseline_subtype_partial_R2": float(np.nanmedian(b)),
            "median_marker_adjusted_subtype_partial_R2": float(np.nanmedian(a)),
            "median_retention_ratio_all_pathways_with_nonzero_baseline": float(
                np.nanmedian(r)
            ),
            "n_pathways_baseline_partial_R2_ge_0.10": int(strong.sum()),
            "n_of_those_adjusted_partial_R2_ge_0.10": int(np.sum(strong & (a >= 0.10))),
            "fraction_of_baseline_ge_0.10_remaining_ge_0.10": float(
                np.mean(a[strong] >= 0.10)
            )
            if strong.any()
            else np.nan,
            "median_retention_among_baseline_ge_0.10": float(np.nanmedian(r[strong]))
            if strong.any()
            else np.nan,
        }

    out = {
        "full_marker_panel": metrics(full),
        "odd_marker_panel": metrics(odd),
        "even_marker_panel": metrics(even),
        "equal_donor_weighted_full_panel": metrics(donor_bal),
    }
    # Agreement of adjusted pathway results across independent marker panels.
    m = full[["pathway", "marker_adjusted_subtype_partial_R2"]].merge(
        odd[["pathway", "marker_adjusted_subtype_partial_R2"]],
        on="pathway",
        suffixes=("_full", "_odd"),
    )
    m = m.merge(even[["pathway", "marker_adjusted_subtype_partial_R2"]], on="pathway")
    m = m.rename(
        columns={
            "marker_adjusted_subtype_partial_R2": "marker_adjusted_subtype_partial_R2_even"
        }
    )
    out["split_panel_agreement"] = {
        "spearman_full_vs_odd": float(
            m[
                [
                    "marker_adjusted_subtype_partial_R2_full",
                    "marker_adjusted_subtype_partial_R2_odd",
                ]
            ]
            .corr(method="spearman")
            .iloc[0, 1]
        ),
        "spearman_full_vs_even": float(
            m[
                [
                    "marker_adjusted_subtype_partial_R2_full",
                    "marker_adjusted_subtype_partial_R2_even",
                ]
            ]
            .corr(method="spearman")
            .iloc[0, 1]
        ),
        "spearman_odd_vs_even": float(
            m[
                [
                    "marker_adjusted_subtype_partial_R2_odd",
                    "marker_adjusted_subtype_partial_R2_even",
                ]
            ]
            .corr(method="spearman")
            .iloc[0, 1]
        ),
    }
    if (
        overlap is not None
        and not overlap.empty
        and "n_cell_marker_genes_overlap" in overlap
    ):
        ov = full.merge(overlap, on="pathway", how="left")
        zero = ov.n_cell_marker_genes_overlap.fillna(-1).eq(0)
        if zero.any():
            out["zero_marker_gene_overlap_pathways"] = metrics(ov.loc[zero])
            out["zero_marker_gene_overlap_pathways"]["n_zero_overlap_pathways"] = int(
                zero.sum()
            )
    return out


def make_plots(full: pd.DataFrame):
    x = full.baseline_subtype_partial_R2_after_tissue.to_numpy(float)
    y = full.marker_adjusted_subtype_partial_R2.to_numpy(float)
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.scatter(x, y, s=12, alpha=0.45)
    lim = max(0.05, float(np.nanmax([x, y])))
    ax.plot([0, lim], [0, lim], "--", linewidth=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Subtype partial R² after tissue adjustment")
    ax.set_ylabel("Subtype partial R² after tissue + marker-score adjustment")
    ax.set_title("Pathway-level subtype robustness to cell-marker adjustment")
    fig.tight_layout()
    fig.savefig(OUT / "baseline_vs_marker_adjusted_subtype_partial_R2.png", dpi=220)
    plt.close(fig)

    r = full.retention_ratio_adjusted_over_baseline.to_numpy(float)
    r = r[np.isfinite(r) & (x > 0.01)]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(np.clip(r, 0, 2), bins=40)
    ax.axvline(1.0, linestyle="--", linewidth=1)
    ax.set_xlabel("Adjusted / baseline subtype partial R² (clipped at 2 for display)")
    ax.set_ylabel("Number of pathways")
    ax.set_title("Retention of subtype-associated pathway variation")
    fig.tight_layout()
    fig.savefig(OUT / "subtype_partial_R2_retention_histogram.png", dpi=220)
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
    base = load_base()
    genes, pathways, labels, meta = load_bulk(base)
    samples = pd.Index(labels.index.astype(str), name="sample_id")

    counts = pd.read_csv(AUDIT / "marker_counts_and_eligibility.csv")
    eligible = (
        counts.loc[counts.score_eligible.astype(bool), "cell_type"].astype(str).tolist()
    )
    eligible = [c for c in CELL_TYPES if c in eligible]
    if len(eligible) < 5:
        fail(f"Only {len(eligible)} marker classes are eligible; expected at least 5.")
    LOG.info("Eligible marker-score classes: %s", ", ".join(eligible))

    full_scores = load_score_panel("full", samples, eligible)
    odd_scores = load_score_panel("odd", samples, eligible)
    even_scores = load_score_panel("even", samples, eligible)

    corr, vif = compute_vif_and_corr(full_scores)
    corr.to_csv(OUT / "marker_score_spearman_correlations.csv")
    vif.to_csv(OUT / "marker_score_VIF.csv", index=False)
    LOG.info(
        "Marker-score VIF range: %.2f to %.2f",
        float(vif.VIF.min()),
        float(vif.VIF.max()),
    )

    tissue = meta.loc[samples, "tissue"].astype(str).to_numpy()
    LOG.info("Analyzing %d pathways using full marker panel.", pathways.shape[1])
    res_full = analyze_panel(pathways, labels, tissue, full_scores, "full")
    LOG.info("Repeating with independent odd/even marker splits.")
    res_odd = analyze_panel(pathways, labels, tissue, odd_scores, "odd")
    res_even = analyze_panel(pathways, labels, tissue, even_scores, "even")

    res_full.to_csv(OUT / "pathway_subtype_robustness_FULL_MARKERS.csv", index=False)
    res_odd.to_csv(OUT / "pathway_subtype_robustness_ODD_MARKERS.csv", index=False)
    res_even.to_csv(OUT / "pathway_subtype_robustness_EVEN_MARKERS.csv", index=False)

    LOG.info(
        "Correcting donor handling: preserve original sample-level subtype labels."
    )
    inventory, groups = donor_memberships(samples, labels, meta)
    inventory.to_csv(OUT / "donor_sample_inventory.csv", index=False)
    n_cross = int((inventory.n_subtypes > 1).sum())
    n_repeated = int((inventory.n_samples > 1).sum())
    LOG.info(
        "Found %d donors, %d repeated donors, %d with multiple subtype labels.",
        len(groups),
        n_repeated,
        n_cross,
    )
    if n_repeated == 0:
        fail(
            "No repeated donors detected; donor sensitivity would be unnecessary. Check donor IDs."
        )
    donor_weights = equal_donor_weights(groups, len(samples))
    donor_res = analyze_panel(
        pathways,
        labels,
        tissue,
        full_scores,
        "full_equal_donor_weight",
        weights=donor_weights,
    )
    donor_res.to_csv(
        OUT / "pathway_subtype_robustness_DONOR_EQUAL_WEIGHT.csv", index=False
    )
    LOG.info("Running %d one-sample-per-donor replicates.", N_ONE_PER_DONOR)
    select_metrics, select_pathways = repeat_donor_sensitivity(
        pathways, labels, tissue, full_scores, groups, res_full
    )
    select_metrics.to_csv(OUT / "one_per_donor_replicate_summaries.csv", index=False)
    select_pathways.to_csv(OUT / "pathway_one_per_donor_sensitivity.csv", index=False)
    LOG.info("Running %d donor-block bootstrap replicates.", N_CLUSTER_BOOTSTRAPS)
    bootstrap_metrics, bootstrap_pathways = bootstrap_donor_sensitivity(
        pathways, labels, tissue, full_scores, groups
    )
    bootstrap_metrics.to_csv(
        OUT / "donor_block_bootstrap_replicate_summaries.csv", index=False
    )
    bootstrap_pathways.to_csv(
        OUT / "pathway_donor_block_bootstrap_sensitivity.csv", index=False
    )

    # Optional Reactome marker-gene overlap audit. Never required for core analysis.
    overlap = None
    gmt = find_reactome_gmt()
    if gmt is not None:
        LOG.info("Found Reactome GMT for marker-overlap audit: %s", gmt)
        marker_qc = pd.read_csv(AUDIT / "marker_gene_expression_QC.csv")
        overlap = parse_gmt_overlap(gmt, pathways.columns, marker_qc)
        overlap.to_csv(
            OUT / "reactome_pathway_cell_marker_gene_overlap.csv", index=False
        )
    else:
        (OUT / "reactome_overlap_NOT_RUN.txt").write_text(
            "No single unambiguous Reactome GMT file was found near the analysis directory.\n"
            "This does not affect the core marker-adjusted robustness analysis.\n"
        )
        LOG.warning(
            "Reactome GMT not uniquely located; optional gene-overlap audit skipped."
        )

    summary = summarize_results(res_full, res_odd, res_even, donor_res, overlap)
    summary.update(
        {
            "donor_handling": {
                "method": "Sample-level subtype labels preserved; equal-donor weights, one-sample-per-donor resampling, and whole-donor block bootstrap.",
                "n_repeated_donors": n_repeated,
                "n_donors_with_multiple_original_subtype_labels": n_cross,
                "n_one_sample_per_donor_draws": N_ONE_PER_DONOR,
                "n_donor_block_bootstraps": N_CLUSTER_BOOTSTRAPS,
                "random_seed": RANDOM_SEED,
                "one_per_donor_median_adjusted_R2_across_draws": float(
                    select_metrics.median_marker_adjusted_subtype_partial_R2.median()
                ),
                "one_per_donor_adjusted_R2_median_2p5_to_97p5_of_draws": [
                    float(x)
                    for x in select_metrics.median_marker_adjusted_subtype_partial_R2.quantile(
                        [0.025, 0.975]
                    )
                ],
                "bootstrap_median_adjusted_R2_across_draws": float(
                    bootstrap_metrics.median_marker_adjusted_subtype_partial_R2.median()
                ),
                "bootstrap_adjusted_R2_median_2p5_to_97p5_of_draws": [
                    float(x)
                    for x in bootstrap_metrics.median_marker_adjusted_subtype_partial_R2.quantile(
                        [0.025, 0.975]
                    )
                ],
                "note": "One-per-donor percentile ranges measure sample-choice sensitivity, not confidence intervals. Block bootstrap quantifies donor-sampling variation for in-sample descriptive associations and does not correct discovery-data reuse or prove composition independence. Equal donor weights alone do not correct correlated errors for p-values; no p-values are calculated here.",
            },
            "n_bulk_samples": int(len(samples)),
            "n_bulk_donors": int(meta.loc[samples, "donor"].nunique()),
            "n_pathways": int(pathways.shape[1]),
            "eligible_marker_score_classes": eligible,
            "max_marker_score_VIF": float(vif.VIF.max()),
            "median_marker_score_VIF": float(vif.VIF.median()),
            "interpretation_guardrail": (
                "Marker-score adjustment is a sensitivity analysis, not cell-fraction deconvolution. "
                "Persistence of subtype pathway associations after adjustment does not prove composition independence "
                "or cell-intrinsic states. C1-C7 were discovered in the same bulk transcriptomes, so this is not "
                "independent validation."
            ),
        }
    )
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str))

    make_plots(res_full)

    f = summary["full_marker_panel"]
    split = summary["split_panel_agreement"]
    report = [
        "MARKER-ADJUSTED SUBTYPE ROBUSTNESS ANALYSIS",
        "=" * 48,
        f"Bulk samples: {len(samples)}; donors: {meta.loc[samples, 'donor'].nunique()}; pathways: {pathways.shape[1]}.",
        f"Marker-score classes adjusted for: {', '.join(eligible)}.",
        "",
        "Primary full-panel summary:",
        f"  Median baseline subtype partial R2: {f['median_baseline_subtype_partial_R2']:.3f}",
        f"  Median marker-adjusted subtype partial R2: {f['median_marker_adjusted_subtype_partial_R2']:.3f}",
        f"  Baseline pathways with partial R2 >= 0.10: {f['n_pathways_baseline_partial_R2_ge_0.10']}",
        f"  Of those, adjusted partial R2 still >= 0.10: {f['n_of_those_adjusted_partial_R2_ge_0.10']}",
        f"  Median retention among baseline >= 0.10 pathways: {f['median_retention_among_baseline_ge_0.10']:.3f}",
        "",
        "Corrected donor handling:",
        f"  Repeated donors: {n_repeated}; donors with multiple subtype labels: {n_cross}.",
        f"  Equal-donor-weighted median adjusted partial R2: {summary['equal_donor_weighted_full_panel']['median_marker_adjusted_subtype_partial_R2']:.3f}",
        f"  One-per-donor median adjusted partial R2 across {N_ONE_PER_DONOR} draws: {summary['donor_handling']['one_per_donor_median_adjusted_R2_across_draws']:.3f}",
        f"  Whole-donor bootstrap median adjusted partial R2 across {N_CLUSTER_BOOTSTRAPS} draws: {summary['donor_handling']['bootstrap_median_adjusted_R2_across_draws']:.3f}",
        "  Percentile ranges from one-per-donor draws are NOT confidence intervals.",
        "  The original donor-stratum averaging was invalid: donor x tissue x subtype gave 600 distinct groups.",
        "",
        "Independent marker-split agreement (adjusted pathway partial R2):",
        f"  Full vs odd Spearman: {split['spearman_full_vs_odd']:.3f}",
        f"  Full vs even Spearman: {split['spearman_full_vs_even']:.3f}",
        f"  Odd vs even Spearman: {split['spearman_odd_vs_even']:.3f}",
        "",
        "IMPORTANT:",
        "  These marker scores are NOT cell percentages.",
        "  This analysis cannot prove cell-composition independence or cell-intrinsic biology.",
        "  C1-C7 were discovered from the same bulk expression data; this is a robustness analysis, not validation.",
        "",
        "Main outputs:",
        "  pathway_subtype_robustness_FULL_MARKERS.csv",
        "  pathway_subtype_robustness_ODD_MARKERS.csv",
        "  pathway_subtype_robustness_EVEN_MARKERS.csv",
        "  pathway_subtype_robustness_DONOR_EQUAL_WEIGHT.csv",
        "  donor_sample_inventory.csv",
        "  pathway_one_per_donor_sensitivity.csv",
        "  pathway_donor_block_bootstrap_sensitivity.csv",
        "  marker_score_spearman_correlations.csv / marker_score_VIF.csv",
        "  baseline_vs_marker_adjusted_subtype_partial_R2.png",
        "  subtype_partial_R2_retention_histogram.png",
        "  SUMMARY.json",
    ]
    (OUT / "READ_ME_FIRST.txt").write_text("\n".join(report) + "\n")
    LOG.info("FINISHED. Results written to %s", OUT)
    print("\n" + "\n".join(report))


def self_test():
    rng = np.random.default_rng(7)
    n = 210
    p = 80
    subtype = np.repeat(np.arange(1, 8), n // 7)
    tissue = np.tile(np.array(["A", "B", "C"]), n // 3 + 1)[:n]
    scores = pd.DataFrame(rng.normal(size=(n, 7)), columns=CELL_TYPES)
    # Make subtype partly associated with marker expression and pathways, leaving residual direct subtype signal.
    scores["Excitatory"] += (subtype == 7) * 0.8
    S = pd.get_dummies(pd.Series(subtype), dtype=float).to_numpy()[:, :-1]
    Y = (
        0.4 * scores.to_numpy() @ rng.normal(size=(7, p))
        + 0.35 * S @ rng.normal(size=(6, p))
        + rng.normal(size=(n, p))
    )
    paths = pd.DataFrame(Y, columns=[f"P{i}" for i in range(p)])
    labels = pd.Series(subtype, index=paths.index)
    res = analyze_panel(paths, labels, tissue, scores, "test")
    assert len(res) == p
    assert np.nanmedian(res.baseline_subtype_partial_R2_after_tissue) > 0
    assert np.nanmedian(res.marker_adjusted_subtype_partial_R2) >= 0
    corr, vif = compute_vif_and_corr(scores)
    assert corr.shape == (7, 7) and len(vif) == 7
    # Deliberately give two samples from each donor different subtype labels;
    # the corrected approach must NEVER collapse or relabel either sample.
    donor_samples = pd.Index([f"sample_{i}" for i in range(696)])
    donor_meta = pd.DataFrame(
        {
            "donor": [f"donor_{i // 2}" for i in range(696)],
            "tissue": ["A" if i % 2 == 0 else "B" for i in range(696)],
        },
        index=donor_samples,
    )
    donor_labels = pd.Series(np.tile([1, 2], 348), index=donor_samples)
    inv, groups = donor_memberships(donor_samples, donor_labels, donor_meta)
    assert len(groups) == 348 and len(inv) == 348 and (inv.n_subtypes == 2).all()
    w = equal_donor_weights(groups, 696)
    assert np.allclose(w, 0.5) and np.isclose(w.sum(), 348)
    rng = np.random.default_rng(7)
    idx = repeat_one_sample_per_donor(groups, rng)
    assert len(idx) == 348 and len(np.unique(idx)) == 348
    assert donor_meta.iloc[idx].donor.nunique() == 348
    assert (donor_labels.iloc[idx].to_numpy() == donor_labels.to_numpy()[idx]).all()
    boot = cluster_bootstrap_weights(groups, rng, 696)
    assert np.isclose(boot.sum(), 348)
    assert np.allclose(boot[::2], boot[1::2])
    assert (boot == 0).any() and (boot > 0).any()
    print(
        "SELF-TEST PASSED: pathway partial R2; 348 donors with cross-subtype pairs; equal-donor weights; one-per-donor sampling; whole-donor bootstrap."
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
