from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ranksums


# PATH SETUP

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


from load_data import build_data_multiindex_matrix
from prepare_data import prepare_data_for_clustering


# CONFIGURATION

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

DATA_DIR = (
    Path(
        os.environ.get(
            "ALS_BULK_DATA",
            Path(__file__).resolve().parents[1] / "data" / "Postmortem_Tissue_Core",
        )
    )
    .expanduser()
    .resolve()
)

RESULTS_DIR = PROJECT_DIR / "results_motor_cortex"

LABELS_PATH = RESULTS_DIR / "labels_k7.csv"

OUT_DIR = RESULTS_DIR / "pathway_module_inputs"

FDR_THRESHOLD = 0.05
TOP_N = 50


# BASIC HELPERS


def print_header(title: str) -> None:
    print()
    print("=" * 88)
    print(title)
    print("=" * 88)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """
    Benjamini-Hochberg FDR correction.
    Returns adjusted p-values in original order.
    """
    pvals = np.asarray(pvals, dtype=float)

    if len(pvals) == 0:
        return np.array([], dtype=float)

    pvals = np.where(
        np.isfinite(pvals),
        pvals,
        1.0,
    )

    pvals = np.clip(
        pvals,
        0.0,
        1.0,
    )

    n = len(pvals)

    order = np.argsort(pvals)
    ranked = pvals[order]

    adj_ranked = np.empty(n, dtype=float)

    running_min = 1.0

    for i in range(n - 1, -1, -1):
        rank = i + 1

        adjusted = ranked[i] * n / rank

        running_min = min(
            running_min,
            adjusted,
        )

        adj_ranked[i] = min(
            running_min,
            1.0,
        )

    out = np.empty(n, dtype=float)
    out[order] = adj_ranked

    return out


# LABEL LOADING


def load_labels(labels_path: Path) -> pd.Series:
    """
    Loads labels_k7.csv and returns:

        index = sample_id
        value = cluster integer

    Handles the current labels_k7.csv format:

        ,cluster
        GWF14-01|CGND-HRA-00296,4
        ...
    """
    if not labels_path.exists():
        raise FileNotFoundError(f"Could not find labels file: {labels_path}")

    df = pd.read_csv(labels_path)

    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        sample_col = df.columns[0]
        cluster_col = df.columns[1]

        labels = pd.Series(
            df[cluster_col].values,
            index=df[sample_col].astype(str),
            name="cluster",
        )

    else:
        possible_sample_cols = [
            col
            for col in df.columns
            if "sample" in str(col).lower()
            or "specimen" in str(col).lower()
            or "id" in str(col).lower()
        ]

        possible_cluster_cols = [
            col
            for col in df.columns
            if "cluster" in str(col).lower() or "subtype" in str(col).lower()
        ]

        if possible_sample_cols and possible_cluster_cols:
            labels = pd.Series(
                df[possible_cluster_cols[0]].values,
                index=df[possible_sample_cols[0]].astype(str),
                name="cluster",
            )

        else:
            raise ValueError(
                "Could not parse labels file columns: " f"{list(df.columns)}"
            )

    labels.index = labels.index.astype(str)

    labels = pd.to_numeric(
        labels,
        errors="coerce",
    )

    labels = labels.dropna().astype(int)

    labels = labels[labels.isin([1, 2, 3, 4, 5, 6, 7])]

    if labels.empty:
        raise ValueError(
            "Labels file was loaded, but no valid C1-C7 labels were found."
        )

    labels = labels[~labels.index.duplicated(keep="first")]

    return labels


# PATHWAY SUMMARY AND STATS


def summarize_pathway_activity_by_cluster(
    pathway_activity: pd.DataFrame,
    labels: pd.Series,
) -> pd.DataFrame:
    """
    pathway_activity:
        rows = pathways
        columns = sample_id

    labels:
        index = sample_id
        values = cluster label

    Returns:
        pathway, cluster, n, mean, median, std, min, max
    """
    common_samples = [
        sample for sample in labels.index if sample in pathway_activity.columns
    ]

    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping sample IDs between labels and pathway activity."
        )

    labels_use = labels.loc[common_samples]

    pathway_activity_use = pathway_activity.loc[
        :,
        common_samples,
    ]

    rows: List[Dict[str, object]] = []

    for pathway in pathway_activity_use.index:
        for cluster_id in sorted(labels_use.unique()):
            cluster_samples = labels_use.index[labels_use == cluster_id]

            values = pd.to_numeric(
                pathway_activity_use.loc[
                    pathway,
                    cluster_samples,
                ],
                errors="coerce",
            ).dropna()

            if values.empty:
                continue

            rows.append(
                {
                    "pathway": pathway,
                    "cluster": int(cluster_id),
                    "n": int(values.shape[0]),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": float(values.std(ddof=1)) if values.shape[0] > 1 else 0.0,
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        [
            "pathway",
            "cluster",
        ]
    ).reset_index(drop=True)

    return summary


def pathway_stats_one_vs_rest(
    pathway_activity: pd.DataFrame,
    labels: pd.Series,
    cluster_id: int,
) -> pd.DataFrame:
    """
    One-vs-rest pathway statistics for one cluster.
    """
    common_samples = [
        sample for sample in labels.index if sample in pathway_activity.columns
    ]

    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping sample IDs between labels and pathway activity."
        )

    labels_use = labels.loc[common_samples]

    path_use = pathway_activity.loc[
        :,
        common_samples,
    ]

    in_mask = labels_use == cluster_id
    out_mask = labels_use != cluster_id

    in_samples = labels_use.index[in_mask]
    out_samples = labels_use.index[out_mask]

    if len(in_samples) == 0 or len(out_samples) == 0:
        raise ValueError(f"Cluster {cluster_id} has insufficient in/out samples.")

    rows = []
    pvals = []

    for pathway in path_use.index:
        in_vals = (
            pd.to_numeric(
                path_use.loc[pathway, in_samples],
                errors="coerce",
            )
            .dropna()
            .values.astype(float)
        )

        out_vals = (
            pd.to_numeric(
                path_use.loc[pathway, out_samples],
                errors="coerce",
            )
            .dropna()
            .values.astype(float)
        )

        if len(in_vals) == 0 or len(out_vals) == 0:
            stat = np.nan
            p_value = 1.0
            mean_in = np.nan
            mean_out = np.nan
            difference = np.nan

        else:
            mean_in = float(np.mean(in_vals))
            mean_out = float(np.mean(out_vals))
            difference = mean_in - mean_out

            try:
                stat, p_value = ranksums(
                    in_vals,
                    out_vals,
                )

                p_value = float(p_value)

            except Exception:
                stat = np.nan
                p_value = 1.0

        rows.append(
            {
                "cluster": int(cluster_id),
                "pathway": pathway,
                "n_in_cluster": int(len(in_vals)),
                "n_out_cluster": int(len(out_vals)),
                "mean_in_cluster": mean_in,
                "mean_out_cluster": mean_out,
                "difference": difference,
                "wilcoxon_stat": stat,
                "p_value": p_value,
            }
        )

        pvals.append(p_value)

    stats_df = pd.DataFrame(rows)

    stats_df["fdr"] = bh_fdr(np.array(pvals, dtype=float))

    stats_df["abs_difference"] = stats_df["difference"].abs()

    stats_df = stats_df.sort_values(
        [
            "fdr",
            "abs_difference",
        ],
        ascending=[
            True,
            False,
        ],
    ).reset_index(drop=True)

    return stats_df


def derive_specificity_table(
    cluster_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Derive pathway specificity from cluster means.

    specificity_score = cluster mean - mean of other clusters
    """
    pivot = cluster_summary.pivot_table(
        index="pathway",
        columns="cluster",
        values="mean",
        aggfunc="mean",
    )

    rows: List[Dict[str, object]] = []

    for pathway, values in pivot.iterrows():
        for cluster_id in sorted(pivot.columns):
            cluster_mean = values.get(cluster_id)

            if pd.isna(cluster_mean):
                continue

            other_values = values.drop(labels=[cluster_id]).dropna()

            if other_values.empty:
                continue

            other_mean = float(other_values.mean())
            other_max = float(other_values.max())

            rows.append(
                {
                    "pathway": pathway,
                    "cluster": int(cluster_id),
                    "cluster_mean": float(cluster_mean),
                    "other_cluster_mean": other_mean,
                    "specificity_score": float(cluster_mean - other_mean),
                    "margin_over_best_other": float(cluster_mean - other_max),
                    "is_highest_cluster": bool(cluster_mean >= other_max),
                }
            )

    specificity = pd.DataFrame(rows)

    specificity = specificity.sort_values(
        [
            "cluster",
            "specificity_score",
            "cluster_mean",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    ).reset_index(drop=True)

    return specificity


def save_cluster_outputs(
    stats_df: pd.DataFrame,
    out_dir: Path,
    cluster_id: int,
) -> None:
    cluster_dir = out_dir / f"cluster_{cluster_id}"
    cluster_dir.mkdir(parents=True, exist_ok=True)

    stats_df.to_csv(
        cluster_dir / f"cluster_{cluster_id}_all_pathway_stats.csv",
        index=False,
    )

    sig_df = stats_df.loc[stats_df["fdr"] <= FDR_THRESHOLD].copy()

    sig_df.to_csv(
        cluster_dir / f"cluster_{cluster_id}_significant_pathways.csv",
        index=False,
    )

    top_pos = (
        sig_df.loc[sig_df["difference"] > 0]
        .sort_values(
            [
                "difference",
                "fdr",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .head(TOP_N)
        .copy()
    )

    top_pos.to_csv(
        cluster_dir / f"cluster_{cluster_id}_top_positive_{TOP_N}.csv",
        index=False,
    )

    top_neg = (
        sig_df.loc[sig_df["difference"] < 0]
        .sort_values(
            [
                "difference",
                "fdr",
            ],
            ascending=[
                True,
                True,
            ],
        )
        .head(TOP_N)
        .copy()
    )

    top_neg.to_csv(
        cluster_dir / f"cluster_{cluster_id}_top_negative_{TOP_N}.csv",
        index=False,
    )


# MAIN


def main() -> None:
    print_header("BUILDING ALL-REACTOME PATHWAY CLUSTER SUMMARY FOR K=7")

    print(f"Project dir: {PROJECT_DIR}")
    print(f"Data dir:    {DATA_DIR}")
    print(f"Labels:      {LABELS_PATH}")
    print(f"Output dir:  {OUT_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print_header("[1/7] Loading motor cortex count data")

    long_df, counts_matrix, _ = build_data_multiindex_matrix(
        DATA_DIR,
        TISSUE_FILES,
    )

    print("  Data loaded.")
    print(f"  Long table shape:    {long_df.shape}")
    print(f"  Counts matrix shape: {counts_matrix.shape}")

    print_header("[2/7] Preparing data and calculating GSVA pathway activity")

    prepared = prepare_data_for_clustering(counts_matrix)

    pathway_activity = prepared.pathway_activity

    print("  GSVA pathway activity ready.")
    print(
        f"  Pathway activity matrix: "
        f"{pathway_activity.shape[0]:,} pathways x "
        f"{pathway_activity.shape[1]:,} samples"
    )

    print_header("[3/7] Loading K=7 cluster labels")

    labels = load_labels(LABELS_PATH)

    print(f"  Labels loaded: {len(labels):,} samples")

    print("  Cluster counts:")
    print(labels.value_counts().sort_index().to_string())

    print_header("[4/7] Aligning samples")

    common_samples = [
        sample for sample in labels.index if sample in pathway_activity.columns
    ]

    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping sample IDs between labels and pathway activity."
        )

    labels = labels.loc[common_samples]

    pathway_activity = pathway_activity.loc[
        :,
        common_samples,
    ]

    print(f"  Overlapping samples: {len(common_samples):,}")

    pd.Series(
        common_samples,
        name="sample_id",
    ).to_csv(
        OUT_DIR / "aligned_samples.csv",
        index=False,
    )

    pathway_activity.to_csv(OUT_DIR / "all_reactome_pathway_activity_matrix.csv")

    print("  Saved aligned pathway activity matrix:")
    print(f"    {OUT_DIR / 'all_reactome_pathway_activity_matrix.csv'}")

    print_header("[5/7] Creating all-pathway cluster summary")

    cluster_summary = summarize_pathway_activity_by_cluster(
        pathway_activity=pathway_activity,
        labels=labels,
    )

    cluster_summary_path = OUT_DIR / "all_reactome_pathways_cluster_summary.csv"

    cluster_summary.to_csv(
        cluster_summary_path,
        index=False,
    )

    print(f"  Saved {len(cluster_summary):,} rows:")
    print(f"    {cluster_summary_path}")

    print_header("[6/7] Creating all-pathway specificity and one-vs-rest stats")

    specificity = derive_specificity_table(cluster_summary)

    specificity_path = OUT_DIR / "all_reactome_pathway_specificity.csv"

    specificity.to_csv(
        specificity_path,
        index=False,
    )

    print(f"  Saved {len(specificity):,} specificity rows:")
    print(f"    {specificity_path}")

    all_clusters = sorted(labels.unique().tolist())

    combined_rows = []

    for cluster_id in all_clusters:
        print(f"  Analyzing cluster {cluster_id}")

        stats_df = pathway_stats_one_vs_rest(
            pathway_activity=pathway_activity,
            labels=labels,
            cluster_id=cluster_id,
        )

        save_cluster_outputs(
            stats_df=stats_df,
            out_dir=OUT_DIR,
            cluster_id=cluster_id,
        )

        combined_rows.append(stats_df)

    combined_df = pd.concat(
        combined_rows,
        ignore_index=True,
    )

    combined_df.to_csv(
        OUT_DIR / "all_clusters_all_pathway_stats.csv",
        index=False,
    )

    top_pos_all = (
        combined_df.loc[
            (combined_df["fdr"] <= FDR_THRESHOLD) & (combined_df["difference"] > 0)
        ]
        .sort_values(
            [
                "cluster",
                "difference",
                "fdr",
            ],
            ascending=[
                True,
                False,
                True,
            ],
        )
        .groupby(
            "cluster",
            group_keys=False,
        )
        .head(TOP_N)
    )

    top_pos_all.to_csv(
        OUT_DIR / f"all_clusters_top_positive_{TOP_N}.csv",
        index=False,
    )

    top_neg_all = (
        combined_df.loc[
            (combined_df["fdr"] <= FDR_THRESHOLD) & (combined_df["difference"] < 0)
        ]
        .sort_values(
            [
                "cluster",
                "difference",
                "fdr",
            ],
            ascending=[
                True,
                True,
                True,
            ],
        )
        .groupby(
            "cluster",
            group_keys=False,
        )
        .head(TOP_N)
    )

    top_neg_all.to_csv(
        OUT_DIR / f"all_clusters_top_negative_{TOP_N}.csv",
        index=False,
    )

    print_header("[7/7] Top subtype-specific pathways")

    for cluster_id, subset in specificity.groupby("cluster"):
        subset = (
            subset.loc[subset["is_highest_cluster"]]
            .sort_values(
                [
                    "specificity_score",
                    "cluster_mean",
                ],
                ascending=[
                    False,
                    False,
                ],
            )
            .head(10)
        )

        print(f"\nC{cluster_id}")

        for _, row in subset.iterrows():
            print(
                "  "
                f"{row['pathway']} "
                f"(specificity={row['specificity_score']:.3f}, "
                f"mean={row['cluster_mean']:.3f})"
            )

    selected_input_path = OUT_DIR / "selected_input_files.txt"

    with selected_input_path.open("w", encoding="utf-8") as handle:
        handle.write(f"data_dir={DATA_DIR}\n")
        handle.write("tissue_files=\n")
        for tissue_file in TISSUE_FILES:
            handle.write(f"  {tissue_file}\n")
        handle.write(f"labels_path={LABELS_PATH}\n")
        handle.write(f"output_dir={OUT_DIR}\n")
        handle.write(f"fdr_threshold={FDR_THRESHOLD}\n")
        handle.write(f"top_n={TOP_N}\n")

    print_header("COMPLETE")

    print("Primary files for pathway-module integration:")
    print(f"  {OUT_DIR / 'all_reactome_pathways_cluster_summary.csv'}")
    print(f"  {OUT_DIR / 'all_reactome_pathway_activity_matrix.csv'}")
    print(f"  {OUT_DIR / 'all_reactome_pathway_specificity.csv'}")
    print(f"  {OUT_DIR / 'all_clusters_all_pathway_stats.csv'}")
    print(f"  {selected_input_path}")


if __name__ == "__main__":
    main()
