from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

from scipy.stats import ranksums

from load_data import build_data_multiindex_matrix
from prepare_data import prepare_data_for_clustering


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
            Path(__file__).resolve().parent / "data" / "Postmortem_Tissue_Core",
        )
    )
    .expanduser()
    .resolve()
)
PROJECT_DIR = Path(__file__).resolve().parent
LABELS_PATH = PROJECT_DIR / "results_motor_cortex" / "labels_k7.csv"

REGIONS_TO_KEEP = ["medial"]

OUT_DIR = (
    PROJECT_DIR
    / "results_motor_cortex"
    / f"subtype_pathways_k7_{'_'.join(REGIONS_TO_KEEP)}_only"
)

FDR_THRESHOLD = 0.05
TOP_N = 20


def bh_fdr(pvals):
    """
    Benjamini-Hochberg FDR correction.
    Returns adjusted p-values in original order.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)

    order = np.argsort(pvals)
    ranked = pvals[order]

    adj = np.empty(n, dtype=float)
    prev = 1.0

    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        adj[i] = min(prev, 1.0)

    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def load_labels(labels_path):
    """
    Loads labels_k7.csv and returns:
      index = sample_id
      values = cluster integer
    """
    df = pd.read_csv(labels_path)

    # common case: first column is unnamed index written by pandas
    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        sample_col = df.columns[0]
        cluster_col = df.columns[1]
        labels = pd.Series(
            df[cluster_col].values, index=df[sample_col].astype(str), name="cluster"
        )
        return labels

    # fallback if columns already named cleanly
    possible_sample_cols = [c for c in df.columns if "sample" in str(c).lower()]
    possible_cluster_cols = [c for c in df.columns if "cluster" in str(c).lower()]

    if len(possible_sample_cols) >= 1 and len(possible_cluster_cols) >= 1:
        labels = pd.Series(
            df[possible_cluster_cols[0]].values,
            index=df[possible_sample_cols[0]].astype(str),
            name="cluster",
        )
        return labels

    raise ValueError(f"Could not parse labels file columns: {list(df.columns)}")


def infer_region_label(tissue):
    t = str(tissue).lower()
    if "ba4" in t:
        return "ba4"
    if "lateral" in t:
        return "lateral"
    if "medial" in t:
        return "medial"
    if "primary" in t:
        return "primary"
    return "motor_unspecified"


def build_sample_region_map(long_df):
    """
    Returns:
      index = sample_id
      value = region_label
    """
    df = long_df.copy()

    if "sample_id" not in df.columns:
        df["sample_id"] = (
            df["patient_id"].astype(str) + "|" + df["data_file_id"].astype(str)
        )

    meta = df[["sample_id", "tissue"]].drop_duplicates().copy()
    meta["region_label"] = meta["tissue"].map(infer_region_label)

    region_map = pd.Series(
        meta["region_label"].values,
        index=meta["sample_id"].astype(str),
        name="region_label",
    )
    return region_map


def pathway_stats_one_vs_rest(pathway_activity, labels, cluster_id):
    """
    pathway_activity:
      rows = pathways
      cols = sample_id

    labels:
      index = sample_id
      values = cluster label

    returns one row per pathway with:
      mean_in_cluster, mean_out_cluster, difference, p_value, fdr
    """
    common_samples = [s for s in labels.index if s in pathway_activity.columns]
    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping sample IDs between labels and pathway_activity."
        )

    labels_use = labels.loc[common_samples]
    path_use = pathway_activity.loc[:, common_samples]

    in_mask = labels_use == cluster_id
    out_mask = labels_use != cluster_id

    in_samples = labels_use.index[in_mask]
    out_samples = labels_use.index[out_mask]

    if len(in_samples) == 0 or len(out_samples) == 0:
        raise ValueError(
            f"Cluster {cluster_id} does not have enough in/out samples after region filtering. "
            f"n_in={len(in_samples)}, n_out={len(out_samples)}"
        )

    rows = []
    pvals = []

    for pathway in path_use.index:
        in_vals = path_use.loc[pathway, in_samples].astype(float).values
        out_vals = path_use.loc[pathway, out_samples].astype(float).values

        mean_in = float(np.mean(in_vals))
        mean_out = float(np.mean(out_vals))
        diff = mean_in - mean_out

        try:
            stat, p = ranksums(in_vals, out_vals)
        except Exception:
            stat, p = np.nan, 1.0

        rows.append(
            {
                "cluster": cluster_id,
                "pathway": pathway,
                "n_in_cluster": len(in_vals),
                "n_out_cluster": len(out_vals),
                "mean_in_cluster": mean_in,
                "mean_out_cluster": mean_out,
                "difference": diff,
                "wilcoxon_stat": stat,
                "p_value": p,
            }
        )
        pvals.append(p)

    stats_df = pd.DataFrame(rows)
    stats_df["fdr"] = bh_fdr(np.array(pvals, dtype=float))
    stats_df["abs_difference"] = stats_df["difference"].abs()
    stats_df = stats_df.sort_values(
        ["fdr", "abs_difference"], ascending=[True, False]
    ).reset_index(drop=True)

    return stats_df


def save_cluster_outputs(stats_df, out_dir, cluster_id, fdr_threshold, top_n):
    cluster_dir = out_dir / f"cluster_{cluster_id}"
    cluster_dir.mkdir(parents=True, exist_ok=True)

    stats_df.to_csv(
        cluster_dir / f"cluster_{cluster_id}_all_pathway_stats.csv", index=False
    )

    sig_df = stats_df.loc[stats_df["fdr"] <= fdr_threshold].copy()
    sig_df.to_csv(
        cluster_dir / f"cluster_{cluster_id}_significant_pathways.csv", index=False
    )

    top_pos = (
        sig_df.loc[sig_df["difference"] > 0]
        .sort_values(["difference", "fdr"], ascending=[False, True])
        .head(top_n)
        .copy()
    )
    top_pos.to_csv(
        cluster_dir / f"cluster_{cluster_id}_top_positive_{top_n}.csv", index=False
    )

    top_neg = (
        sig_df.loc[sig_df["difference"] < 0]
        .sort_values(["difference", "fdr"], ascending=[True, True])
        .head(top_n)
        .copy()
    )
    top_neg.to_csv(
        cluster_dir / f"cluster_{cluster_id}_top_negative_{top_n}.csv", index=False
    )


def main():
    print(
        f"Starting region-aware subtype pathway analysis for regions: {REGIONS_TO_KEEP}"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    long_df, counts_matrix, _ = build_data_multiindex_matrix(DATA_DIR, TISSUE_FILES)
    print("Data loaded")

    region_map = build_sample_region_map(long_df)
    print("Region labels built")

    prepared = prepare_data_for_clustering(counts_matrix)
    pathway_activity = prepared.pathway_activity
    print("GSVA pathway activity ready")

    labels = load_labels(LABELS_PATH).astype(int)
    print("Labels loaded")

    common_samples = [
        s
        for s in labels.index
        if s in pathway_activity.columns and s in region_map.index
    ]
    print(f"Overlapping samples before region filter: {len(common_samples)}")

    labels = labels.loc[common_samples]
    pathway_activity = pathway_activity.loc[:, common_samples]
    region_map = region_map.loc[common_samples]

    keep_mask = region_map.isin(REGIONS_TO_KEEP)

    labels = labels.loc[keep_mask]
    pathway_activity = pathway_activity.loc[:, keep_mask]
    region_map = region_map.loc[keep_mask]

    print(f"Samples kept after region filter {REGIONS_TO_KEEP}: {len(labels)}")
    print("Region counts after filtering:")
    print(region_map.value_counts())
    print("Cluster counts after filtering:")
    print(labels.value_counts().sort_index())

    pd.Series(labels.index, name="sample_id").to_csv(
        OUT_DIR / "aligned_samples.csv", index=False
    )
    region_map.rename("region_label").to_csv(
        OUT_DIR / "aligned_sample_regions.csv", header=True
    )
    labels.rename("cluster").to_csv(
        OUT_DIR / "aligned_sample_clusters.csv", header=True
    )

    all_clusters = sorted(labels.unique().tolist())
    combined_rows = []

    for cluster_id in all_clusters:
        print(f"Analyzing cluster {cluster_id}")

        # skip clusters with too few samples in this region subset
        n_in = int((labels == cluster_id).sum())
        n_out = int((labels != cluster_id).sum())

        if n_in < 3 or n_out < 3:
            print(
                f"Skipping cluster {cluster_id}: too few samples after filtering (n_in={n_in}, n_out={n_out})"
            )
            continue

        stats_df = pathway_stats_one_vs_rest(pathway_activity, labels, cluster_id)

        save_cluster_outputs(
            stats_df=stats_df,
            out_dir=OUT_DIR,
            cluster_id=cluster_id,
            fdr_threshold=FDR_THRESHOLD,
            top_n=TOP_N,
        )

        combined_rows.append(stats_df)

    if len(combined_rows) == 0:
        print("No clusters had enough samples after region filtering.")
        return

    combined_df = pd.concat(combined_rows, ignore_index=True)
    combined_df.to_csv(OUT_DIR / "all_clusters_all_pathway_stats.csv", index=False)

    top_pos_all = (
        combined_df.loc[
            (combined_df["fdr"] <= FDR_THRESHOLD) & (combined_df["difference"] > 0)
        ]
        .sort_values(["cluster", "difference", "fdr"], ascending=[True, False, True])
        .groupby("cluster", group_keys=False)
        .head(TOP_N)
    )
    top_pos_all.to_csv(OUT_DIR / f"all_clusters_top_positive_{TOP_N}.csv", index=False)

    top_neg_all = (
        combined_df.loc[
            (combined_df["fdr"] <= FDR_THRESHOLD) & (combined_df["difference"] < 0)
        ]
        .sort_values(["cluster", "difference", "fdr"], ascending=[True, True, True])
        .groupby("cluster", group_keys=False)
        .head(TOP_N)
    )
    top_neg_all.to_csv(OUT_DIR / f"all_clusters_top_negative_{TOP_N}.csv", index=False)

    print("Done")
    print(f"Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
