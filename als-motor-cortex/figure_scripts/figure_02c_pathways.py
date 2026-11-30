from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
            Path(__file__).resolve().parents[1] / "data" / "Postmortem_Tissue_Core",
        )
    )
    .expanduser()
    .resolve()
)
PROJECT_DIR = Path(__file__).resolve().parents[1]
LABELS_PATH = PROJECT_DIR / "results_motor_cortex" / "labels_k7.csv"
OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "pathway_heatmap_by_cluster"

TOP_N_PATHWAYS = 75

USE_MANUAL_PATHWAYS = False
MANUAL_PATHWAYS = [
    "Biosynthesis of DPAn-6 SPMs",
    "Activation, translocation and oligomerization of BAX",
    "Activation of AMPA receptors",
    "Diseases of mitochondrial beta oxidation",
    "Organic anion transport by SLC22 transporters",
]

FIG_W = 18
FIG_H = 10


def load_labels(labels_path: Path) -> pd.Series:
    df = pd.read_csv(labels_path)

    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        sample_col = df.columns[0]
        cluster_col = df.columns[1]
        return pd.Series(
            df[cluster_col].astype(int).values,
            index=df[sample_col].astype(str),
            name="cluster",
        )

    possible_sample_cols = [c for c in df.columns if "sample" in str(c).lower()]
    possible_cluster_cols = [c for c in df.columns if "cluster" in str(c).lower()]

    if possible_sample_cols and possible_cluster_cols:
        return pd.Series(
            df[possible_cluster_cols[0]].astype(int).values,
            index=df[possible_sample_cols[0]].astype(str),
            name="cluster",
        )

    raise ValueError(f"Could not parse labels file columns: {list(df.columns)}")


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    arr = df.values.astype(float)
    row_means = arr.mean(axis=1, keepdims=True)
    row_stds = arr.std(axis=1, keepdims=True)
    row_stds[row_stds == 0] = 1.0
    z = (arr - row_means) / row_stds
    return pd.DataFrame(z, index=df.index, columns=df.columns)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading counts data...")
    long_df, counts_matrix, _ = build_data_multiindex_matrix(DATA_DIR, TISSUE_FILES)

    print("Preparing GSVA pathway matrix...")
    prepared = prepare_data_for_clustering(counts_matrix)
    pathway_activity = prepared.pathway_activity  # rows = pathways, cols = samples

    print("Loading cluster labels...")
    labels = load_labels(LABELS_PATH)

    print("Aligning samples...")
    common_samples = [s for s in labels.index if s in pathway_activity.columns]
    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples found between labels and pathway matrix."
        )

    labels = labels.loc[common_samples]
    pathway_activity = pathway_activity.loc[:, common_samples]

    print(f"Number of overlapping samples: {len(common_samples)}")
    print(f"Number of pathways before filtering: {pathway_activity.shape[0]}")

    if USE_MANUAL_PATHWAYS:
        keep = [p for p in MANUAL_PATHWAYS if p in pathway_activity.index]
        if len(keep) == 0:
            raise ValueError(
                "None of the manual pathways were found in the pathway matrix."
            )
        heatmap_df = pathway_activity.loc[keep].copy()
    else:
        pathway_var = pathway_activity.var(axis=1).sort_values(ascending=False)
        keep = pathway_var.head(TOP_N_PATHWAYS).index.tolist()
        heatmap_df = pathway_activity.loc[keep].copy()

    print(f"Number of pathways in heatmap: {heatmap_df.shape[0]}")

    # row-scale for visualization
    heatmap_df = zscore_rows(heatmap_df)

    # order samples by cluster
    ordered_samples = labels.sort_values(kind="stable").index.tolist()
    ordered_clusters = labels.loc[ordered_samples]
    heatmap_df = heatmap_df.loc[:, ordered_samples]

    # compute cluster boundaries and centers
    cluster_counts = ordered_clusters.value_counts().sort_index()
    cluster_order = sorted(cluster_counts.index.tolist())

    boundaries = []
    centers = []
    start = 0
    for c in cluster_order:
        n = cluster_counts.loc[c]
        end = start + n
        boundaries.append(end)
        centers.append(start + (n / 2.0) - 0.5)
        start = end

    # plot heatmap
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = ax.imshow(
        heatmap_df.values,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_yticks(np.arange(heatmap_df.shape[0]))
    ax.set_yticklabels(heatmap_df.index, fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel("Samples grouped by cluster", fontsize=12)
    ax.set_ylabel("Pathways", fontsize=12)
    ax.set_title("GSVA pathway activity heatmap grouped by cluster", fontsize=14)

    # draw white separator lines between clusters
    for b in boundaries[:-1]:
        ax.axvline(b - 0.5, color="white", linewidth=2)

    # top axis cluster labels
    top_ax = ax.secondary_xaxis("top")
    top_ax.set_xticks(centers)
    top_ax.set_xticklabels([f"C{c}" for c in cluster_order], fontsize=11)
    top_ax.tick_params(length=0)

    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Row-scaled GSVA score", fontsize=11)

    plt.tight_layout()
    out_path = OUT_DIR / "pathway_heatmap_grouped_by_cluster.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    heatmap_df.to_csv(OUT_DIR / "pathway_heatmap_grouped_by_cluster_matrix.csv")

    print(f"Saved heatmap to: {out_path.resolve()}")
    print(
        f"Saved ordered matrix to: {(OUT_DIR / 'pathway_heatmap_grouped_by_cluster_matrix.csv').resolve()}"
    )


if __name__ == "__main__":
    main()
