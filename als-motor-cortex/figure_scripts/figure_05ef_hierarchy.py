from __future__ import annotations

import os
from pathlib import Path

import matplotlib

# Allows plotting on a remote/HPC system without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from load_data import build_data_multiindex_matrix
from prepare_data import prepare_data_for_clustering


# INPUTS AND OUTPUTS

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

OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "cluster_hierarchy_analysis"


# FIGURE FORMATTING
# Change these values to adjust all dendrogram text in one place.

FIGURE_WIDTH = 9.5
FIGURE_HEIGHT = 7.0

TITLE_FONT_SIZE = 17
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 12
DENDROGRAM_LABEL_FONT_SIZE = 13

FONT_WEIGHT = "bold"
OUTPUT_DPI = 300

DENDROGRAM_LINE_WIDTH = 2.0


# DATA HELPERS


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

    possible_sample_cols = [
        column for column in df.columns if "sample" in str(column).lower()
    ]

    possible_cluster_cols = [
        column for column in df.columns if "cluster" in str(column).lower()
    ]

    if possible_sample_cols and possible_cluster_cols:
        return pd.Series(
            df[possible_cluster_cols[0]].astype(int).values,
            index=df[possible_sample_cols[0]].astype(str),
            name="cluster",
        )

    raise ValueError(f"Could not parse labels file columns: {list(df.columns)}")


# FIGURE HELPERS


def make_tick_labels_bold(ax: plt.Axes) -> None:
    """
    Apply bold formatting to all x- and y-axis tick labels.
    """
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)


def make_dendrogram(
    condensed_dist: np.ndarray,
    labels: list[str],
    out_path: Path,
    title: str,
    method: str = "average",
) -> None:
    """
    Create and save a cluster dendrogram with larger, bold text.
    """
    linkage_matrix = linkage(
        condensed_dist,
        method=method,
    )

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    dendrogram(
        linkage_matrix,
        labels=labels,
        ax=ax,
        leaf_font_size=DENDROGRAM_LABEL_FONT_SIZE,
    )

    ax.set_title(
        title,
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=15,
    )

    ax.set_xlabel(
        "Cluster",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=10,
    )

    ax.set_ylabel(
        "Distance",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=10,
    )

    ax.tick_params(
        axis="x",
        labelsize=DENDROGRAM_LABEL_FONT_SIZE,
        width=1.2,
        length=4,
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_LABEL_FONT_SIZE,
        width=1.2,
        length=4,
    )

    make_tick_labels_bold(ax)

    # Increase dendrogram branch thickness.
    for collection in ax.collections:
        try:
            collection.set_linewidth(DENDROGRAM_LINE_WIDTH)
        except Exception:
            pass

    fig.tight_layout()

    fig.savefig(
        out_path,
        dpi=OUTPUT_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


# MAIN ANALYSIS


def main() -> None:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Output folder: {OUT_DIR.resolve()}")

    print("Loading data...")

    _, counts_matrix, _ = build_data_multiindex_matrix(
        DATA_DIR,
        TISSUE_FILES,
    )

    print("Preparing GSVA matrix...")

    prepared = prepare_data_for_clustering(counts_matrix)

    pathway_activity = prepared.pathway_activity

    pathway_activity.index = pathway_activity.index.astype(str)
    pathway_activity.columns = pathway_activity.columns.astype(str)

    print("Loading labels...")

    labels = load_labels(LABELS_PATH)

    print("Aligning samples...")

    common_samples = [
        sample_id for sample_id in labels.index if sample_id in pathway_activity.columns
    ]

    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples found between labels and pathway_activity."
        )

    labels = labels.loc[common_samples]

    pathway_activity = pathway_activity.loc[
        :,
        common_samples,
    ]

    # Convert pathways × samples to samples × pathways.
    X = pathway_activity.T.copy()

    # -------------------------------------------------------------------------
    # PCA on samples
    # -------------------------------------------------------------------------
    print("Running PCA...")

    scaler = StandardScaler(
        with_mean=True,
        with_std=True,
    )

    X_scaled = scaler.fit_transform(X.values)

    pca = PCA(
        n_components=2,
        random_state=123,
    )

    X_pca = pca.fit_transform(X_scaled)

    sample_pca_df = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "cluster": labels.loc[X.index].astype(int).values,
        }
    )

    sample_pca_df.to_csv(
        OUT_DIR / "sample_pca_coordinates.csv",
        index=False,
    )

    print("Explained variance:")
    print(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
    print(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")

    # -------------------------------------------------------------------------
    # 1. Cluster centroids in PCA space
    # -------------------------------------------------------------------------
    cluster_centroids = (
        sample_pca_df.groupby("cluster")[["PC1", "PC2"]]
        .mean()
        .reset_index()
        .sort_values("cluster")
    )

    cluster_centroids["label"] = cluster_centroids["cluster"].apply(
        lambda cluster_id: f"C{cluster_id}"
    )

    cluster_centroids.to_csv(
        OUT_DIR / "cluster_pca_centroids.csv",
        index=False,
    )

    centroid_matrix = cluster_centroids[["PC1", "PC2"]].values

    centroid_labels = cluster_centroids["label"].tolist()

    centroid_condensed_dist = pdist(
        centroid_matrix,
        metric="euclidean",
    )

    centroid_square_dist = pd.DataFrame(
        squareform(centroid_condensed_dist),
        index=centroid_labels,
        columns=centroid_labels,
    )

    centroid_square_dist.to_csv(OUT_DIR / "cluster_centroid_distance_matrix.csv")

    make_dendrogram(
        condensed_dist=centroid_condensed_dist,
        labels=centroid_labels,
        out_path=OUT_DIR / "cluster_centroid_dendrogram.png",
        title="Hierarchical Clustering of Clusters by PCA Centroids",
        method="average",
    )

    # -------------------------------------------------------------------------
    # 2. Cluster mean pathway profiles
    # -------------------------------------------------------------------------
    cluster_ids = sorted(labels.unique())

    mean_profile_dict: dict[str, pd.Series] = {}

    for cluster_id in cluster_ids:
        cluster_samples = labels[labels == cluster_id].index.tolist()

        cluster_mean_profile = pathway_activity.loc[
            :,
            cluster_samples,
        ].mean(axis=1)

        mean_profile_dict[f"C{cluster_id}"] = cluster_mean_profile

    cluster_mean_profiles = pd.DataFrame(mean_profile_dict)

    cluster_mean_profiles.to_csv(OUT_DIR / "cluster_mean_pathway_profiles.csv")

    # Transpose so rows = clusters and columns = pathways.
    profile_matrix = cluster_mean_profiles.T.values

    profile_labels = cluster_mean_profiles.columns.tolist()

    profile_condensed_dist = pdist(
        profile_matrix,
        metric="euclidean",
    )

    profile_square_dist = pd.DataFrame(
        squareform(profile_condensed_dist),
        index=profile_labels,
        columns=profile_labels,
    )

    profile_square_dist.to_csv(OUT_DIR / "cluster_pathway_profile_distance_matrix.csv")

    make_dendrogram(
        condensed_dist=profile_condensed_dist,
        labels=profile_labels,
        out_path=OUT_DIR / "cluster_pathway_profile_dendrogram.png",
        title=("Hierarchical Clustering of Clusters " "by Mean Pathway Profiles"),
        method="average",
    )

    # -------------------------------------------------------------------------
    # 3. Nearest-neighbor summary in both spaces
    # -------------------------------------------------------------------------
    centroid_nn_rows: list[dict[str, object]] = []

    for label in centroid_labels:
        distances = centroid_square_dist.loc[label].drop(label).sort_values()

        centroid_nn_rows.append(
            {
                "cluster": label,
                "nearest_in_pca_space": distances.index[0],
                "nearest_pca_distance": float(distances.iloc[0]),
                "second_nearest_in_pca_space": distances.index[1],
                "second_nearest_pca_distance": float(distances.iloc[1]),
            }
        )

    profile_nn_rows: list[dict[str, object]] = []

    for label in profile_labels:
        distances = profile_square_dist.loc[label].drop(label).sort_values()

        profile_nn_rows.append(
            {
                "cluster": label,
                "nearest_in_pathway_space": distances.index[0],
                "nearest_pathway_distance": float(distances.iloc[0]),
                "second_nearest_in_pathway_space": distances.index[1],
                "second_nearest_pathway_distance": float(distances.iloc[1]),
            }
        )

    centroid_nn_df = pd.DataFrame(centroid_nn_rows)

    profile_nn_df = pd.DataFrame(profile_nn_rows)

    neighbor_summary = centroid_nn_df.merge(
        profile_nn_df,
        on="cluster",
        how="inner",
    )

    neighbor_summary.to_csv(
        OUT_DIR / "cluster_neighbor_summary.csv",
        index=False,
    )

    print("\nCluster PCA centroids:")
    print(cluster_centroids.round(4).to_string(index=False))

    print("\nNearest-neighbor summary:")
    print(neighbor_summary.round(4).to_string(index=False))

    print(f"\nSaved: " f"{(OUT_DIR / 'cluster_pca_centroids.csv').resolve()}")

    print(f"Saved: " f"{(OUT_DIR / 'cluster_centroid_distance_matrix.csv').resolve()}")

    print(f"Saved: " f"{(OUT_DIR / 'cluster_centroid_dendrogram.png').resolve()}")

    print(f"Saved: " f"{(OUT_DIR / 'cluster_mean_pathway_profiles.csv').resolve()}")

    print(
        f"Saved: "
        f"{(OUT_DIR / 'cluster_pathway_profile_distance_matrix.csv').resolve()}"
    )

    print(
        f"Saved: " f"{(OUT_DIR / 'cluster_pathway_profile_dendrogram.png').resolve()}"
    )

    print(f"Saved: " f"{(OUT_DIR / 'cluster_neighbor_summary.csv').resolve()}")


if __name__ == "__main__":
    main()
