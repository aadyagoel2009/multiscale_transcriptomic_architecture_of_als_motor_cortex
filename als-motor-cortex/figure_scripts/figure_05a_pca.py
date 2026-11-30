#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

# Allows plotting on a remote/HPC system without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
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

OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "pca_cluster_plots"


# FIGURE FORMATTING
# Change these values to adjust all figure text in one place.

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 8

TITLE_FONT_SIZE = 17
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 12
LEGEND_FONT_SIZE = 11
REGION_LEGEND_FONT_SIZE = 9

FONT_WEIGHT = "bold"

POINT_SIZE = 50
POINT_ALPHA = 0.82
OUTPUT_DPI = 300


# DATA HELPERS


def load_labels(labels_path: Path) -> pd.Series:
    """
    Load labels_k7.csv and return:

        index  = sample_id
        values = cluster integer
    """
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


def infer_region_label(tissue: object) -> str:
    tissue_text = str(tissue).lower()

    if "ba4" in tissue_text:
        return "ba4"

    if "lateral" in tissue_text:
        return "lateral"

    if "medial" in tissue_text:
        return "medial"

    if "primary" in tissue_text:
        return "primary"

    return "motor_unspecified"


def build_sample_region_map(long_df: pd.DataFrame) -> pd.Series:
    df = long_df.copy()

    if "sample_id" not in df.columns:
        df["sample_id"] = (
            df["patient_id"].astype(str) + "|" + df["data_file_id"].astype(str)
        )

    meta = df[["sample_id", "tissue"]].drop_duplicates().copy()

    meta["region_label"] = meta["tissue"].map(infer_region_label)

    return pd.Series(
        meta["region_label"].values,
        index=meta["sample_id"].astype(str),
        name="region_label",
    )


# FIGURE HELPERS


def make_tick_labels_bold(ax: plt.Axes) -> None:
    """
    Apply bold formatting to all x- and y-axis tick labels.
    """
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)


def format_pca_axis(
    ax: plt.Axes,
    title: str,
) -> None:
    """
    Apply consistent formatting to a PCA axis.
    """
    ax.set_xlabel(
        "PC1",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=10,
    )

    ax.set_ylabel(
        "PC2",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=10,
    )

    ax.set_title(
        title,
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=15,
    )

    ax.tick_params(
        axis="both",
        labelsize=TICK_LABEL_FONT_SIZE,
        width=1.2,
        length=4,
    )

    make_tick_labels_bold(ax)


def format_legend(
    legend,
    font_size: int,
) -> None:
    """
    Apply larger, bold text to a Matplotlib legend.
    """
    if legend is None:
        return

    for legend_text in legend.get_texts():
        legend_text.set_fontsize(font_size)
        legend_text.set_fontweight(FONT_WEIGHT)

    legend.get_frame().set_linewidth(1.0)


# PCA FIGURES


def make_pca_plot(
    plot_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    clusters = sorted(plot_df["cluster"].unique())

    for cluster_id in clusters:
        subset = plot_df.loc[plot_df["cluster"] == cluster_id]

        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=POINT_SIZE,
            alpha=POINT_ALPHA,
            label=f"Cluster {cluster_id}",
        )

    format_pca_axis(
        ax,
        "PCA of ALS Motor Cortex Samples Colored by Cluster",
    )

    legend = ax.legend(
        frameon=True,
        fontsize=LEGEND_FONT_SIZE,
        title="Clusters",
        title_fontsize=LEGEND_FONT_SIZE,
    )

    format_legend(
        legend,
        LEGEND_FONT_SIZE,
    )

    if legend is not None and legend.get_title() is not None:
        legend.get_title().set_fontweight(FONT_WEIGHT)

    fig.tight_layout()

    fig.savefig(
        out_path,
        dpi=OUTPUT_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def make_pca_plot_by_region(
    plot_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    markers = {
        "ba4": "o",
        "lateral": "s",
        "medial": "^",
        "primary": "D",
        "motor_unspecified": "X",
    }

    clusters = sorted(plot_df["cluster"].unique())

    for cluster_id in clusters:
        cluster_subset = plot_df.loc[plot_df["cluster"] == cluster_id]

        for region, marker in markers.items():
            subset = cluster_subset.loc[cluster_subset["region_label"] == region]

            if subset.empty:
                continue

            ax.scatter(
                subset["PC1"],
                subset["PC2"],
                s=POINT_SIZE,
                alpha=POINT_ALPHA,
                marker=marker,
                label=f"C{cluster_id} – {region}",
            )

    format_pca_axis(
        ax,
        ("PCA of ALS Motor Cortex Samples Colored by Cluster\n" "and Shaped by Region"),
    )

    legend = ax.legend(
        frameon=True,
        fontsize=REGION_LEGEND_FONT_SIZE,
        ncol=2,
        title="Cluster – region",
        title_fontsize=REGION_LEGEND_FONT_SIZE,
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
    )

    format_legend(
        legend,
        REGION_LEGEND_FONT_SIZE,
    )

    if legend is not None and legend.get_title() is not None:
        legend.get_title().set_fontweight(FONT_WEIGHT)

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

    print("Loading data...")

    long_df, counts_matrix, _ = build_data_multiindex_matrix(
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

    print("Building region map...")

    region_map = build_sample_region_map(long_df)

    print("Aligning samples...")

    common_samples = [
        sample_id
        for sample_id in labels.index
        if (sample_id in pathway_activity.columns and sample_id in region_map.index)
    ]

    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples were found among labels, "
            "the pathway matrix, and the region map."
        )

    labels = labels.loc[common_samples]

    region_map = region_map.loc[common_samples]

    pathway_activity = pathway_activity.loc[
        :,
        common_samples,
    ]

    # Convert pathways × samples to samples × pathways.
    X = pathway_activity.T.copy()

    print("Running scaling + PCA...")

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

    plot_df = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "cluster": labels.loc[X.index].values,
            "region_label": region_map.loc[X.index].values,
        }
    )

    # -------------------------------------------------------------------------
    # Cluster-level PCA summary
    # -------------------------------------------------------------------------
    cluster_pc_summary = (
        plot_df.groupby("cluster")
        .agg(
            n_samples=("sample_id", "count"),
            mean_PC1=("PC1", "mean"),
            sd_PC1=("PC1", "std"),
            mean_PC2=("PC2", "mean"),
            sd_PC2=("PC2", "std"),
        )
        .reset_index()
        .sort_values("cluster")
    )

    cluster_pc_summary.to_csv(
        OUT_DIR / "cluster_pc_summary.csv",
        index=False,
    )

    print("\nCluster PCA summary:")
    print(cluster_pc_summary)

    plot_df.to_csv(
        OUT_DIR / "pca_coordinates.csv",
        index=False,
    )

    print("Explained variance:")
    print(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
    print(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")

    # -------------------------------------------------------------------------
    # Pathway loadings for PC1 and PC2
    # -------------------------------------------------------------------------
    loadings = pd.DataFrame(
        pca.components_.T,
        index=X.columns,
        columns=[
            "PC1_loading",
            "PC2_loading",
        ],
    )

    loadings["PC1_abs"] = loadings["PC1_loading"].abs()

    loadings["PC2_abs"] = loadings["PC2_loading"].abs()

    loadings.to_csv(OUT_DIR / "pca_pathway_loadings.csv")

    top_pc1_pos = loadings.sort_values(
        "PC1_loading",
        ascending=False,
    ).head(25)

    top_pc1_neg = loadings.sort_values(
        "PC1_loading",
        ascending=True,
    ).head(25)

    top_pc2_pos = loadings.sort_values(
        "PC2_loading",
        ascending=False,
    ).head(25)

    top_pc2_neg = loadings.sort_values(
        "PC2_loading",
        ascending=True,
    ).head(25)

    top_pc1_pos.to_csv(OUT_DIR / "top_PC1_positive_pathways.csv")

    top_pc1_neg.to_csv(OUT_DIR / "top_PC1_negative_pathways.csv")

    top_pc2_pos.to_csv(OUT_DIR / "top_PC2_positive_pathways.csv")

    top_pc2_neg.to_csv(OUT_DIR / "top_PC2_negative_pathways.csv")

    print("\nTop positive PC1 pathways:")
    print(top_pc1_pos[["PC1_loading", "PC2_loading"]].head(10))

    print("\nTop negative PC1 pathways:")
    print(top_pc1_neg[["PC1_loading", "PC2_loading"]].head(10))

    print("\nTop positive PC2 pathways:")
    print(top_pc2_pos[["PC1_loading", "PC2_loading"]].head(10))

    print("\nTop negative PC2 pathways:")
    print(top_pc2_neg[["PC1_loading", "PC2_loading"]].head(10))

    # -------------------------------------------------------------------------
    # Save PCA plots
    # -------------------------------------------------------------------------
    print("Saving plots...")

    make_pca_plot(
        plot_df,
        OUT_DIR / "pca_clusters.png",
    )

    make_pca_plot_by_region(
        plot_df,
        OUT_DIR / "pca_clusters_with_region.png",
    )

    print("Done.")
    print(f"Outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
