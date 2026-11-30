from __future__ import annotations

from pathlib import Path
import argparse
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.gridspec import GridSpec
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, leaves_list


# Purpose
# This script remakes the k=7 consensus clustering heatmap in a more
# interpretable format.
#
# Put this file here:
#   als_subtypes/figure_scripts/figure_02b_consensus.py
#
# It expects these files to already exist:
#   als_subtypes/results_motor_cortex/consensus_k7.csv
#   als_subtypes/results_motor_cortex/labels_k7.csv
#
# It creates:
#   1. Ordered sample-level consensus heatmap
#   2. Cluster color bars
#   3. Cluster boundary lines
#   4. 7 x 7 cluster-level mean consensus heatmap
#   5. Combined Figure 2-style panel
#
# Main output folder:
#   als_subtypes/results_motor_cortex/consensus_heatmap_interpretable_k7/


CLUSTER_COLORS = {
    1: "#D95F02",  # orange
    2: "#7570B3",  # purple
    3: "#E7298A",  # magenta
    4: "#66A61E",  # green
    5: "#1B9E77",  # teal
    6: "#E6AB02",  # gold
    7: "#1F78B4",  # blue
}


# Figure text formatting
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 13
TICK_LABEL_FONT_SIZE = 11
LEGEND_FONT_SIZE = 11
COLORBAR_LABEL_FONT_SIZE = 12
COLORBAR_TICK_FONT_SIZE = 10
HEATMAP_VALUE_FONT_SIZE = 10
NOTE_FONT_SIZE = 10

FONT_WEIGHT = "bold"


def load_labels(labels_path: Path) -> pd.Series:
    """
    Load labels_k7.csv.

    Expected formats:
      sample_id,cluster
    or:
      unnamed_index_col,cluster
    """
    df = pd.read_csv(labels_path)

    if df.empty:
        raise ValueError(f"Labels file is empty: {labels_path}")

    possible_sample_cols = [c for c in df.columns if "sample" in str(c).lower()]

    possible_cluster_cols = [c for c in df.columns if "cluster" in str(c).lower()]

    if possible_sample_cols and possible_cluster_cols:
        sample_col = possible_sample_cols[0]
        cluster_col = possible_cluster_cols[0]
    elif df.shape[1] >= 2:
        sample_col = df.columns[0]
        cluster_col = df.columns[1]
    else:
        raise ValueError(
            f"Could not parse labels file: {labels_path}. "
            f"Columns found: {list(df.columns)}"
        )

    labels = pd.Series(
        df[cluster_col].astype(int).values,
        index=df[sample_col].astype(str).values,
        name="cluster",
    )

    return labels


def load_consensus(consensus_path: Path) -> pd.DataFrame:
    """
    Load consensus_k7.csv as a sample x sample DataFrame.
    """
    C = pd.read_csv(consensus_path, index_col=0)

    C.index = C.index.astype(str)
    C.columns = C.columns.astype(str)

    C = C.apply(pd.to_numeric, errors="coerce")
    C = C.fillna(0.0)

    # Ensure symmetry and diagonal = 1.
    C = (C + C.T) / 2.0
    np.fill_diagonal(C.values, 1.0)

    return C


def order_samples_within_cluster(
    consensus_df: pd.DataFrame,
    sample_ids: list[str],
) -> list[str]:
    """
    Reorder samples within one cluster using hierarchical clustering
    on consensus distance = 1 - consensus.
    """
    if len(sample_ids) <= 2:
        return sample_ids

    sub = consensus_df.loc[sample_ids, sample_ids].copy()

    D = 1.0 - sub.values
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)

    D[D < 0] = 0.0

    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method="average")
    ordered_idx = leaves_list(Z)

    ordered_samples = [sample_ids[i] for i in ordered_idx]
    return ordered_samples


def make_ordered_samples(
    consensus_df: pd.DataFrame,
    labels: pd.Series,
    cluster_order: Iterable[int],
) -> tuple[list[str], dict[int, tuple[int, int]]]:
    """
    Sort samples by cluster, then reorder within each cluster using
    consensus distance.
    """
    ordered_samples: list[str] = []
    cluster_ranges: dict[int, tuple[int, int]] = {}

    for c in cluster_order:
        samples_c = labels[labels == c].index.astype(str).tolist()
        samples_c = [s for s in samples_c if s in consensus_df.index]

        if len(samples_c) == 0:
            continue

        ordered_c = order_samples_within_cluster(
            consensus_df=consensus_df,
            sample_ids=samples_c,
        )

        start = len(ordered_samples)
        ordered_samples.extend(ordered_c)
        end = len(ordered_samples)

        cluster_ranges[c] = (start, end)

    return ordered_samples, cluster_ranges


def compute_cluster_mean_consensus(
    consensus_df: pd.DataFrame,
    labels: pd.Series,
    cluster_order: Iterable[int],
    exclude_diagonal_for_within: bool = True,
) -> pd.DataFrame:
    """
    Compute a k x k cluster-level consensus matrix.

    Entry i,j = mean consensus between samples in cluster i and samples
    in cluster j.
    """
    clusters = list(cluster_order)

    cluster_mean = pd.DataFrame(
        index=[f"C{c}" for c in clusters],
        columns=[f"C{c}" for c in clusters],
        dtype=float,
    )

    for c1 in clusters:
        s1 = labels[labels == c1].index.astype(str).tolist()
        s1 = [s for s in s1 if s in consensus_df.index]

        for c2 in clusters:
            s2 = labels[labels == c2].index.astype(str).tolist()
            s2 = [s for s in s2 if s in consensus_df.index]

            if len(s1) == 0 or len(s2) == 0:
                cluster_mean.loc[f"C{c1}", f"C{c2}"] = np.nan
                continue

            block = consensus_df.loc[s1, s2].values.astype(float)

            if c1 == c2 and exclude_diagonal_for_within:
                if block.shape[0] <= 1:
                    val = np.nan
                else:
                    mask = ~np.eye(block.shape[0], dtype=bool)
                    val = float(np.mean(block[mask]))
            else:
                val = float(np.mean(block))

            cluster_mean.loc[f"C{c1}", f"C{c2}"] = val

    return cluster_mean


def cluster_color_array(
    labels_ordered: pd.Series,
    cluster_order: list[int],
) -> np.ndarray:
    """
    Convert cluster labels into integer color indices.
    """
    cluster_to_idx = {c: i for i, c in enumerate(cluster_order)}
    return labels_ordered.map(cluster_to_idx).to_numpy(dtype=int)


def draw_boundaries(
    ax: plt.Axes,
    cluster_ranges: dict[int, tuple[int, int]],
    color: str = "white",
    linewidth: float = 1.3,
) -> None:
    """
    Draw cluster boundary lines on a sample-level heatmap.
    """
    for _, (_, end) in cluster_ranges.items():
        ax.axhline(end - 0.5, color=color, linewidth=linewidth)
        ax.axvline(end - 0.5, color=color, linewidth=linewidth)


def add_cluster_labels_to_heatmap(
    ax: plt.Axes,
    cluster_ranges: dict[int, tuple[int, int]],
    fontsize: int = TICK_LABEL_FONT_SIZE,
) -> None:
    """
    Add cluster labels centered on the x and y axes.
    """
    centers = []
    tick_labels = []

    for c, (start, end) in cluster_ranges.items():
        centers.append((start + end - 1) / 2)
        tick_labels.append(f"C{c}")

    ax.set_xticks(centers)
    ax.set_xticklabels(
        tick_labels,
        rotation=0,
        fontsize=fontsize,
        fontweight=FONT_WEIGHT,
    )

    ax.set_yticks(centers)
    ax.set_yticklabels(
        tick_labels,
        fontsize=fontsize,
        fontweight=FONT_WEIGHT,
    )


def plot_sorted_consensus_heatmap(
    consensus_ordered: pd.DataFrame,
    labels_ordered: pd.Series,
    cluster_ranges: dict[int, tuple[int, int]],
    cluster_order: list[int],
    out_path: Path,
    title: str,
) -> None:
    """
    Plot ordered sample-level consensus heatmap with:
      - cluster sorting
      - within-cluster ordering
      - top and side cluster color bars
      - boundary lines
      - bottom legend placed below the x-axis label

    Important fix:
      The main y-axis label is removed so it does not overlap with the
      left cluster color bar.
    """
    colors = [CLUSTER_COLORS[c] for c in cluster_order]
    cmap_clusters = ListedColormap(colors)
    norm_clusters = BoundaryNorm(
        np.arange(len(cluster_order) + 1) - 0.5,
        len(cluster_order),
    )

    label_indices = cluster_color_array(labels_ordered, cluster_order)

    fig = plt.figure(figsize=(10.8, 10.7))

    # Four columns:
    #   1. left cluster bar
    #   2. small spacer
    #   3. main heatmap
    #   4. colorbar
    #
    # This prevents the y-axis tick labels and left cluster bar from crowding.
    gs = GridSpec(
        3,
        4,
        figure=fig,
        width_ratios=[0.22, 0.10, 8.0, 0.35],
        height_ratios=[0.28, 8.0, 1.25],
        wspace=0.05,
        hspace=0.22,
    )

    ax_top = fig.add_subplot(gs[0, 2])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_main = fig.add_subplot(gs[1, 2])
    ax_cbar = fig.add_subplot(gs[1, 3])
    ax_legend = fig.add_subplot(gs[2, 2])

    # Top cluster color bar.
    ax_top.imshow(
        label_indices[np.newaxis, :],
        aspect="auto",
        cmap=cmap_clusters,
        norm=norm_clusters,
    )
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    ax_top.set_title(
        title,
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=10,
    )

    # Left cluster color bar.
    ax_left.imshow(
        label_indices[:, np.newaxis],
        aspect="auto",
        cmap=cmap_clusters,
        norm=norm_clusters,
    )
    ax_left.set_xticks([])
    ax_left.set_yticks([])

    # Main heatmap.
    im = ax_main.imshow(
        consensus_ordered.values,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1,
        cmap="viridis",
    )

    draw_boundaries(ax_main, cluster_ranges)
    add_cluster_labels_to_heatmap(ax_main, cluster_ranges)

    ax_main.set_xlabel(
        "Samples ordered within clusters by consensus distance",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=14,
    )

    # FIX: Do not use long y-axis label here because it overlaps with left bar.
    ax_main.set_ylabel("")

    cb = fig.colorbar(im, cax=ax_cbar)
    cb.set_label(
        "Consensus",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    cb.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
    for tick_label in cb.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    # Bottom legend.
    ax_legend.axis("off")

    x0 = 0.02
    dx = 0.13
    y_box = 0.12
    y_text = 0.25

    for i, c in enumerate(cluster_order):
        ax_legend.add_patch(
            plt.Rectangle(
                (x0 + i * dx, y_box),
                0.035,
                0.22,
                color=CLUSTER_COLORS[c],
                transform=ax_legend.transAxes,
            )
        )
        ax_legend.text(
            x0 + i * dx + 0.045,
            y_text,
            f"C{c}",
            va="center",
            fontsize=LEGEND_FONT_SIZE,
            fontweight=FONT_WEIGHT,
            transform=ax_legend.transAxes,
        )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_mean_heatmap(
    cluster_mean: pd.DataFrame,
    out_path: Path,
    title: str,
) -> None:
    """
    Plot the 7 x 7 cluster-level mean consensus heatmap with values.
    """
    fig, ax = plt.subplots(figsize=(6.8, 5.8))

    im = ax.imshow(
        cluster_mean.values,
        vmin=0,
        vmax=1,
        cmap="viridis",
    )

    ax.set_xticks(np.arange(cluster_mean.shape[1]))
    ax.set_yticks(np.arange(cluster_mean.shape[0]))
    ax.set_xticklabels(
        cluster_mean.columns,
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_yticklabels(
        cluster_mean.index,
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_title(
        title,
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    for i in range(cluster_mean.shape[0]):
        for j in range(cluster_mean.shape[1]):
            val = cluster_mean.iloc[i, j]

            if pd.isna(val):
                text = "NA"
                color = "white"
            else:
                text = f"{val:.2f}"
                color = "white" if val < 0.55 else "black"

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color=color,
                fontsize=HEATMAP_VALUE_FONT_SIZE,
                fontweight=FONT_WEIGHT,
            )

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(
        "Mean consensus",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    cb.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
    for tick_label in cb.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_combined_figure(
    consensus_ordered: pd.DataFrame,
    labels_ordered: pd.Series,
    cluster_ranges: dict[int, tuple[int, int]],
    cluster_order: list[int],
    cluster_mean: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Create a two-panel Figure 2-style output:
      A. Ordered sample-level consensus heatmap
      B. 7 x 7 cluster-level mean consensus heatmap
    """
    colors = [CLUSTER_COLORS[c] for c in cluster_order]
    cmap_clusters = ListedColormap(colors)
    norm_clusters = BoundaryNorm(
        np.arange(len(cluster_order) + 1) - 0.5,
        len(cluster_order),
    )

    label_indices = cluster_color_array(labels_ordered, cluster_order)

    fig = plt.figure(figsize=(15.8, 9.2))

    # Six columns:
    #   left color bar, spacer, main heatmap, main colorbar, spacer, cluster summary
    gs = GridSpec(
        3,
        6,
        figure=fig,
        width_ratios=[0.22, 0.10, 6.7, 0.28, 0.45, 4.2],
        height_ratios=[0.28, 7.0, 1.05],
        wspace=0.18,
        hspace=0.18,
    )

    ax_top = fig.add_subplot(gs[0, 2])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_main = fig.add_subplot(gs[1, 2])
    ax_cbar_main = fig.add_subplot(gs[1, 3])
    ax_cluster = fig.add_subplot(gs[1, 5])
    ax_legend = fig.add_subplot(gs[2, 2:6])

    # Top cluster color bar.
    ax_top.imshow(
        label_indices[np.newaxis, :],
        aspect="auto",
        cmap=cmap_clusters,
        norm=norm_clusters,
    )
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    ax_top.set_title(
        "A. Ordered sample-level consensus heatmap",
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=10,
    )

    # Side cluster color bar.
    ax_left.imshow(
        label_indices[:, np.newaxis],
        aspect="auto",
        cmap=cmap_clusters,
        norm=norm_clusters,
    )
    ax_left.set_xticks([])
    ax_left.set_yticks([])

    # Main ordered consensus heatmap.
    im_main = ax_main.imshow(
        consensus_ordered.values,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1,
        cmap="viridis",
    )

    draw_boundaries(ax_main, cluster_ranges)
    add_cluster_labels_to_heatmap(
        ax_main,
        cluster_ranges,
        fontsize=TICK_LABEL_FONT_SIZE,
    )

    ax_main.set_xlabel(
        "Samples",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=12,
    )

    # FIX: No long y-axis label, so it does not overlap with left cluster bar.
    ax_main.set_ylabel("")

    cb_main = fig.colorbar(im_main, cax=ax_cbar_main)
    cb_main.set_label(
        "Consensus",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    cb_main.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
    for tick_label in cb_main.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    # Cluster-level mean consensus heatmap.
    im_cluster = ax_cluster.imshow(
        cluster_mean.values,
        vmin=0,
        vmax=1,
        cmap="viridis",
    )

    ax_cluster.set_title(
        "B. Cluster-level\nmean consensus",
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax_cluster.set_xticks(np.arange(cluster_mean.shape[1]))
    ax_cluster.set_yticks(np.arange(cluster_mean.shape[0]))
    ax_cluster.set_xticklabels(
        cluster_mean.columns,
        rotation=45,
        ha="right",
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax_cluster.set_yticklabels(
        cluster_mean.index,
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    for i in range(cluster_mean.shape[0]):
        for j in range(cluster_mean.shape[1]):
            val = cluster_mean.iloc[i, j]

            if pd.isna(val):
                text = "NA"
                color = "white"
            else:
                text = f"{val:.2f}"
                color = "white" if val < 0.55 else "black"

            ax_cluster.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color=color,
                fontsize=HEATMAP_VALUE_FONT_SIZE,
                fontweight=FONT_WEIGHT,
            )

    cbar_cluster = fig.colorbar(
        im_cluster,
        ax=ax_cluster,
        fraction=0.046,
        pad=0.04,
    )
    cbar_cluster.set_label(
        "Mean consensus",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    cbar_cluster.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
    for tick_label in cbar_cluster.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    # Legend and note.
    ax_legend.axis("off")

    ax_legend.text(
        0.0,
        0.82,
        "Cluster color bar:",
        fontsize=LEGEND_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        transform=ax_legend.transAxes,
    )

    x0 = 0.14
    dx = 0.09

    for i, c in enumerate(cluster_order):
        ax_legend.add_patch(
            plt.Rectangle(
                (x0 + i * dx, 0.62),
                0.025,
                0.20,
                color=CLUSTER_COLORS[c],
                transform=ax_legend.transAxes,
            )
        )
        ax_legend.text(
            x0 + i * dx + 0.032,
            0.72,
            f"C{c}",
            va="center",
            fontsize=LEGEND_FONT_SIZE,
            fontweight=FONT_WEIGHT,
            transform=ax_legend.transAxes,
        )

    ax_legend.text(
        0.0,
        0.20,
        (
            "Samples are grouped by final k=7 cluster labels and "
            "hierarchically reordered within each cluster using "
            "consensus distance = 1 - consensus."
        ),
        fontsize=NOTE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        transform=ax_legend.transAxes,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent

    default_results_dir = project_dir / "results_motor_cortex"

    parser = argparse.ArgumentParser(
        description=(
            "Create an interpretable ordered k=7 consensus heatmap and "
            "7 x 7 cluster-level mean consensus summary."
        )
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results_dir,
        help=(
            "Directory containing consensus_k7.csv and labels_k7.csv. "
            "Default assumes this script is inside als_subtypes/figure_scripts "
            "and results are in als_subtypes/results_motor_cortex."
        ),
    )

    parser.add_argument(
        "--k",
        type=int,
        default=7,
        help="Consensus solution k to plot. Default: 7.",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Default: "
            "<results-dir>/consensus_heatmap_interpretable_k7."
        ),
    )

    args = parser.parse_args()

    results_dir = args.results_dir
    k = args.k

    out_dir = args.out_dir or (results_dir / f"consensus_heatmap_interpretable_k{k}")
    out_dir.mkdir(parents=True, exist_ok=True)

    consensus_path = results_dir / f"consensus_k{k}.csv"
    labels_path = results_dir / f"labels_k{k}.csv"

    if not consensus_path.exists():
        raise FileNotFoundError(
            f"Could not find consensus file:\n{consensus_path}\n\n"
            "Check that your original clustering script already produced this file."
        )

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Could not find labels file:\n{labels_path}\n\n"
            "Check that your original clustering script already produced this file."
        )

    print(f"Loading consensus matrix:\n{consensus_path}")
    consensus_df = load_consensus(consensus_path)

    print(f"Loading labels:\n{labels_path}")
    labels = load_labels(labels_path)

    # Align labels and consensus matrix.
    labels.index = labels.index.astype(str)

    common_samples = [s for s in consensus_df.index.astype(str) if s in labels.index]

    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping sample IDs found between consensus matrix and labels file."
        )

    consensus_df = consensus_df.loc[common_samples, common_samples]
    labels = labels.loc[common_samples]

    cluster_order = sorted(labels.unique().astype(int).tolist())

    print("\nCluster counts:")
    print(labels.value_counts().sort_index().to_string())

    print("\nOrdering samples by cluster and within-cluster consensus distance...")
    ordered_samples, cluster_ranges = make_ordered_samples(
        consensus_df=consensus_df,
        labels=labels,
        cluster_order=cluster_order,
    )

    consensus_ordered = consensus_df.loc[ordered_samples, ordered_samples]
    labels_ordered = labels.loc[ordered_samples]

    print("\nComputing cluster-level mean consensus matrix...")
    cluster_mean = compute_cluster_mean_consensus(
        consensus_df=consensus_df,
        labels=labels,
        cluster_order=cluster_order,
        exclude_diagonal_for_within=True,
    )

    print("\nCluster-level mean consensus:")
    print(cluster_mean.round(3).to_string())

    # Save reordered data.
    pd.Series(
        ordered_samples,
        name="sample_id",
    ).to_csv(
        out_dir / f"ordered_samples_k{k}.csv",
        index=False,
    )

    labels_ordered.rename("cluster").to_csv(
        out_dir / f"ordered_labels_k{k}.csv",
        header=True,
    )

    consensus_ordered.to_csv(
        out_dir / f"consensus_k{k}_ordered.csv",
    )

    cluster_mean.to_csv(
        out_dir / f"cluster_mean_consensus_k{k}.csv",
    )

    cluster_range_df = pd.DataFrame(
        [
            {
                "cluster": c,
                "start_index_0based": start,
                "end_index_exclusive": end,
                "n_samples": end - start,
            }
            for c, (start, end) in cluster_ranges.items()
        ]
    )

    cluster_range_df.to_csv(
        out_dir / f"cluster_boundaries_k{k}.csv",
        index=False,
    )

    print("\nPlotting ordered sample-level consensus heatmap...")
    plot_sorted_consensus_heatmap(
        consensus_ordered=consensus_ordered,
        labels_ordered=labels_ordered,
        cluster_ranges=cluster_ranges,
        cluster_order=cluster_order,
        out_path=out_dir / f"consensus_heatmap_k{k}_ordered_with_cluster_bars.png",
        title=f"Consensus heatmap (k={k}), ordered by cluster",
    )

    print("Plotting cluster-level mean consensus heatmap...")
    plot_cluster_mean_heatmap(
        cluster_mean=cluster_mean,
        out_path=out_dir / f"cluster_mean_consensus_heatmap_k{k}.png",
        title=f"Cluster-level mean consensus (k={k})",
    )

    print("Plotting combined Figure 2-style panel...")
    plot_combined_figure(
        consensus_ordered=consensus_ordered,
        labels_ordered=labels_ordered,
        cluster_ranges=cluster_ranges,
        cluster_order=cluster_order,
        cluster_mean=cluster_mean,
        out_path=out_dir
        / f"figure2_consensus_heatmap_ordered_plus_cluster_summary_k{k}.png",
    )

    print("\nDone. Saved outputs to:")
    print(out_dir.resolve())

    print("\nMain figure:")
    print(
        (
            out_dir / f"figure2_consensus_heatmap_ordered_plus_cluster_summary_k{k}.png"
        ).resolve()
    )

    print("\nOther useful outputs:")
    print((out_dir / f"consensus_heatmap_k{k}_ordered_with_cluster_bars.png").resolve())
    print((out_dir / f"cluster_mean_consensus_heatmap_k{k}.png").resolve())
    print((out_dir / f"cluster_mean_consensus_k{k}.csv").resolve())


if __name__ == "__main__":
    main()
