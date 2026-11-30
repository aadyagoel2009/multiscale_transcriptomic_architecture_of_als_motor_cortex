from __future__ import annotations

import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "representative_pathway_cluster_plots"

REPRESENTATIVE_PATHWAYS = [
    "Biosynthesis of DPAn-6 SPMs",
    "Activation, translocation and oligomerization of BAX",
    "Activation of AMPA receptors",
    "Diseases of mitochondrial beta oxidation",
    "Organic anion transport by SLC22 transporters",
]


# FIGURE SETTINGS

FIG_W = 18
FIG_H = 10

POINT_ALPHA = 0.35
POINT_SIZE = 10
JITTER_WIDTH = 0.10

SUBPLOT_TITLE_FONT_SIZE = 13
SUPTITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 13
TICK_LABEL_FONT_SIZE = 11

FONT_WEIGHT = "bold"
TITLE_WRAP_WIDTH = 34
OUTPUT_DPI = 300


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


def build_long_df(
    pathway_activity: pd.DataFrame,
    labels: pd.Series,
    pathways: list[str],
) -> pd.DataFrame:
    common_samples = [
        sample_id for sample_id in labels.index if sample_id in pathway_activity.columns
    ]

    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples found between labels and pathway matrix."
        )

    labels = labels.loc[common_samples]
    pathway_activity = pathway_activity.loc[:, common_samples]

    missing = [pathway for pathway in pathways if pathway not in pathway_activity.index]

    if missing:
        raise ValueError(f"These pathways were not found in the GSVA matrix: {missing}")

    rows: list[dict[str, object]] = []

    for pathway in pathways:
        values = pathway_activity.loc[pathway, common_samples]

        for sample_id, score in values.items():
            rows.append(
                {
                    "sample_id": sample_id,
                    "cluster": int(labels.loc[sample_id]),
                    "pathway": pathway,
                    "gsva_score": float(score),
                }
            )

    return pd.DataFrame(rows)


def wrap_title(title: str) -> str:
    return textwrap.fill(
        title,
        width=TITLE_WRAP_WIDTH,
    )


def make_tick_labels_bold(ax: plt.Axes) -> None:
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)


def make_violin_boxplot_figure(
    long_df: pd.DataFrame,
    out_path: Path,
) -> None:
    cluster_order = sorted(long_df["cluster"].unique())
    pathway_order = list(long_df["pathway"].unique())

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(FIG_W, FIG_H),
    )
    axes = axes.flatten()

    rng = np.random.default_rng(123)

    for index, pathway in enumerate(pathway_order):
        ax = axes[index]
        subset = long_df[long_df["pathway"] == pathway].copy()

        data_by_cluster = [
            subset.loc[
                subset["cluster"] == cluster,
                "gsva_score",
            ].values
            for cluster in cluster_order
        ]

        positions = np.arange(
            1,
            len(cluster_order) + 1,
        )

        violin = ax.violinplot(
            data_by_cluster,
            positions=positions,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            widths=0.9,
        )

        for body in violin["bodies"]:
            body.set_alpha(0.5)

        ax.boxplot(
            data_by_cluster,
            positions=positions,
            widths=0.22,
            patch_artist=True,
            showfliers=False,
            medianprops={"linewidth": 1.5},
            boxprops={
                "facecolor": "white",
                "alpha": 0.85,
            },
            whiskerprops={"linewidth": 1.2},
            capprops={"linewidth": 1.2},
        )

        for position, cluster in enumerate(
            cluster_order,
            start=1,
        ):
            values = subset.loc[
                subset["cluster"] == cluster,
                "gsva_score",
            ].values

            x_values = position + rng.uniform(
                -JITTER_WIDTH,
                JITTER_WIDTH,
                size=len(values),
            )

            ax.scatter(
                x_values,
                values,
                s=POINT_SIZE,
                alpha=POINT_ALPHA,
            )

        ax.set_title(
            wrap_title(pathway),
            fontsize=SUBPLOT_TITLE_FONT_SIZE,
            fontweight=FONT_WEIGHT,
            pad=10,
        )

        ax.set_xticks(positions)
        ax.set_xticklabels(
            [f"C{cluster}" for cluster in cluster_order],
            fontsize=TICK_LABEL_FONT_SIZE,
            fontweight=FONT_WEIGHT,
        )

        ax.set_xlabel(
            "Cluster",
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight=FONT_WEIGHT,
            labelpad=8,
        )

        ax.set_ylabel(
            "GSVA score",
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight=FONT_WEIGHT,
            labelpad=8,
        )

        ax.tick_params(
            axis="both",
            labelsize=TICK_LABEL_FONT_SIZE,
            width=1.2,
            length=4,
        )

        make_tick_labels_bold(ax)

    axes[-1].axis("off")

    fig.suptitle(
        "Representative Pathway Activity Across Motor Cortex Clusters",
        fontsize=SUPTITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        y=0.985,
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95],
        h_pad=2.5,
        w_pad=2.0,
    )

    plt.savefig(
        out_path,
        dpi=OUTPUT_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def make_summary_table(
    long_df: pd.DataFrame,
    out_path: Path,
) -> None:
    summary = (
        long_df.groupby(["pathway", "cluster"])["gsva_score"]
        .agg(
            n="count",
            mean="mean",
            median="median",
            std="std",
            min="min",
            max="max",
        )
        .reset_index()
        .sort_values(["pathway", "cluster"])
    )

    summary.to_csv(
        out_path,
        index=False,
    )


def main() -> None:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading counts data...")
    _, counts_matrix, _ = build_data_multiindex_matrix(
        DATA_DIR,
        TISSUE_FILES,
    )

    print("Preparing GSVA pathway matrix...")
    prepared = prepare_data_for_clustering(counts_matrix)
    pathway_activity = prepared.pathway_activity

    pathway_activity.index = pathway_activity.index.astype(str)
    pathway_activity.columns = pathway_activity.columns.astype(str)

    print("Loading cluster labels...")
    labels = load_labels(LABELS_PATH)

    print("Building long dataframe...")
    long_df = build_long_df(
        pathway_activity=pathway_activity,
        labels=labels,
        pathways=REPRESENTATIVE_PATHWAYS,
    )

    print("Making violin/boxplot figure...")
    figure_path = OUT_DIR / "representative_pathways_violin_boxplots_by_cluster.png"
    make_violin_boxplot_figure(
        long_df,
        figure_path,
    )

    print("Saving summary table...")
    summary_path = OUT_DIR / "representative_pathways_cluster_summary.csv"
    make_summary_table(
        long_df,
        summary_path,
    )

    print(f"Saved figure to: {figure_path.resolve()}")
    print(f"Saved summary table to: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
