from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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
OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "pca_pathway_overlay_figures"

REPRESENTATIVE_PATHWAYS = [
    "Biosynthesis of DPAn-6 SPMs",
    "Activation, translocation and oligomerization of BAX",
    "Activation of AMPA receptors",
    "Diseases of mitochondrial beta oxidation",
    "Organic anion transport by SLC22 transporters",
]

POINT_SIZE = 20
ALPHA = 0.9

# Figure text formatting
SUBPLOT_TITLE_FONT_SIZE = 12
SUPTITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 12
TICK_LABEL_FONT_SIZE = 11
COLORBAR_LABEL_FONT_SIZE = 11
COLORBAR_TICK_FONT_SIZE = 10
VECTOR_LABEL_FONT_SIZE = 10
FONT_WEIGHT = "bold"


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


def compute_pca(pathway_activity: pd.DataFrame) -> tuple[pd.DataFrame, PCA]:
    X = pathway_activity.T.copy()

    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X.values)

    pca = PCA(n_components=2, random_state=123)
    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
        }
    )
    return pca_df, pca


def make_overlay_panel_figure(
    pca_df: pd.DataFrame,
    pathway_activity: pd.DataFrame,
    pathway_names: list[str],
    out_path: Path,
) -> None:
    """
    One PNG with 5 separate panels:
    top row = 3 plots
    bottom row = 2 centered plots
    """
    fig = plt.figure(figsize=(16, 9))

    outer = GridSpec(2, 1, figure=fig, height_ratios=[1, 1], hspace=0.28)

    top_gs = outer[0].subgridspec(1, 3, wspace=0.28)
    bottom_gs = outer[1].subgridspec(1, 2, wspace=0.28)

    axes = [
        fig.add_subplot(top_gs[0, 0]),
        fig.add_subplot(top_gs[0, 1]),
        fig.add_subplot(top_gs[0, 2]),
        fig.add_subplot(bottom_gs[0, 0]),
        fig.add_subplot(bottom_gs[0, 1]),
    ]

    for ax, pathway in zip(axes, pathway_names):
        if pathway not in pathway_activity.index:
            ax.set_title(
                f"{pathway}\nNOT FOUND",
                fontsize=SUBPLOT_TITLE_FONT_SIZE,
                fontweight=FONT_WEIGHT,
            )
            ax.axis("off")
            continue

        vals = pathway_activity.loc[pathway, pca_df["sample_id"]].values

        sc = ax.scatter(
            pca_df["PC1"],
            pca_df["PC2"],
            c=vals,
            s=POINT_SIZE,
            alpha=ALPHA,
        )
        ax.set_title(
            pathway,
            fontsize=SUBPLOT_TITLE_FONT_SIZE,
            fontweight=FONT_WEIGHT,
            pad=10,
        )
        ax.set_xlabel(
            "PC1",
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight=FONT_WEIGHT,
        )
        ax.set_ylabel(
            "PC2",
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight=FONT_WEIGHT,
        )
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
            tick_label.set_fontweight(FONT_WEIGHT)

        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(
            "GSVA score",
            fontsize=COLORBAR_LABEL_FONT_SIZE,
            fontweight=FONT_WEIGHT,
        )
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
        for tick_label in cbar.ax.get_yticklabels():
            tick_label.set_fontweight(FONT_WEIGHT)

    fig.suptitle(
        "Representative pathway activity across PCA space",
        fontsize=SUPTITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _repel_label_positions(label_positions, min_dx=7.0, min_dy=2.6, n_iter=200):
    """
    Simple greedy repel in data coordinates.
    label_positions: list of dicts with keys x, y
    """
    pos = [dict(p) for p in label_positions]

    for _ in range(n_iter):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                dx = pos[j]["x"] - pos[i]["x"]
                dy = pos[j]["y"] - pos[i]["y"]

                if abs(dx) < min_dx and abs(dy) < min_dy:
                    shift_y = 0.35 * np.sign(dy) if dy != 0 else 0.35
                    shift_x = 0.45 * np.sign(dx) if dx != 0 else 0.45

                    pos[i]["y"] -= shift_y
                    pos[j]["y"] += shift_y
                    pos[i]["x"] -= shift_x
                    pos[j]["x"] += shift_x
                    moved = True
        if not moved:
            break
    return pos


def make_vector_figure(
    pca_df: pd.DataFrame,
    pathway_activity: pd.DataFrame,
    pathway_names: list[str],
    out_path: Path,
) -> pd.DataFrame:
    """
    PCA scatter + arrows showing direction of strongest increase
    for each representative pathway.
    """
    fig, ax = plt.subplots(figsize=(11, 8.5))

    ax.scatter(
        pca_df["PC1"],
        pca_df["PC2"],
        s=POINT_SIZE,
        alpha=0.35,
    )

    center_x = pca_df["PC1"].mean()
    center_y = pca_df["PC2"].mean()

    pc1_std = pca_df["PC1"].std()
    pc2_std = pca_df["PC2"].std()

    vector_rows = []
    raw_label_positions = []

    for pathway in pathway_names:
        if pathway not in pathway_activity.index:
            continue

        vals = pathway_activity.loc[pathway, pca_df["sample_id"]].values

        r_pc1 = np.corrcoef(vals, pca_df["PC1"].values)[0, 1]
        r_pc2 = np.corrcoef(vals, pca_df["PC2"].values)[0, 1]

        if np.isnan(r_pc1):
            r_pc1 = 0.0
        if np.isnan(r_pc2):
            r_pc2 = 0.0

        # slightly shorter arrows than before
        dx = r_pc1 * pc1_std * 1.55
        dy = r_pc2 * pc2_std * 1.55

        ax.arrow(
            center_x,
            center_y,
            dx,
            dy,
            head_width=1.0,
            head_length=1.5,
            length_includes_head=True,
            linewidth=2,
            alpha=0.9,
        )

        # place initial label farther out from arrow tip
        label_x = center_x + dx * 1.18
        label_y = center_y + dy * 1.18

        # directional nudges
        if dy > 0:
            label_y += 1.0
        elif dy < 0:
            label_y -= 1.0

        if dx > 0:
            label_x += 1.0
        elif dx < 0:
            label_x -= 1.0

        raw_label_positions.append(
            {
                "pathway": pathway,
                "x": label_x,
                "y": label_y,
                "ha": "center",
                "va": "center",
            }
        )

        vector_rows.append(
            {
                "pathway": pathway,
                "corr_with_PC1": r_pc1,
                "corr_with_PC2": r_pc2,
                "arrow_dx": dx,
                "arrow_dy": dy,
            }
        )

    # repel overlapping labels
    final_label_positions = _repel_label_positions(raw_label_positions)

    for item in final_label_positions:
        ax.text(
            item["x"],
            item["y"],
            item["pathway"],
            fontsize=VECTOR_LABEL_FONT_SIZE,
            fontweight=FONT_WEIGHT,
            ha=item["ha"],
            va=item["va"],
            bbox=dict(boxstyle="round,pad=0.2", alpha=0.18),
        )

    ax.set_xlabel(
        "PC1",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_ylabel(
        "PC2",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_title(
        "Representative pathway directions in PCA space",
        fontsize=SUPTITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )
    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    return pd.DataFrame(vector_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading counts data...")
    _, counts_matrix, _ = build_data_multiindex_matrix(DATA_DIR, TISSUE_FILES)

    print("Preparing GSVA pathway matrix...")
    prepared = prepare_data_for_clustering(counts_matrix)
    pathway_activity = prepared.pathway_activity

    print("Loading labels...")
    labels = load_labels(LABELS_PATH)

    print("Aligning samples...")
    common_samples = [s for s in labels.index if s in pathway_activity.columns]
    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples found between labels and pathway matrix."
        )

    pathway_activity = pathway_activity.loc[:, common_samples]

    print("Running PCA...")
    pca_df, pca = compute_pca(pathway_activity)

    print(
        f"Explained variance: "
        f"PC1={pca.explained_variance_ratio_[0]:.4f}, "
        f"PC2={pca.explained_variance_ratio_[1]:.4f}"
    )

    print("Making multi-panel overlay figure...")
    overlay_out = OUT_DIR / "representative_pathway_overlays_3top_2bottom.png"
    make_overlay_panel_figure(
        pca_df=pca_df,
        pathway_activity=pathway_activity,
        pathway_names=REPRESENTATIVE_PATHWAYS,
        out_path=overlay_out,
    )

    print("Making pathway-direction vector figure...")
    vector_out = OUT_DIR / "representative_pathway_vectors_on_pca.png"
    vector_df = make_vector_figure(
        pca_df=pca_df,
        pathway_activity=pathway_activity,
        pathway_names=REPRESENTATIVE_PATHWAYS,
        out_path=vector_out,
    )

    vector_df.to_csv(OUT_DIR / "representative_pathway_vector_summary.csv", index=False)

    print(f"Saved overlay figure to: {overlay_out.resolve()}")
    print(f"Saved vector figure to: {vector_out.resolve()}")
    print(
        f"Saved vector summary to: {(OUT_DIR / 'representative_pathway_vector_summary.csv').resolve()}"
    )


if __name__ == "__main__":
    main()
