from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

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
PROJECT_DIR = Path.cwd()
LABELS_PATH = PROJECT_DIR / "results_motor_cortex" / "labels_k7.csv"
OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "gmm_soft_clustering_check"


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


def make_cluster_scatter(
    df: pd.DataFrame,
    color_col: str,
    title: str,
    out_path: Path,
    categorical: bool = True,
) -> None:
    plt.figure(figsize=(8, 6))

    if categorical:
        unique_vals = sorted(df[color_col].unique())
        for val in unique_vals:
            sub = df[df[color_col] == val]
            plt.scatter(
                sub["PC1"],
                sub["PC2"],
                s=30,
                alpha=0.8,
                label=str(val),
            )
        plt.legend(
            title=color_col, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True
        )
    else:
        sc = plt.scatter(
            df["PC1"],
            df["PC2"],
            c=df[color_col],
            s=30,
            alpha=0.85,
        )
        plt.colorbar(sc, label=color_col)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {OUT_DIR.resolve()}")

    print("Loading data...")
    long_df, counts_matrix, _ = build_data_multiindex_matrix(DATA_DIR, TISSUE_FILES)

    print("Preparing GSVA matrix...")
    prepared = prepare_data_for_clustering(counts_matrix)
    pathway_activity = prepared.pathway_activity  # pathways x samples

    print("Loading labels...")
    labels = load_labels(LABELS_PATH)

    print("Aligning samples...")
    common_samples = [s for s in labels.index if s in pathway_activity.columns]
    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples found between labels and pathway_activity."
        )

    labels = labels.loc[common_samples]
    pathway_activity = pathway_activity.loc[:, common_samples]

    # rows = samples, cols = pathways
    X = pathway_activity.T.copy()

    print("Standardizing and running PCA...")
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X.values)

    pca = PCA(n_components=2, random_state=123)
    X_pca = pca.fit_transform(X_scaled)

    print(
        f"Explained variance: "
        f"PC1={pca.explained_variance_ratio_[0]:.4f}, "
        f"PC2={pca.explained_variance_ratio_[1]:.4f}"
    )

    print("Fitting GMM...")
    gmm = GaussianMixture(
        n_components=7,
        covariance_type="full",
        random_state=123,
        n_init=20,
    )
    gmm.fit(X_pca)

    probs = gmm.predict_proba(X_pca)
    gmm_component = gmm.predict(X_pca)

    results_df = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "original_cluster": labels.loc[X.index].astype(int).values,
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "gmm_component": gmm_component,
        }
    )

    # add component probabilities
    for j in range(probs.shape[1]):
        results_df[f"prob_component_{j}"] = probs[:, j]

    # top / second-best membership
    order = np.argsort(probs, axis=1)
    top_component = order[:, -1]
    second_component = order[:, -2]
    top_prob = probs[np.arange(len(probs)), top_component]
    second_prob = probs[np.arange(len(probs)), second_component]
    gap = top_prob - second_prob

    results_df["top_component"] = top_component
    results_df["second_component"] = second_component
    results_df["top_prob"] = top_prob
    results_df["second_prob"] = second_prob
    results_df["top_minus_second"] = gap

    # contingency table
    contingency = pd.crosstab(
        results_df["original_cluster"], results_df["gmm_component"], margins=True
    )

    # per-cluster purity summary
    purity_summary = (
        results_df.groupby("original_cluster")
        .agg(
            n=("sample_id", "count"),
            mean_top_prob=("top_prob", "mean"),
            median_top_prob=("top_prob", "median"),
            mean_gap=("top_minus_second", "mean"),
            frac_top_prob_below_0_70=("top_prob", lambda x: np.mean(x < 0.70)),
            frac_top_prob_below_0_60=("top_prob", lambda x: np.mean(x < 0.60)),
        )
        .reset_index()
        .sort_values("original_cluster")
    )

    # most common second-best component by original cluster
    second_choice_summary = (
        results_df.groupby("original_cluster")["second_component"]
        .agg(lambda x: x.value_counts().idxmax())
        .reset_index()
        .rename(columns={"second_component": "most_common_second_component"})
        .sort_values("original_cluster")
    )

    # average probability assigned to each GMM component within each original cluster
    cluster_component_means = (
        results_df.groupby("original_cluster")[
            [f"prob_component_{j}" for j in range(probs.shape[1])]
        ]
        .mean()
        .reset_index()
        .sort_values("original_cluster")
    )

    ambiguous_samples = results_df.sort_values(
        ["top_prob", "top_minus_second"], ascending=[True, True]
    ).reset_index(drop=True)

    # save tables
    results_df.to_csv(OUT_DIR / "gmm_sample_memberships.csv", index=False)
    contingency.to_csv(OUT_DIR / "gmm_vs_original_cluster_contingency.csv")
    purity_summary.to_csv(OUT_DIR / "gmm_cluster_purity_summary.csv", index=False)
    second_choice_summary.to_csv(OUT_DIR / "gmm_second_choice_summary.csv", index=False)
    cluster_component_means.to_csv(
        OUT_DIR / "gmm_cluster_component_mean_probs.csv", index=False
    )
    ambiguous_samples.to_csv(OUT_DIR / "gmm_ambiguous_samples_sorted.csv", index=False)

    # make figures
    make_cluster_scatter(
        results_df,
        color_col="original_cluster",
        title="PCA colored by original cluster",
        out_path=OUT_DIR / "pca_original_clusters.png",
        categorical=True,
    )

    make_cluster_scatter(
        results_df,
        color_col="gmm_component",
        title="PCA colored by GMM component",
        out_path=OUT_DIR / "pca_gmm_components.png",
        categorical=True,
    )

    make_cluster_scatter(
        results_df,
        color_col="top_prob",
        title="PCA colored by top GMM membership probability",
        out_path=OUT_DIR / "pca_top_membership_probability.png",
        categorical=False,
    )

    make_cluster_scatter(
        results_df,
        color_col="top_minus_second",
        title="PCA colored by ambiguity gap (top prob - second prob)",
        out_path=OUT_DIR / "pca_membership_ambiguity_gap.png",
        categorical=False,
    )

    print("\nContingency table: original cluster vs GMM component")
    print(contingency.to_string())

    print("\nPer-cluster purity summary")
    print(purity_summary.round(4).to_string(index=False))

    print("\nMost common second-best component by original cluster")
    print(second_choice_summary.to_string(index=False))

    print("\nSaved files:")
    print((OUT_DIR / "gmm_sample_memberships.csv").resolve())
    print((OUT_DIR / "gmm_vs_original_cluster_contingency.csv").resolve())
    print((OUT_DIR / "gmm_cluster_purity_summary.csv").resolve())
    print((OUT_DIR / "gmm_second_choice_summary.csv").resolve())
    print((OUT_DIR / "gmm_cluster_component_mean_probs.csv").resolve())
    print((OUT_DIR / "gmm_ambiguous_samples_sorted.csv").resolve())
    print((OUT_DIR / "pca_original_clusters.png").resolve())
    print((OUT_DIR / "pca_gmm_components.png").resolve())
    print((OUT_DIR / "pca_top_membership_probability.png").resolve())
    print((OUT_DIR / "pca_membership_ambiguity_gap.png").resolve())


if __name__ == "__main__":
    main()
