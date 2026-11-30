from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import networkx as nx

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
PROJECT_DIR = Path.cwd()
LABELS_PATH = PROJECT_DIR / "results_motor_cortex" / "labels_k7.csv"
OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "cluster_neighborhood_mixing"

# number of neighbors for the mixing analysis
K_NEIGHBORS = 15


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


def plot_mixing_heatmap(mixing_matrix: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    im = plt.imshow(mixing_matrix.values, aspect="auto")
    plt.colorbar(im, label="Mean fraction of neighbors")
    plt.xticks(range(len(mixing_matrix.columns)), mixing_matrix.columns)
    plt.yticks(range(len(mixing_matrix.index)), mixing_matrix.index)

    for i in range(mixing_matrix.shape[0]):
        for j in range(mixing_matrix.shape[1]):
            plt.text(
                j,
                i,
                f"{mixing_matrix.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
            )

    plt.xlabel("Neighbor cluster")
    plt.ylabel("Source cluster")
    plt.title(f"Neighborhood mixing heatmap (k={K_NEIGHBORS})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_same_cluster_bar(summary_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.bar(summary_df["cluster"].astype(str), summary_df["mean_same_cluster_fraction"])
    plt.xlabel("Cluster")
    plt.ylabel("Mean same-cluster neighbor fraction")
    plt.title(f"Mean same-cluster neighbor fraction by cluster (k={K_NEIGHBORS})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_pca_mixing_score(pca_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(
        pca_df["PC1"],
        pca_df["PC2"],
        c=pca_df["cross_cluster_fraction"],
        s=30,
        alpha=0.85,
    )
    plt.colorbar(sc, label="Cross-cluster neighbor fraction")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"PCA colored by cross-cluster neighbor fraction (k={K_NEIGHBORS})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_cluster_network(pairwise_df: pd.DataFrame, out_path: Path) -> None:
    G = nx.Graph()

    clusters = sorted(
        set(pairwise_df["cluster_a"]).union(set(pairwise_df["cluster_b"]))
    )
    for c in clusters:
        G.add_node(f"C{c}")

    # add only edges with nontrivial mixing
    for _, row in pairwise_df.iterrows():
        a = f"C{int(row['cluster_a'])}"
        b = f"C{int(row['cluster_b'])}"
        w = row["mean_pairwise_mixing"]

        if w > 0:
            G.add_edge(a, b, weight=w)

    # use spring layout
    pos = nx.spring_layout(G, seed=123, weight="weight")

    plt.figure(figsize=(8, 6))

    edges = G.edges(data=True)
    widths = [8 * e[2]["weight"] for e in edges]

    nx.draw_networkx_nodes(G, pos, node_size=1800, alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=11)

    if len(widths) > 0:
        nx.draw_networkx_edges(G, pos, width=widths, alpha=0.7)

        edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in edges}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9)

    plt.title(f"Cluster neighborhood mixing network (k={K_NEIGHBORS})")
    plt.axis("off")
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

    # standardize GSVA pathway space for neighbor search
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X.values)

    cluster_labels = labels.loc[X.index].astype(int).values

    # PCA only for visualization
    pca = PCA(n_components=2, random_state=123)
    X_pca = pca.fit_transform(X_scaled)

    print("Computing nearest neighbors...")
    # +1 because the closest neighbor is the sample itself
    nbrs = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1, metric="euclidean")
    nbrs.fit(X_scaled)
    distances, indices = nbrs.kneighbors(X_scaled)

    # remove self-neighbor
    neighbor_indices = indices[:, 1:]

    # per-sample neighbor composition
    sample_rows = []

    unique_clusters = sorted(np.unique(cluster_labels))

    for i, sample_id in enumerate(X.index):
        source_cluster = cluster_labels[i]
        neigh_clusters = cluster_labels[neighbor_indices[i]]

        counts = {c: int(np.sum(neigh_clusters == c)) for c in unique_clusters}
        fracs = {c: counts[c] / K_NEIGHBORS for c in unique_clusters}

        same_frac = fracs[source_cluster]
        cross_frac = 1.0 - same_frac

        row = {
            "sample_id": sample_id,
            "cluster": source_cluster,
            "same_cluster_fraction": same_frac,
            "cross_cluster_fraction": cross_frac,
        }
        for c in unique_clusters:
            row[f"neighbor_frac_cluster_{c}"] = fracs[c]
        sample_rows.append(row)

    sample_mixing_df = pd.DataFrame(sample_rows)

    # cluster-to-cluster mean mixing matrix
    mixing_matrix = []
    for source_cluster in unique_clusters:
        sub = sample_mixing_df[sample_mixing_df["cluster"] == source_cluster]
        row = []
        for neighbor_cluster in unique_clusters:
            row.append(sub[f"neighbor_frac_cluster_{neighbor_cluster}"].mean())
        mixing_matrix.append(row)

    mixing_matrix_df = pd.DataFrame(
        mixing_matrix,
        index=[f"C{c}" for c in unique_clusters],
        columns=[f"C{c}" for c in unique_clusters],
    )

    # cluster-level summary
    cluster_summary = (
        sample_mixing_df.groupby("cluster")
        .agg(
            n=("sample_id", "count"),
            mean_same_cluster_fraction=("same_cluster_fraction", "mean"),
            median_same_cluster_fraction=("same_cluster_fraction", "median"),
            mean_cross_cluster_fraction=("cross_cluster_fraction", "mean"),
            median_cross_cluster_fraction=("cross_cluster_fraction", "median"),
        )
        .reset_index()
        .sort_values("cluster")
    )

    # most common external neighbor cluster
    external_neighbor_rows = []
    for c in unique_clusters:
        sub = sample_mixing_df[sample_mixing_df["cluster"] == c]
        external_means = {
            other: sub[f"neighbor_frac_cluster_{other}"].mean()
            for other in unique_clusters
            if other != c
        }
        best_other = max(external_means, key=external_means.get)
        external_neighbor_rows.append(
            {
                "cluster": c,
                "most_common_external_neighbor_cluster": best_other,
                "mean_fraction_to_that_cluster": external_means[best_other],
            }
        )
    external_neighbor_df = pd.DataFrame(external_neighbor_rows).sort_values("cluster")

    # pairwise symmetric mixing for network diagram
    pairwise_rows = []
    for i, a in enumerate(unique_clusters):
        for b in unique_clusters[i + 1 :]:
            a_to_b = mixing_matrix_df.loc[f"C{a}", f"C{b}"]
            b_to_a = mixing_matrix_df.loc[f"C{b}", f"C{a}"]
            mean_pairwise = 0.5 * (a_to_b + b_to_a)
            pairwise_rows.append(
                {
                    "cluster_a": a,
                    "cluster_b": b,
                    "a_to_b": a_to_b,
                    "b_to_a": b_to_a,
                    "mean_pairwise_mixing": mean_pairwise,
                }
            )
    pairwise_df = pd.DataFrame(pairwise_rows).sort_values(
        "mean_pairwise_mixing", ascending=False
    )

    # PCA dataframe for plotting figure C
    pca_df = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "cluster": cluster_labels,
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
        }
    ).merge(
        sample_mixing_df[["sample_id", "cross_cluster_fraction"]],
        on="sample_id",
        how="left",
    )

    # save CSVs
    sample_mixing_df.to_csv(OUT_DIR / "sample_neighbor_mixing.csv", index=False)
    mixing_matrix_df.to_csv(OUT_DIR / "cluster_neighbor_mixing_matrix.csv")
    cluster_summary.to_csv(OUT_DIR / "cluster_neighbor_mixing_summary.csv", index=False)
    external_neighbor_df.to_csv(
        OUT_DIR / "cluster_external_neighbor_summary.csv", index=False
    )
    pairwise_df.to_csv(OUT_DIR / "cluster_pairwise_neighbor_mixing.csv", index=False)
    pca_df.to_csv(OUT_DIR / "pca_mixing_scores.csv", index=False)

    # figures
    plot_mixing_heatmap(
        mixing_matrix_df, OUT_DIR / "figure_A_neighbor_mixing_heatmap.png"
    )

    plot_same_cluster_bar(
        cluster_summary, OUT_DIR / "figure_B_same_cluster_fraction_bar.png"
    )

    plot_pca_mixing_score(pca_df, OUT_DIR / "figure_C_pca_cross_cluster_mixing.png")

    plot_cluster_network(pairwise_df, OUT_DIR / "figure_D_cluster_mixing_network.png")

    print("\nCluster-to-cluster mixing matrix:")
    print(mixing_matrix_df.round(3).to_string())

    print("\nCluster neighbor summary:")
    print(cluster_summary.round(3).to_string(index=False))

    print("\nMost common external neighbor by cluster:")
    print(external_neighbor_df.round(3).to_string(index=False))

    print("\nTop pairwise mixing relationships:")
    print(pairwise_df.round(3).head(10).to_string(index=False))

    print("\nSaved files:")
    print((OUT_DIR / "sample_neighbor_mixing.csv").resolve())
    print((OUT_DIR / "cluster_neighbor_mixing_matrix.csv").resolve())
    print((OUT_DIR / "cluster_neighbor_mixing_summary.csv").resolve())
    print((OUT_DIR / "cluster_external_neighbor_summary.csv").resolve())
    print((OUT_DIR / "cluster_pairwise_neighbor_mixing.csv").resolve())
    print((OUT_DIR / "pca_mixing_scores.csv").resolve())
    print((OUT_DIR / "figure_A_neighbor_mixing_heatmap.png").resolve())
    print((OUT_DIR / "figure_B_same_cluster_fraction_bar.png").resolve())
    print((OUT_DIR / "figure_C_pca_cross_cluster_mixing.png").resolve())
    print((OUT_DIR / "figure_D_cluster_mixing_network.png").resolve())


if __name__ == "__main__":
    main()
