"""Discover ALS motor-cortex subtypes by pathway-based consensus clustering."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import chi2_contingency, fisher_exact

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


@dataclass
class KResult:
    k: int
    labels: pd.Series  # sample_id -> cluster (1..k)
    consensus: np.ndarray  # n x n
    pac: float
    cdf_auc: float
    silhouette: float
    min_cluster_size: int
    max_cluster_size: int
    mean_within_dist: float  # avg distance to centroid (in clustering space)


# algorithm validation metrics
def _upper_triangle_values(C, M):
    """Extract upper triangle consensus values where M>0."""
    n = C.shape[0]
    iu = np.triu_indices(n, k=1)
    mask = M[iu] > 0
    return C[iu][mask]


def pac_score(cons_vals, lower=0.1, upper=0.9):
    """Proportion of ambiguous co-clustering values in (lower, upper)."""
    if cons_vals.size == 0:
        return float("nan")
    return float(np.mean((cons_vals > lower) & (cons_vals < upper)))


def cdf_auc(cons_vals):
    """Area under empirical CDF of consensus values in [0,1]."""
    if cons_vals.size == 0:
        return float("nan")
    x = np.sort(cons_vals)
    y = np.arange(1, x.size + 1) / x.size
    return float(np.trapz(y, x))


def mean_within_cluster_distance(X, labels):
    """Weighted mean distance to cluster centroid across all clusters."""
    uniq = np.unique(labels)
    dists = []
    weights = []
    for c in uniq:
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            continue
        Xc = X[idx]
        centroid = Xc.mean(axis=0, keepdims=True)
        dc = np.linalg.norm(Xc - centroid, axis=1)
        dists.append(dc.mean())
        weights.append(idx.size)
    if not dists:
        return float("nan")
    return float(np.average(dists, weights=weights))


# Consensus clustering
def consensus_kmeans(X, sample_ids, k, reps, p_item, base_seed, n_init, max_iter):
    """
    Build consensus matrix via repeated subsampling + k-means, then derive final labels
    by hierarchical clustering on distance = 1 - consensus.
    """
    rng = np.random.default_rng(base_seed)
    n = X.shape[0]
    if n < k:
        raise ValueError(f"n_samples={n} < k={k}")

    A = np.zeros((n, n), dtype=np.uint16)  # same-cluster counts
    M = np.zeros((n, n), dtype=np.uint16)  # co-sampled counts

    subsample_size = int(np.ceil(p_item * n))
    subsample_size = min(n, max(subsample_size, k + 1))

    for b in range(reps):
        S = rng.choice(n, size=subsample_size, replace=False)
        Xb = X[S]

        km = KMeans(
            n_clusters=k,
            n_init=n_init,
            max_iter=max_iter,
            random_state=base_seed + b,
        )
        lb = km.fit_predict(Xb)

        # update co-sampled counts
        M[np.ix_(S, S)] += 1

        # update same-cluster counts efficiently by cluster blocks
        for c in range(k):
            idx_local = np.where(lb == c)[0]
            if idx_local.size <= 1:
                continue
            idx_global = S[idx_local]
            A[np.ix_(idx_global, idx_global)] += 1

    # consensus matrix
    C = np.zeros_like(A, dtype=np.float32)
    mask = M > 0
    C[mask] = A[mask] / M[mask]
    np.fill_diagonal(C, 1.0)

    # final labels: hierarchical clustering on (1 - C)
    D = 1.0 - C
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    cond = squareform(D, checks=False)
    Z = linkage(cond, method="average")
    final_labels = fcluster(Z, t=k, criterion="maxclust")  # 1..k

    labels_ser = pd.Series(final_labels, index=sample_ids, name=f"cluster_k{k}")
    return C, M, labels_ser


# Region labeling + enrichment
def infer_motor_region_label(tissue):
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


def region_enrichment_table(long_df, labels):
    """
    Returns:
      - contingency table: cluster x region_label
      - stats dict with chi2 p-value (and fisher p if 2x2)
    """
    if "sample_id" not in long_df.columns:
        print("sample_id not in long_df; adding column in")
        # in your load_data.py you create sample_id; if not present, reconstruct defensively
        long_df = long_df.copy()
        long_df["sample_id"] = (
            long_df["patient_id"].astype(str)
            + "|"
            + long_df["data_file_id"].astype(str)
        )

    meta = long_df[["sample_id", "tissue"]].drop_duplicates().set_index("sample_id")
    meta["region_label"] = meta["tissue"].map(infer_motor_region_label)

    joined = meta.join(labels.rename("cluster"), how="inner")
    tab = pd.crosstab(joined["cluster"], joined["region_label"])

    stats: Dict[str, float] = {}
    if tab.shape[0] >= 2 and tab.shape[1] >= 2:
        chi2, p, _, _ = chi2_contingency(tab.values)
        stats["chi2_p"] = float(p)

        # If it's 2x2, also provide Fisher
        if tab.shape == (2, 2):
            _, fp = fisher_exact(tab.values)
            stats["fisher_p"] = float(fp)

    return tab, stats


# Plotting
def plot_k_curve(df, x, y, out_path, title):
    plt.figure()
    plt.plot(df[x], df[y], marker="o")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(title)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_consensus_heatmap(C, out_path, title):
    plt.figure(figsize=(7, 6))
    plt.imshow(C, aspect="auto", interpolation="nearest")
    plt.colorbar(label="Consensus")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def run_tissue_consensus(
    data_dir,
    results_dir,
    k_min=2,
    k_max=10,
    reps=200,
    p_item=0.8,
    pca_on=True,
    pca_max_components=50,
    base_seed=123,
    n_init=50,
    max_iter=300,
):
    """
    End-to-end tissue run:
      - load 10 CSVs
      - prepare GSVA pathway matrix
      - standardize (+ optional PCA)
      - consensus clustering for k in [k_min..k_max]
      - write outputs + plots
    """
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    long_df, counts_matrix, _ = build_data_multiindex_matrix(data_dir, TISSUE_FILES)
    print(f"Loaded {counts_matrix.shape[1]} bulk expression profiles.")

    # prep data (ENSG->symbol, logCPM, GSVA)
    prepared = prepare_data_for_clustering(counts_matrix)
    X_path = prepared.pathway_activity.T  # samples x pathways

    pd.Series(prepared.pathway_activity.index.astype(str), name="pathway").to_csv(
        "gsva_pathways_used.csv", index=False
    )

    # Align sample ids
    sample_ids = X_path.index.astype(str).tolist()

    # Standardize pathways
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X_path.values)

    # PCA
    if pca_on:
        n_samples, n_feats = X_scaled.shape
        n_comp = min(pca_max_components, n_samples - 1, n_feats)
        if n_comp < 2:
            X_used = X_scaled
        else:
            pca = PCA(n_components=n_comp, random_state=base_seed)
            X_used = pca.fit_transform(X_scaled)
    else:
        X_used = X_scaled

    # Save basic info
    pd.Series(sample_ids, name="sample_id").to_csv(
        results_dir / "samples_used.csv", index=False
    )

    # Run k loop
    k_results: Dict[int, KResult] = {}
    rows = []

    for k in range(k_min, k_max + 1):
        C, M, labels = consensus_kmeans(
            X=X_used,
            sample_ids=sample_ids,
            k=k,
            reps=reps,
            p_item=p_item,
            base_seed=base_seed,
            n_init=n_init,
            max_iter=max_iter,
        )

        # Stability metrics
        cons_vals = _upper_triangle_values(C, M)
        pac = pac_score(cons_vals, 0.1, 0.9)
        auc = cdf_auc(cons_vals)

        # Cluster sizes
        counts = labels.value_counts().sort_index()
        min_sz = int(counts.min())
        max_sz = int(counts.max())

        # Separation/compactness metrics
        lab_arr = labels.loc[sample_ids].to_numpy()
        try:
            sil = float(silhouette_score(X_used, lab_arr))
        except Exception:
            sil = float("nan")

        within = mean_within_cluster_distance(X_used, lab_arr)

        # Region enrichment
        tab, stats = region_enrichment_table(long_df, labels)
        tab.to_csv(results_dir / f"region_enrichment_k{k}.csv")

        # Save consensus + labels
        pd.DataFrame(C, index=sample_ids, columns=sample_ids).to_csv(
            results_dir / f"consensus_k{k}.csv"
        )
        labels.rename("cluster").to_csv(results_dir / f"labels_k{k}.csv", header=True)

        # Save heatmap for each k (you can later restrict to chosen ks)
        plot_consensus_heatmap(
            C, results_dir / f"consensus_heatmap_k{k}.png", f"Consensus heatmap (k={k})"
        )

        rows.append(
            {
                "k": k,
                "PAC_0.1_0.9": pac,
                "CDF_AUC": auc,
                "silhouette": sil,
                "min_cluster_size": min_sz,
                "max_cluster_size": max_sz,
                "mean_within_dist": within,
                "chi2_p_region": stats.get("chi2_p", np.nan),
                "fisher_p_region": stats.get("fisher_p", np.nan),
            }
        )

        k_results[k] = KResult(
            k=k,
            labels=labels,
            consensus=C,
            pac=pac,
            cdf_auc=auc,
            silhouette=sil,
            min_cluster_size=min_sz,
            max_cluster_size=max_sz,
            mean_within_dist=within,
        )

    metrics_df = pd.DataFrame(rows).sort_values("k")
    metrics_df.to_csv(results_dir / "k_metrics.csv", index=False)

    # Plots for selecting k
    plot_k_curve(
        metrics_df,
        "k",
        "PAC_0.1_0.9",
        results_dir / "pac_vs_k.png",
        "PAC vs k (lower is better)",
    )
    plot_k_curve(
        metrics_df, "k", "CDF_AUC", results_dir / "cdf_auc_vs_k.png", "CDF AUC vs k"
    )
    plot_k_curve(
        metrics_df,
        "k",
        "silhouette",
        results_dir / "silhouette_vs_k.png",
        "Silhouette vs k",
    )
    plot_k_curve(
        metrics_df,
        "k",
        "mean_within_dist",
        results_dir / "within_dist_vs_k.png",
        "Mean within-cluster distance vs k",
    )

    return metrics_df, k_results


if __name__ == "__main__":
    SUBTYPES_DIR = Path(__file__).resolve().parent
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

    # Run
    metrics, _ = run_tissue_consensus(
        data_dir=DATA_DIR, results_dir=SUBTYPES_DIR / "results_motor_cortex"
    )

    print(metrics)
