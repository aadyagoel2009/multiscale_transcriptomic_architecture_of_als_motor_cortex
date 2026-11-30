from __future__ import annotations

import pandas as pd
import numpy as np
import networkx as nx


def build_threshold_adjacency(
    corr: pd.DataFrame,
    threshold: float = 0.6,
    use_absolute: bool = True,
) -> pd.DataFrame:
    """
    Build adjacency by thresholding the correlation matrix.
    """
    arr = corr.values.copy()

    if use_absolute:
        mask = np.abs(arr) >= threshold
    else:
        mask = arr >= threshold

    adj = np.where(mask, arr, 0.0)
    np.fill_diagonal(adj, 0.0)

    return pd.DataFrame(adj, index=corr.index, columns=corr.columns)


def build_topk_adjacency(
    corr: pd.DataFrame,
    top_k_per_gene: int = 20,
    use_absolute: bool = True,
) -> pd.DataFrame:
    """
    For each gene, keep only the top-k strongest correlations.
    Symmetrizes the final matrix.
    """
    genes = corr.index.tolist()
    arr = corr.values.copy()
    np.fill_diagonal(arr, 0.0)

    if use_absolute:
        rank_arr = np.abs(arr)
    else:
        rank_arr = arr.copy()

    out = np.zeros_like(arr)

    for i in range(arr.shape[0]):
        row = rank_arr[i]
        top_idx = np.argsort(row)[::-1][:top_k_per_gene]
        out[i, top_idx] = arr[i, top_idx]

    # symmetrize
    out = np.maximum(out, out.T)
    np.fill_diagonal(out, 0.0)

    return pd.DataFrame(out, index=genes, columns=genes)


def adjacency_to_graph(adjacency: pd.DataFrame) -> nx.Graph:
    """
    Convert adjacency matrix to weighted undirected graph.
    Removes zero-weight edges.
    """
    G = nx.from_pandas_adjacency(adjacency)

    zero_edges = [
        (u, v) for u, v, d in G.edges(data=True) if d.get("weight", 0.0) == 0.0
    ]
    G.remove_edges_from(zero_edges)

    isolated = [n for n, deg in G.degree() if deg == 0]
    G.remove_nodes_from(isolated)

    return G
