from __future__ import annotations

import pandas as pd
import networkx as nx


def compute_hub_scores(
    G: nx.Graph,
    modules: dict[int, list[str]],
) -> pd.DataFrame:
    """
    Compute simple hub scores using weighted degree only.
    This is much lighter than full betweenness centrality.
    """
    if G.number_of_nodes() == 0 or len(modules) == 0:
        return pd.DataFrame(columns=["gene", "module", "weighted_degree", "degree"])

    weighted_degree = dict(G.degree(weight="weight"))
    degree = dict(G.degree())

    rows = []
    for module_id, genes in modules.items():
        for gene in genes:
            rows.append(
                {
                    "gene": gene,
                    "module": module_id,
                    "weighted_degree": weighted_degree.get(gene, 0.0),
                    "degree": degree.get(gene, 0),
                }
            )

    return (
        pd.DataFrame(rows)
        .sort_values(["module", "weighted_degree"], ascending=[True, False])
        .reset_index(drop=True)
    )


def top_hubs_per_module(
    hub_df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    if hub_df.empty:
        return hub_df.copy()

    return hub_df.groupby("module", group_keys=False).head(top_n).reset_index(drop=True)
