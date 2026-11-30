from __future__ import annotations

import pandas as pd
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities


def detect_modules(
    G: nx.Graph,
    min_module_size: int = 5,
) -> dict[int, list[str]]:
    """
    Detect graph communities/modules using greedy modularity.

    Returns
    -------
    dict[module_id] = sorted list of genes
    """
    if G.number_of_nodes() == 0:
        return {}

    comms = list(greedy_modularity_communities(G, weight="weight"))

    modules = {}
    module_id = 1
    for c in comms:
        genes = sorted(list(c))
        if len(genes) >= min_module_size:
            modules[module_id] = genes
            module_id += 1

    return modules


def module_membership_table(modules: dict[int, list[str]]) -> pd.DataFrame:
    rows = []
    for module_id, genes in modules.items():
        for gene in genes:
            rows.append({"gene": gene, "module": module_id})
    return pd.DataFrame(rows).sort_values(["module", "gene"]).reset_index(drop=True)


def module_size_table(modules: dict[int, list[str]]) -> pd.DataFrame:
    rows = []
    for module_id, genes in modules.items():
        rows.append(
            {
                "module": module_id,
                "n_genes": len(genes),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("n_genes", ascending=False)
        .reset_index(drop=True)
    )
