from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def _detect_communities(
    graph: nx.Graph,
) -> dict[str, int]:
    """
    Detect communities among connected nodes.

    Isolated nodes are assigned community 0.
    """
    connected_graph = graph.copy()
    connected_graph.remove_nodes_from(list(nx.isolates(connected_graph)))

    membership = {str(node): 0 for node in graph.nodes}

    if connected_graph.number_of_nodes() == 0:
        return membership

    communities = list(
        nx.community.greedy_modularity_communities(
            connected_graph,
            weight="weight",
        )
    )

    communities = sorted(
        communities,
        key=len,
        reverse=True,
    )

    for community_id, community_nodes in enumerate(
        communities,
        start=1,
    ):
        for node in community_nodes:
            membership[str(node)] = community_id

    return membership


def _calculate_component_eigenvector_centrality(
    graph: nx.Graph,
) -> dict[str, float]:
    """
    Calculate eigenvector centrality separately within each connected
    component.

    The values are retained as descriptive statistics, but they are not
    included in the final combined topology score because values from
    disconnected components are not directly comparable.
    """
    eigenvector: dict[str, float] = {str(node): 0.0 for node in graph.nodes}

    for component_nodes in nx.connected_components(graph):
        component_graph = graph.subgraph(component_nodes).copy()

        number_of_nodes = component_graph.number_of_nodes()

        if number_of_nodes == 1:
            node = next(iter(component_graph.nodes))

            eigenvector[str(node)] = 0.0
            continue

        if number_of_nodes == 2:
            for node in component_graph.nodes:
                eigenvector[str(node)] = 1.0

            continue

        try:
            component_values = nx.eigenvector_centrality(
                component_graph,
                max_iter=5000,
                tol=1e-9,
                weight="weight",
            )

        except nx.PowerIterationFailedConvergence:
            weighted_degrees = dict(component_graph.degree(weight="weight"))

            maximum_weighted_degree = max(
                weighted_degrees.values(),
                default=0.0,
            )

            if maximum_weighted_degree > 0:
                component_values = {
                    node: (degree / maximum_weighted_degree)
                    for node, degree in weighted_degrees.items()
                }
            else:
                component_values = {node: 0.0 for node in component_graph.nodes}

        for node, value in component_values.items():
            eigenvector[str(node)] = float(value)

    return eigenvector


def analyze_marker_network(
    graph: nx.Graph,
    network_name: str,
    output_dir: Path,
) -> dict[str, object]:
    """
    Calculate node-level and graph-level topology statistics for one
    marker-interaction network.
    """
    network_dir = Path(output_dir) / network_name

    network_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    degree = dict(graph.degree())

    weighted_degree = dict(graph.degree(weight="weight"))

    connected_graph = graph.copy()

    connected_graph.remove_nodes_from(list(nx.isolates(connected_graph)))

    # --------------------------------------------------------------
    # Centrality
    # --------------------------------------------------------------

    if connected_graph.number_of_nodes() > 1:
        betweenness = nx.betweenness_centrality(
            connected_graph,
            weight=None,
            normalized=True,
        )

        closeness = nx.closeness_centrality(connected_graph)

        eigenvector = _calculate_component_eigenvector_centrality(connected_graph)

    else:
        betweenness = {}
        closeness = {}
        eigenvector = {}

    # --------------------------------------------------------------
    # Communities and connected components
    # --------------------------------------------------------------

    community_membership = _detect_communities(graph)

    components = list(nx.connected_components(connected_graph))

    components = sorted(
        components,
        key=len,
        reverse=True,
    )

    component_id_map: dict[
        str,
        int,
    ] = {}

    component_size_map: dict[
        str,
        int,
    ] = {}

    for component_id, component_nodes in enumerate(
        components,
        start=1,
    ):
        component_size = len(component_nodes)

        for node in component_nodes:
            component_id_map[str(node)] = component_id

            component_size_map[str(node)] = component_size

    largest_component_size = len(components[0]) if components else 0

    # --------------------------------------------------------------
    # Node table
    # --------------------------------------------------------------

    node_rows: list[dict[str, object]] = []

    for node, attributes in graph.nodes(data=True):
        node_string = str(node)

        component_size = int(
            component_size_map.get(
                node_string,
                0,
            )
        )

        node_row = {
            "network_name": network_name,
            "gene_symbol": node_string,
            "degree": int(
                degree.get(
                    node,
                    0,
                )
            ),
            "weighted_degree": float(
                weighted_degree.get(
                    node,
                    0.0,
                )
            ),
            "betweenness": float(
                betweenness.get(
                    node,
                    0.0,
                )
            ),
            "closeness": float(
                closeness.get(
                    node,
                    0.0,
                )
            ),
            "eigenvector_centrality": float(
                eigenvector.get(
                    node_string,
                    0.0,
                )
            ),
            "community": int(
                community_membership.get(
                    node_string,
                    0,
                )
            ),
            "component": int(
                component_id_map.get(
                    node_string,
                    0,
                )
            ),
            "component_size": component_size,
            "is_largest_component": bool(
                component_size > 0 and component_size == largest_component_size
            ),
        }

        for key, value in attributes.items():
            if key not in node_row:
                node_row[key] = value

        node_rows.append(node_row)

    node_metrics = pd.DataFrame(node_rows)

    if not node_metrics.empty:
        node_metrics["degree_rank"] = (
            node_metrics["degree"]
            .rank(
                method="min",
                ascending=False,
            )
            .astype(int)
        )

        node_metrics["weighted_degree_rank"] = (
            node_metrics["weighted_degree"]
            .rank(
                method="min",
                ascending=False,
            )
            .astype(int)
        )

        node_metrics["betweenness_rank"] = (
            node_metrics["betweenness"]
            .rank(
                method="min",
                ascending=False,
            )
            .astype(int)
        )

        weighted_degree_percentile = node_metrics["weighted_degree"].rank(
            pct=True,
            method="average",
        )

        betweenness_percentile = node_metrics["betweenness"].rank(
            pct=True,
            method="average",
        )

        # Final ranking excludes eigenvector centrality because
        # eigenvector values are not directly comparable across
        # disconnected components.
        node_metrics["combined_topology_score"] = (
            weighted_degree_percentile + betweenness_percentile
        ) / 2.0

        # Isolated nodes should not receive a meaningful topology score.
        node_metrics.loc[
            node_metrics["degree"] == 0,
            "combined_topology_score",
        ] = 0.0

        node_metrics = node_metrics.sort_values(
            [
                "combined_topology_score",
                "component_size",
                "weighted_degree",
                "betweenness",
            ],
            ascending=[
                False,
                False,
                False,
                False,
            ],
        ).reset_index(drop=True)

        node_metrics["combined_topology_rank"] = np.arange(
            1,
            len(node_metrics) + 1,
        )

    node_metrics.to_csv(
        network_dir / "node_metrics.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Network summary
    # --------------------------------------------------------------

    number_of_connected_nodes = connected_graph.number_of_nodes()

    total_number_of_nodes = graph.number_of_nodes()

    network_density = (
        nx.density(connected_graph) if number_of_connected_nodes > 1 else 0.0
    )

    mean_degree = (
        float(np.mean([value for _, value in connected_graph.degree()]))
        if number_of_connected_nodes > 0
        else 0.0
    )

    mean_weighted_degree = (
        float(np.mean([value for _, value in connected_graph.degree(weight="weight")]))
        if number_of_connected_nodes > 0
        else 0.0
    )

    number_of_communities = len(
        {community for community in community_membership.values() if community > 0}
    )

    network_summary = pd.DataFrame(
        [
            {
                "network_name": network_name,
                "n_nodes": total_number_of_nodes,
                "n_connected_nodes": (number_of_connected_nodes),
                "connected_node_fraction": (
                    number_of_connected_nodes / total_number_of_nodes
                    if total_number_of_nodes
                    else 0.0
                ),
                "n_edges": (graph.number_of_edges()),
                "density_connected_graph": (network_density),
                "n_components": len(components),
                "largest_component_size": (largest_component_size),
                "largest_component_fraction": (
                    largest_component_size / total_number_of_nodes
                    if total_number_of_nodes
                    else 0.0
                ),
                "largest_component_fraction_connected": (
                    largest_component_size / number_of_connected_nodes
                    if number_of_connected_nodes
                    else 0.0
                ),
                "mean_degree_connected_graph": (mean_degree),
                "mean_weighted_degree_connected_graph": (mean_weighted_degree),
                "n_communities": (number_of_communities),
            }
        ]
    )

    network_summary.to_csv(
        network_dir / "network_summary.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Top hubs
    # --------------------------------------------------------------

    top_hubs = node_metrics[node_metrics["degree"] > 0].head(20).copy()

    top_hubs.to_csv(
        network_dir / "top_hubs.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Community summary
    # --------------------------------------------------------------

    community_rows: list[dict[str, object]] = []

    if not node_metrics.empty:
        connected_metrics = node_metrics[node_metrics["community"] > 0].copy()

        for community_id, subset in connected_metrics.groupby("community"):
            subset = subset.sort_values(
                [
                    "combined_topology_score",
                    "weighted_degree",
                    "betweenness",
                ],
                ascending=[
                    False,
                    False,
                    False,
                ],
            )

            top_genes = subset.head(10)["gene_symbol"].tolist()

            community_rows.append(
                {
                    "network_name": network_name,
                    "community": int(community_id),
                    "n_genes": int(len(subset)),
                    "n_subtypes": int(subset["source_cluster"].nunique())
                    if "source_cluster" in subset.columns
                    else np.nan,
                    "source_clusters": (
                        ";".join(
                            sorted(
                                subset["source_cluster"].dropna().astype(str).unique()
                            )
                        )
                        if "source_cluster" in subset.columns
                        else ""
                    ),
                    "top_genes": ";".join(top_genes),
                }
            )

    communities = pd.DataFrame(community_rows)

    communities.to_csv(
        network_dir / "communities.csv",
        index=False,
    )

    return {
        "graph": graph,
        "node_metrics": node_metrics,
        "network_summary": network_summary,
        "communities": communities,
    }


def analyze_all_marker_networks(
    networks: dict[str, nx.Graph],
    output_dir: Path,
) -> dict[str, dict[str, object],]:
    """
    Run topology analysis for all marker-interaction networks.
    """
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results: dict[
        str,
        dict[str, object],
    ] = {}

    network_summaries: list[pd.DataFrame] = []

    for network_name, graph in networks.items():
        print(
            f"  Analyzing topology for {network_name}: "
            f"{graph.number_of_nodes()} nodes, "
            f"{graph.number_of_edges()} edges"
        )

        result = analyze_marker_network(
            graph=graph,
            network_name=network_name,
            output_dir=output_dir,
        )

        results[network_name] = result

        network_summaries.append(result["network_summary"])

    combined_summary = pd.concat(
        network_summaries,
        ignore_index=True,
    )

    combined_summary.to_csv(
        output_dir / "combined_network_summary.csv",
        index=False,
    )

    return results


def load_saved_topology_results(
    topology_dir: Path,
    networks: dict[str, nx.Graph],
) -> dict[str, dict[str, object],]:
    """
    Load saved topology outputs while retaining the NetworkX graphs.
    """
    results: dict[
        str,
        dict[str, object],
    ] = {}

    for network_name, graph in networks.items():
        network_dir = Path(topology_dir) / network_name

        results[network_name] = {
            "graph": graph,
            "node_metrics": pd.read_csv(network_dir / "node_metrics.csv"),
            "network_summary": pd.read_csv(network_dir / "network_summary.csv"),
            "communities": pd.read_csv(network_dir / "communities.csv"),
        }

    return results
