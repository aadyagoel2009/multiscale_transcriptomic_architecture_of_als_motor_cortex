from __future__ import annotations

from itertools import combinations_with_replacement
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def _extract_source_cluster(
    node_attributes: dict,
) -> str:
    """
    Extract one source subtype from a network node.

    The current marker sets contain one source subtype per gene. If a future
    analysis contains shared markers, source_cluster is preferred over the
    semicolon-separated source_clusters field.
    """
    source_cluster = node_attributes.get("source_cluster")

    if (
        source_cluster is not None
        and str(source_cluster).strip()
        and str(source_cluster).lower() not in {"nan", "none"}
    ):
        return str(source_cluster).strip()

    source_clusters = node_attributes.get("source_clusters")

    if (
        source_clusters is not None
        and str(source_clusters).strip()
        and str(source_clusters).lower() not in {"nan", "none"}
    ):
        values = [
            value.strip() for value in str(source_clusters).split(";") if value.strip()
        ]

        if values:
            return values[0]

    return "Unknown"


def _ordered_pair(
    cluster_a: str,
    cluster_b: str,
) -> tuple[str, str]:
    """
    Create a consistently ordered subtype pair.
    """

    def cluster_number(
        value: str,
    ) -> tuple[int, str]:
        value = str(value)

        if value.startswith("C"):
            try:
                return (
                    int(value[1:]),
                    value,
                )
            except ValueError:
                pass

        return (
            999,
            value,
        )

    ordered = sorted(
        [
            cluster_a,
            cluster_b,
        ],
        key=cluster_number,
    )

    return (
        ordered[0],
        ordered[1],
    )


def analyze_edge_composition(
    graph: nx.Graph,
    network_name: str,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """
    Classify network edges by the source subtype of their endpoint genes.
    """
    network_output_dir = Path(output_dir) / network_name

    network_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    node_rows: list[dict[str, object]] = []

    node_cluster_map: dict[
        str,
        str,
    ] = {}

    for node, attributes in graph.nodes(data=True):
        gene_symbol = str(node)

        source_cluster = _extract_source_cluster(attributes)

        node_cluster_map[gene_symbol] = source_cluster

        node_rows.append(
            {
                "network_name": network_name,
                "gene_symbol": gene_symbol,
                "source_cluster": (source_cluster),
                "degree": int(graph.degree(node)),
                "weighted_degree": float(
                    graph.degree(
                        node,
                        weight="weight",
                    )
                ),
            }
        )

    node_table = pd.DataFrame(node_rows)

    node_table.to_csv(
        network_output_dir / "node_subtype_assignments.csv",
        index=False,
    )

    edge_rows: list[dict[str, object]] = []

    for gene_a, gene_b, attributes in graph.edges(data=True):
        cluster_a = node_cluster_map.get(
            str(gene_a),
            "Unknown",
        )

        cluster_b = node_cluster_map.get(
            str(gene_b),
            "Unknown",
        )

        ordered_cluster_a, ordered_cluster_b = _ordered_pair(
            cluster_a,
            cluster_b,
        )

        edge_class = "within_subtype" if cluster_a == cluster_b else "cross_subtype"

        edge_rows.append(
            {
                "network_name": network_name,
                "gene_a": str(gene_a),
                "gene_b": str(gene_b),
                "cluster_a": (cluster_a),
                "cluster_b": (cluster_b),
                "subtype_pair": (f"{ordered_cluster_a}-" f"{ordered_cluster_b}"),
                "edge_class": (edge_class),
                "weight": float(
                    attributes.get(
                        "weight",
                        attributes.get(
                            "combined_score",
                            1.0,
                        ),
                    )
                ),
            }
        )

    edge_table = pd.DataFrame(edge_rows)

    edge_table.to_csv(
        network_output_dir / "edge_subtype_assignments.csv",
        index=False,
    )

    if edge_table.empty:
        empty_summary = pd.DataFrame(
            columns=[
                "network_name",
                "subtype_pair",
                "edge_class",
                "n_edges",
                "edge_fraction",
                "mean_edge_weight",
                "total_edge_weight",
                "expected_edge_fraction",
                "observed_expected_ratio",
            ]
        )

        empty_summary.to_csv(
            network_output_dir / "edge_pair_summary.csv",
            index=False,
        )

        return {
            "edges": edge_table,
            "edge_summary": empty_summary,
            "node_summary": pd.DataFrame(),
        }

    total_edges = len(edge_table)

    connected_nodes = node_table[node_table["degree"] > 0].copy()

    subtype_counts = connected_nodes["source_cluster"].value_counts().to_dict()

    total_connected_nodes = int(len(connected_nodes))

    expected_fraction_map: dict[
        str,
        float,
    ] = {}

    clusters = sorted(subtype_counts)

    total_possible_pairs = total_connected_nodes * (total_connected_nodes - 1) / 2

    if total_possible_pairs > 0:
        for cluster_a, cluster_b in combinations_with_replacement(
            clusters,
            2,
        ):
            n_a = subtype_counts[cluster_a]

            n_b = subtype_counts[cluster_b]

            if cluster_a == cluster_b:
                possible_pairs = n_a * (n_a - 1) / 2
            else:
                possible_pairs = n_a * n_b

            ordered_a, ordered_b = _ordered_pair(
                cluster_a,
                cluster_b,
            )

            pair_name = f"{ordered_a}-" f"{ordered_b}"

            expected_fraction_map[pair_name] = possible_pairs / total_possible_pairs

    edge_summary = edge_table.groupby(
        [
            "network_name",
            "subtype_pair",
            "edge_class",
        ],
        as_index=False,
    ).agg(
        n_edges=(
            "subtype_pair",
            "size",
        ),
        mean_edge_weight=(
            "weight",
            "mean",
        ),
        total_edge_weight=(
            "weight",
            "sum",
        ),
    )

    edge_summary["edge_fraction"] = edge_summary["n_edges"] / total_edges

    edge_summary["expected_edge_fraction"] = (
        edge_summary["subtype_pair"].map(expected_fraction_map).fillna(0.0)
    )

    edge_summary["observed_expected_ratio"] = np.where(
        edge_summary["expected_edge_fraction"] > 0,
        (edge_summary["edge_fraction"] / edge_summary["expected_edge_fraction"]),
        np.nan,
    )

    edge_summary = edge_summary.sort_values(
        [
            "edge_class",
            "n_edges",
        ],
        ascending=[
            True,
            False,
        ],
    ).reset_index(drop=True)

    edge_summary.to_csv(
        network_output_dir / "edge_pair_summary.csv",
        index=False,
    )

    node_summary = node_table.groupby(
        [
            "network_name",
            "source_cluster",
        ],
        as_index=False,
    ).agg(
        n_input_nodes=(
            "gene_symbol",
            "nunique",
        ),
        n_connected_nodes=(
            "degree",
            lambda values: int((values > 0).sum()),
        ),
        mean_degree=(
            "degree",
            "mean",
        ),
        mean_weighted_degree=(
            "weighted_degree",
            "mean",
        ),
    )

    node_summary["connected_fraction"] = (
        node_summary["n_connected_nodes"] / node_summary["n_input_nodes"]
    )

    node_summary.to_csv(
        network_output_dir / "subtype_node_summary.csv",
        index=False,
    )

    edge_class_summary = edge_table.groupby(
        [
            "network_name",
            "edge_class",
        ],
        as_index=False,
    ).agg(
        n_edges=(
            "edge_class",
            "size",
        ),
        mean_edge_weight=(
            "weight",
            "mean",
        ),
        total_edge_weight=(
            "weight",
            "sum",
        ),
    )

    edge_class_summary["edge_fraction"] = edge_class_summary["n_edges"] / total_edges

    edge_class_summary.to_csv(
        network_output_dir / "within_vs_cross_subtype_summary.csv",
        index=False,
    )

    return {
        "edges": edge_table,
        "edge_summary": edge_summary,
        "node_summary": node_summary,
        "edge_class_summary": (edge_class_summary),
    }


def analyze_all_edge_compositions(
    networks: dict[str, nx.Graph],
    output_dir: Path,
    network_names: tuple[str, ...] = (
        "C1_C3_family",
        "C5_C6_C7_family",
        "pan_subtype",
    ),
) -> dict[str, dict[str, pd.DataFrame],]:
    """
    Run subtype edge-composition analysis for family and pan-subtype graphs.
    """
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results: dict[
        str,
        dict[str, pd.DataFrame],
    ] = {}

    combined_edge_summaries: list[pd.DataFrame] = []

    combined_node_summaries: list[pd.DataFrame] = []

    combined_edge_class_summaries: list[pd.DataFrame] = []

    for network_name in network_names:
        if network_name not in networks:
            print(f"  Skipping {network_name}: " "network was not found.")
            continue

        graph = networks[network_name]

        print(f"  Analyzing subtype edge composition for " f"{network_name}...")

        result = analyze_edge_composition(
            graph=graph,
            network_name=network_name,
            output_dir=output_dir,
        )

        results[network_name] = result

        if not result["edge_summary"].empty:
            combined_edge_summaries.append(result["edge_summary"])

        if not result["node_summary"].empty:
            combined_node_summaries.append(result["node_summary"])

        if "edge_class_summary" in result and not result["edge_class_summary"].empty:
            combined_edge_class_summaries.append(result["edge_class_summary"])

    if combined_edge_summaries:
        pd.concat(
            combined_edge_summaries,
            ignore_index=True,
        ).to_csv(
            output_dir / "combined_edge_pair_summary.csv",
            index=False,
        )

    if combined_node_summaries:
        pd.concat(
            combined_node_summaries,
            ignore_index=True,
        ).to_csv(
            output_dir / "combined_subtype_node_summary.csv",
            index=False,
        )

    if combined_edge_class_summaries:
        pd.concat(
            combined_edge_class_summaries,
            ignore_index=True,
        ).to_csv(
            output_dir / "combined_within_vs_cross_summary.csv",
            index=False,
        )

    return results
