from __future__ import annotations

from io import StringIO
from pathlib import Path
import time

import networkx as nx
import pandas as pd
import requests

from marker_interaction_utils import (
    STRING_CALLER_IDENTITY,
    STRING_MIN_SCORE,
    STRING_SPECIES_ID,
    normalize_gene_symbol,
)


STRING_BASE_URL = "https://string-db.org/api"


def _post_string_tsv(
    endpoint: str,
    payload: dict[str, object],
    timeout: int = 120,
) -> pd.DataFrame:
    url = f"{STRING_BASE_URL}/tsv/{endpoint}"

    response = requests.post(
        url,
        data=payload,
        timeout=timeout,
    )

    response.raise_for_status()

    text = response.text.strip()

    if not text:
        return pd.DataFrame()

    return pd.read_csv(
        StringIO(text),
        sep="\t",
    )


def map_symbols_to_string(
    symbols: list[str],
    species_id: int = STRING_SPECIES_ID,
) -> pd.DataFrame:
    unique_symbols = sorted(
        {
            normalize_gene_symbol(symbol)
            for symbol in symbols
            if normalize_gene_symbol(symbol)
        }
    )

    if not unique_symbols:
        return pd.DataFrame()

    result = _post_string_tsv(
        endpoint="get_string_ids",
        payload={
            "identifiers": "\r".join(unique_symbols),
            "species": species_id,
            "limit": 1,
            "echo_query": 1,
            "caller_identity": STRING_CALLER_IDENTITY,
        },
    )

    if result.empty:
        return result

    rename_map = {}

    if "queryItem" in result.columns:
        rename_map["queryItem"] = "query_symbol"

    if "stringId" in result.columns:
        rename_map["stringId"] = "string_id"

    if "preferredName" in result.columns:
        rename_map["preferredName"] = "preferred_name"

    result = result.rename(columns=rename_map)

    required = {
        "query_symbol",
        "string_id",
        "preferred_name",
    }

    missing = required - set(result.columns)

    if missing:
        raise ValueError(
            f"Unexpected STRING mapping response. "
            f"Missing columns: {sorted(missing)}"
        )

    result["query_symbol"] = result["query_symbol"].map(normalize_gene_symbol)

    result["preferred_name"] = result["preferred_name"].map(normalize_gene_symbol)

    return result


def retrieve_string_network(
    string_ids: list[str],
    species_id: int = STRING_SPECIES_ID,
    minimum_score: float = STRING_MIN_SCORE,
) -> pd.DataFrame:
    if not string_ids:
        return pd.DataFrame()

    required_score = int(round(minimum_score * 1000))

    result = _post_string_tsv(
        endpoint="network",
        payload={
            "identifiers": "\r".join(sorted(set(string_ids))),
            "species": species_id,
            "required_score": required_score,
            "network_type": "functional",
            "add_nodes": 0,
            "caller_identity": STRING_CALLER_IDENTITY,
        },
    )

    if result.empty:
        return result

    if "score" not in result.columns:
        raise ValueError("STRING network response does not contain a score column.")

    result["score"] = pd.to_numeric(
        result["score"],
        errors="coerce",
    )

    result = result[result["score"] >= minimum_score].copy()

    return result


def build_marker_interaction_network(
    marker_table: pd.DataFrame,
    network_name: str,
    output_dir: Path,
    minimum_score: float = STRING_MIN_SCORE,
    species_id: int = STRING_SPECIES_ID,
    sleep_seconds: float = 1.0,
) -> nx.Graph:
    network_dir = output_dir / network_name
    network_dir.mkdir(parents=True, exist_ok=True)

    marker_table = marker_table.copy()
    marker_table["gene_symbol"] = marker_table["gene_symbol"].map(normalize_gene_symbol)

    marker_table = marker_table[marker_table["gene_symbol"] != ""].drop_duplicates(
        "gene_symbol"
    )

    symbols = marker_table["gene_symbol"].tolist()

    mapping = map_symbols_to_string(
        symbols=symbols,
        species_id=species_id,
    )

    mapping.to_csv(
        network_dir / "string_identifier_mapping.csv",
        index=False,
    )

    mapped_symbols = set(mapping["query_symbol"])
    unmapped = sorted(set(symbols) - mapped_symbols)

    pd.DataFrame({"gene_symbol": unmapped}).to_csv(
        network_dir / "unmapped_genes.csv",
        index=False,
    )

    time.sleep(sleep_seconds)

    edges_raw = retrieve_string_network(
        string_ids=mapping["string_id"].tolist(),
        species_id=species_id,
        minimum_score=minimum_score,
    )

    edges_raw.to_csv(
        network_dir / "string_network_raw.csv",
        index=False,
    )

    string_to_query = dict(
        zip(
            mapping["string_id"],
            mapping["query_symbol"],
        )
    )

    preferred_to_query = dict(
        zip(
            mapping["preferred_name"],
            mapping["query_symbol"],
        )
    )

    edge_rows = []

    if not edges_raw.empty:
        for _, row in edges_raw.iterrows():
            string_a = str(row.get("stringId_A", ""))
            string_b = str(row.get("stringId_B", ""))

            preferred_a = normalize_gene_symbol(row.get("preferredName_A", ""))
            preferred_b = normalize_gene_symbol(row.get("preferredName_B", ""))

            gene_a = (
                string_to_query.get(string_a)
                or preferred_to_query.get(preferred_a)
                or preferred_a
            )
            gene_b = (
                string_to_query.get(string_b)
                or preferred_to_query.get(preferred_b)
                or preferred_b
            )

            if not gene_a or not gene_b or gene_a == gene_b:
                continue

            edge_rows.append(
                {
                    "gene_a": gene_a,
                    "gene_b": gene_b,
                    "combined_score": float(row["score"]),
                    "experimental_score": float(row.get("escore", 0.0)),
                    "database_score": float(row.get("dscore", 0.0)),
                    "coexpression_score": float(row.get("ascore", 0.0)),
                    "textmining_score": float(row.get("tscore", 0.0)),
                }
            )

    edges = pd.DataFrame(edge_rows)

    if not edges.empty:
        edges["pair"] = edges.apply(
            lambda row: "||".join(
                sorted(
                    [
                        row["gene_a"],
                        row["gene_b"],
                    ]
                )
            ),
            axis=1,
        )

        edges = (
            edges.sort_values(
                "combined_score",
                ascending=False,
            )
            .drop_duplicates("pair", keep="first")
            .drop(columns="pair")
        )

    edges.to_csv(
        network_dir / "edges.csv",
        index=False,
    )

    marker_metadata = marker_table.set_index("gene_symbol").to_dict(orient="index")

    graph = nx.Graph(network_name=network_name)

    for symbol in symbols:
        attributes = marker_metadata.get(symbol, {}).copy()

        cleaned_attributes = {
            str(key): (value.item() if hasattr(value, "item") else value)
            for key, value in attributes.items()
            if pd.notna(value)
        }

        graph.add_node(
            symbol,
            **cleaned_attributes,
        )

    if not edges.empty:
        for _, edge in edges.iterrows():
            graph.add_edge(
                edge["gene_a"],
                edge["gene_b"],
                weight=float(edge["combined_score"]),
                combined_score=float(edge["combined_score"]),
                experimental_score=float(edge["experimental_score"]),
                database_score=float(edge["database_score"]),
                coexpression_score=float(edge["coexpression_score"]),
                textmining_score=float(edge["textmining_score"]),
            )

    node_rows = []

    for node, attributes in graph.nodes(data=True):
        node_rows.append(
            {
                "gene_symbol": node,
                **attributes,
                "mapped_to_string": node in mapped_symbols,
                "has_interaction": graph.degree(node) > 0,
            }
        )

    pd.DataFrame(node_rows).to_csv(
        network_dir / "nodes.csv",
        index=False,
    )

    nx.write_graphml(
        graph,
        network_dir / "graph.graphml",
    )

    summary = pd.DataFrame(
        [
            {
                "network_name": network_name,
                "n_input_genes": len(symbols),
                "n_mapped_genes": len(mapped_symbols),
                "n_unmapped_genes": len(unmapped),
                "n_graph_nodes": graph.number_of_nodes(),
                "n_nodes_with_interactions": sum(
                    graph.degree(node) > 0 for node in graph.nodes
                ),
                "n_edges": graph.number_of_edges(),
                "minimum_string_score": minimum_score,
                "species_id": species_id,
            }
        ]
    )

    summary.to_csv(
        network_dir / "retrieval_summary.csv",
        index=False,
    )

    return graph


def build_all_marker_interaction_networks(
    gene_sets: dict[str, pd.DataFrame],
    output_dir: Path,
    minimum_score: float = STRING_MIN_SCORE,
    species_id: int = STRING_SPECIES_ID,
) -> dict[str, nx.Graph]:
    output_dir.mkdir(parents=True, exist_ok=True)

    graphs: dict[str, nx.Graph] = {}
    summaries = []

    for network_name, marker_table in gene_sets.items():
        print(
            f"  Retrieving STRING network for {network_name} "
            f"({marker_table['gene_symbol'].nunique()} genes)..."
        )

        graph = build_marker_interaction_network(
            marker_table=marker_table,
            network_name=network_name,
            output_dir=output_dir,
            minimum_score=minimum_score,
            species_id=species_id,
        )

        graphs[network_name] = graph

        summary_path = output_dir / network_name / "retrieval_summary.csv"

        summaries.append(pd.read_csv(summary_path))

    pd.concat(
        summaries,
        ignore_index=True,
    ).to_csv(
        output_dir / "combined_retrieval_summary.csv",
        index=False,
    )

    return graphs


def load_saved_interaction_networks(
    output_dir: Path,
) -> dict[str, nx.Graph]:
    graphs: dict[str, nx.Graph] = {}

    for graph_path in sorted(output_dir.glob("*/graph.graphml")):
        network_name = graph_path.parent.name
        graphs[network_name] = nx.read_graphml(graph_path)

    if not graphs:
        raise FileNotFoundError(f"No saved GraphML files found under {output_dir}")

    return graphs
