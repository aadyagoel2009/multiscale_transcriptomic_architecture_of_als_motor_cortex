"""Plot the largest marker interaction components for Figure 6C."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

# Allows figure generation on a remote/HPC system without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


# PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANALYSIS_ROOT = PROJECT_ROOT / "results_motor_cortex" / "marker_interaction_analysis"

NETWORK_DIR = ANALYSIS_ROOT / "interaction_networks"

TOPOLOGY_DIR = ANALYSIS_ROOT / "network_topology"


OUTPUT_DIR = ANALYSIS_ROOT / "figures_redesigned"


# DISPLAY SETTINGS


SUBTYPE_MODULE_LABELS = {
    "C2": {
        1: "ECM remodeling",
        2: "Cytoskeleton / Rho",
        3: "Immune presentation",
        5: "Metabolism / stress",
        6: "Protein folding",
    },
    "C3": {
        1: "Mitochondrial respiration",
        2: "Translation",
        3: "Proteasome",
        4: "RNA splicing",
    },
    "C6": {
        1: "Translation / proteostasis",
        2: "Mitochondrial translation",
        3: "Energy metabolism",
        4: "Protein regulation",
    },
}

PREFERRED_LABELS = {
    "C2": [
        "FN1",
        "RHOA",
        "CD4",
        "HLA-DRA",
        "GAPDH",
        "PDIA3",
        "ACTB",
        "ENO1",
    ],
    "C3": [
        "COX4I1",
        "ATP5PO",
        "NDUFA6",
        "RPL3",
        "RPL23",
        "PSMB3",
        "SNRPD2",
        "NDUFV2",
    ],
    "C6": [
        "PRKACB",
        "PSMD14",
        "COPS4",
        "ATP5F1C",
        "EIF2S1",
        "SUCLA2",
        "MRPL3",
        "VDAC3",
    ],
}


# GLOBAL FIGURE TEXT SETTINGS

FIGURE_TITLE_FONT_SIZE = 19
PANEL_TITLE_FONT_SIZE = 15
AXIS_LABEL_FONT_SIZE = 13
TICK_LABEL_FONT_SIZE = 11
NETWORK_GENE_FONT_SIZE = 8.5

FONT_WEIGHT = "bold"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": PANEL_TITLE_FONT_SIZE,
        "axes.titleweight": FONT_WEIGHT,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "axes.labelweight": FONT_WEIGHT,
        "xtick.labelsize": TICK_LABEL_FONT_SIZE,
        "ytick.labelsize": TICK_LABEL_FONT_SIZE,
        "figure.titlesize": FIGURE_TITLE_FONT_SIZE,
        "figure.titleweight": FONT_WEIGHT,
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# GENERAL HELPERS


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


def _save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    _ensure_output_dir()

    png_path = OUTPUT_DIR / f"{filename}.png"

    pdf_path = OUTPUT_DIR / f"{filename}.pdf"

    figure.savefig(
        png_path,
        dpi=400,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"  Saved: {png_path}")

    print(f"  Saved: {pdf_path}")


def _read_csv_required(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path}")

    return pd.read_csv(path)


def _safe_numeric(
    series: pd.Series,
    default: float = 0.0,
) -> pd.Series:
    return pd.to_numeric(
        series,
        errors="coerce",
    ).fillna(default)


# SAVED NETWORK LOADING


def _candidate_network_paths(
    network_name: str,
) -> list[Path]:
    """
    Return possible saved-network locations and formats.
    """
    search_roots = [
        NETWORK_DIR,
        NETWORK_DIR / network_name,
    ]

    possible_names = [
        network_name,
        f"{network_name}_network",
        "network",
        "graph",
        "interaction_network",
    ]

    suffixes = [
        ".graphml",
        ".gml",
        ".gexf",
        ".gpickle",
        ".pickle",
        ".pkl",
    ]

    paths: list[Path] = []

    for root in search_roots:
        for name in possible_names:
            for suffix in suffixes:
                paths.append(root / f"{name}{suffix}")

    return paths


def _load_graph_from_edges_csv(
    network_name: str,
) -> Optional[nx.Graph]:
    """
    Try to reconstruct a graph from an edge-table CSV.
    """
    candidate_files = [
        NETWORK_DIR / network_name / "edges.csv",
        NETWORK_DIR / network_name / "network_edges.csv",
        NETWORK_DIR / network_name / "interaction_edges.csv",
        NETWORK_DIR / f"{network_name}_edges.csv",
        NETWORK_DIR / f"{network_name}_network_edges.csv",
    ]

    for path in candidate_files:
        if not path.exists():
            continue

        edges = pd.read_csv(path)

        source_column = None
        target_column = None

        for candidate in [
            "source",
            "gene_a",
            "node_a",
            "protein1",
            "preferredName_A",
        ]:
            if candidate in edges.columns:
                source_column = candidate
                break

        for candidate in [
            "target",
            "gene_b",
            "node_b",
            "protein2",
            "preferredName_B",
        ]:
            if candidate in edges.columns:
                target_column = candidate
                break

        if source_column is None or target_column is None:
            continue

        weight_column = None

        for candidate in [
            "weight",
            "combined_score",
            "score",
            "confidence",
        ]:
            if candidate in edges.columns:
                weight_column = candidate
                break

        graph = nx.Graph()

        for _, row in edges.iterrows():
            source = str(row[source_column])

            target = str(row[target_column])

            if weight_column:
                weight = pd.to_numeric(
                    pd.Series([row[weight_column]]),
                    errors="coerce",
                ).iloc[0]

                if pd.isna(weight):
                    weight = 1.0
            else:
                weight = 1.0

            graph.add_edge(
                source,
                target,
                weight=float(weight),
            )

        if graph.number_of_nodes() > 0:
            print(f"  Loaded {network_name} from {path}")

            return graph

    return None


def load_saved_network(
    network_name: str,
) -> nx.Graph:
    """
    Load one saved NetworkX graph using several possible formats.
    """
    for path in _candidate_network_paths(network_name):
        if not path.exists():
            continue

        suffix = path.suffix.lower()

        if suffix == ".graphml":
            graph = nx.read_graphml(path)

        elif suffix == ".gml":
            graph = nx.read_gml(path)

        elif suffix == ".gexf":
            graph = nx.read_gexf(path)

        elif suffix in {
            ".gpickle",
            ".pickle",
            ".pkl",
        }:
            graph = nx.read_gpickle(path)

        else:
            continue

        graph = nx.Graph(graph)

        print(f"  Loaded {network_name} from {path}")

        return graph

    csv_graph = _load_graph_from_edges_csv(network_name)

    if csv_graph is not None:
        return csv_graph

    raise FileNotFoundError(
        "Could not locate a saved graph for "
        f"{network_name} inside:\n{NETWORK_DIR}\n\n"
        "Supported formats: graphml, gml, gexf, "
        "gpickle, pickle, pkl, or an edge CSV."
    )


def _attach_node_metadata(
    graph: nx.Graph,
    node_metrics: pd.DataFrame,
) -> nx.Graph:
    """
    Add saved node attributes to a loaded graph when the graph format did not
    preserve them.
    """
    graph = graph.copy()

    if "gene_symbol" not in node_metrics.columns:
        return graph

    metrics = node_metrics.drop_duplicates("gene_symbol").set_index("gene_symbol")

    for node in graph.nodes:
        node_name = str(node)

        if node_name not in metrics.index:
            continue

        row = metrics.loc[node_name]

        for column in [
            "source_cluster",
            "source_clusters",
            "community",
            "component",
            "component_size",
            "weighted_degree",
            "betweenness",
            "combined_topology_score",
        ]:
            if column in metrics.columns:
                graph.nodes[node][column] = row[column]

    return graph


# FIGURE 2: INTERPRETABLE C2/C3/C6 NETWORK MODULES


def _largest_component_subgraph(
    graph: nx.Graph,
) -> nx.Graph:
    connected_graph = graph.copy()

    connected_graph.remove_nodes_from(list(nx.isolates(connected_graph)))

    if connected_graph.number_of_nodes() == 0:
        return connected_graph

    largest_component = max(
        nx.connected_components(connected_graph),
        key=len,
    )

    return connected_graph.subgraph(largest_component).copy()


def _draw_subtype_module_network(
    axis: plt.Axes,
    network_name: str,
) -> None:
    metrics_path = TOPOLOGY_DIR / network_name / "node_metrics.csv"

    metrics = _read_csv_required(metrics_path)

    graph = load_saved_network(network_name)

    graph = _attach_node_metadata(
        graph,
        metrics,
    )

    graph = _largest_component_subgraph(graph)

    if graph.number_of_nodes() == 0:
        axis.text(
            0.5,
            0.5,
            "No connected component",
            ha="center",
            va="center",
        )

        axis.axis("off")

        return

    metrics = metrics[
        metrics["gene_symbol"].astype(str).isin([str(node) for node in graph.nodes])
    ].copy()

    metrics["community"] = _safe_numeric(metrics["community"]).astype(int)

    metrics["weighted_degree"] = _safe_numeric(metrics["weighted_degree"])

    metrics["betweenness"] = _safe_numeric(metrics["betweenness"])

    metrics["combined_topology_score"] = _safe_numeric(
        metrics["combined_topology_score"]
    )

    metrics = metrics.drop_duplicates("gene_symbol").set_index("gene_symbol")

    positions = nx.spring_layout(
        graph,
        seed=123,
        weight="weight",
        iterations=400,
        k=(
            1.6
            / np.sqrt(
                max(
                    graph.number_of_nodes(),
                    1,
                )
            )
        ),
    )

    communities = sorted(
        {
            int(
                metrics.loc[
                    str(node),
                    "community",
                ]
            )
            for node in graph.nodes
            if str(node) in metrics.index
        }
    )

    community_to_index = {
        community: index for index, community in enumerate(communities)
    }

    node_colors = []

    node_sizes = []

    for node in graph.nodes:
        node_name = str(node)

        if node_name in metrics.index:
            community = int(
                metrics.loc[
                    node_name,
                    "community",
                ]
            )

            weighted_degree = float(
                metrics.loc[
                    node_name,
                    "weighted_degree",
                ]
            )

            betweenness = float(
                metrics.loc[
                    node_name,
                    "betweenness",
                ]
            )
        else:
            community = 0
            weighted_degree = 0.0
            betweenness = 0.0

        node_colors.append(
            community_to_index.get(
                community,
                0,
            )
        )

        node_sizes.append(
            min(
                900,
                90 + 26 * weighted_degree + 750 * betweenness,
            )
        )

    edge_widths = []

    for _, _, attributes in graph.edges(data=True):
        weight = attributes.get(
            "weight",
            attributes.get(
                "combined_score",
                0.7,
            ),
        )

        try:
            weight = float(weight)
        except (
            TypeError,
            ValueError,
        ):
            weight = 0.7

        edge_widths.append(0.4 + 1.7 * weight)

    nx.draw_networkx_edges(
        graph,
        positions,
        ax=axis,
        width=edge_widths,
        edge_color="#777777",
        alpha=0.28,
    )

    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=axis,
        node_size=node_sizes,
        node_color=node_colors,
        cmap="tab20",
        edgecolors="white",
        linewidths=0.7,
    )

    preferred = PREFERRED_LABELS.get(
        network_name,
        [],
    )

    labels = {node: str(node) for node in graph.nodes if str(node) in preferred}

    nx.draw_networkx_labels(
        graph,
        positions,
        labels=labels,
        font_size=NETWORK_GENE_FONT_SIZE,
        font_weight=FONT_WEIGHT,
        ax=axis,
    )

    module_lines = []

    module_map = SUBTYPE_MODULE_LABELS.get(
        network_name,
        {},
    )

    for community, label in module_map.items():
        if community in communities:
            module_lines.append(f"M{community}: {label}")

    axis.text(
        0.02,
        0.02,
        "\n".join(module_lines),
        transform=axis.transAxes,
        fontsize=9,
        fontweight=FONT_WEIGHT,
        va="bottom",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#BBBBBB",
            "alpha": 0.9,
        },
    )

    axis.set_title(
        (
            f"{network_name}: "
            f"{graph.number_of_nodes()} genes, "
            f"{graph.number_of_edges()} edges"
        ),
        fontweight=FONT_WEIGHT,
        fontsize=PANEL_TITLE_FONT_SIZE,
        pad=10,
    )

    axis.axis("off")


def make_subtype_module_figure() -> None:
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(
            18,
            6.5,
        ),
    )

    for axis, network_name in zip(
        axes,
        [
            "C2",
            "C3",
            "C6",
        ],
    ):
        _draw_subtype_module_network(
            axis,
            network_name,
        )

    figure.suptitle(
        "Subtype-Specific Interaction Modules Reveal Distinct Molecular Programs",
        fontsize=FIGURE_TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        y=0.995,
    )

    figure.tight_layout(
        rect=[
            0,
            0,
            1,
            0.95,
        ]
    )

    _save_figure(
        figure,
        "figure_subtype_module_networks",
    )


# MAIN


def main() -> None:
    """Render the manuscript subtype marker-network panel."""
    _ensure_output_dir()
    make_subtype_module_figure()


if __name__ == "__main__":
    main()
