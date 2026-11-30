from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


# DISPLAY SETTINGS

SUBTYPE_COLORS = {
    "C1": "#D95F02",
    "C2": "#7570B3",
    "C3": "#E7298A",
    "C4": "#66A61E",
    "C5": "#1B9E77",
    "C6": "#E6AB02",
    "C7": "#1F78B4",
}

DEFAULT_NODE_COLOR = "#BDBDBD"
SHARED_NODE_COLOR = "#666666"


# GENERAL HELPERS


def _save_figure(
    figure: plt.Figure,
    output_dir: Path,
    filename: str,
) -> None:
    """
    Save one figure as both PNG and PDF.
    """
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        output_dir / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.close(figure)


def _safe_bool_series(
    dataframe: pd.DataFrame,
    column: str,
    default: bool = False,
) -> pd.Series:
    """
    Return a Boolean Series even when a column is absent or contains
    inconsistent values.
    """
    if column not in dataframe.columns:
        return pd.Series(
            default,
            index=dataframe.index,
            dtype=bool,
        )

    series = dataframe[column]

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(default).astype(bool)

    normalized = series.fillna(default).astype(str).str.strip().str.lower()

    true_values = {
        "true",
        "1",
        "yes",
        "y",
        "t",
    }

    return normalized.isin(true_values)


def _safe_numeric_series(
    dataframe: pd.DataFrame,
    column: str,
    default: float = 0.0,
) -> pd.Series:
    """
    Return a numeric Series even when a column is absent.
    """
    if column not in dataframe.columns:
        return pd.Series(
            default,
            index=dataframe.index,
            dtype=float,
        )

    return pd.to_numeric(
        dataframe[column],
        errors="coerce",
    ).fillna(default)


def _source_cluster_for_node(
    graph: nx.Graph,
    node: str,
) -> str:
    """
    Extract the source subtype used to color a graph node.
    """
    attributes = graph.nodes[node]

    source_cluster = attributes.get(
        "source_cluster",
        "",
    )

    if (
        source_cluster is not None
        and str(source_cluster).strip()
        and str(source_cluster).lower()
        not in {
            "nan",
            "none",
        }
    ):
        return str(source_cluster).strip()

    source_clusters = attributes.get(
        "source_clusters",
        "",
    )

    if (
        source_clusters is not None
        and str(source_clusters).strip()
        and str(source_clusters).lower()
        not in {
            "nan",
            "none",
        }
    ):
        values = [
            value.strip() for value in str(source_clusters).split(";") if value.strip()
        ]

        if len(values) == 1:
            return values[0]

        if len(values) > 1:
            return "shared"

    return ""


def _create_subtype_legend(
    clusters: list[str],
) -> list[Line2D]:
    """
    Create subtype-color legend entries.
    """
    legend_handles: list[Line2D] = []

    for cluster in clusters:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markerfacecolor=SUBTYPE_COLORS.get(
                    cluster,
                    DEFAULT_NODE_COLOR,
                ),
                markeredgecolor="white",
                markersize=7,
                label=cluster,
            )
        )

    return legend_handles


# NETWORK DRAWING


def _draw_marker_network(
    graph: nx.Graph,
    node_metrics: pd.DataFrame,
    axis: plt.Axes,
    title: str,
    label_count: int = 10,
    layout_seed: int = 123,
) -> None:
    """
    Draw connected nodes from one marker-interaction network.

    Node color:
        source subtype

    Node size:
        weighted degree and betweenness

    Node labels:
        top nodes by corrected combined topology score
    """
    connected_nodes = [node for node in graph.nodes if graph.degree(node) > 0]

    if not connected_nodes:
        axis.text(
            0.5,
            0.5,
            "No connected marker genes",
            ha="center",
            va="center",
            fontsize=11,
        )

        axis.set_title(
            title,
            fontweight="bold",
        )

        axis.axis("off")

        return

    connected_graph = graph.subgraph(connected_nodes).copy()

    positions = nx.spring_layout(
        connected_graph,
        seed=layout_seed,
        weight="weight",
        k=(
            1.2
            / np.sqrt(
                max(
                    connected_graph.number_of_nodes(),
                    1,
                )
            )
        ),
        iterations=250,
    )

    metrics = node_metrics.copy()

    if "gene_symbol" not in metrics.columns:
        metrics["gene_symbol"] = metrics.index.astype(str)

    metrics["gene_symbol"] = metrics["gene_symbol"].astype(str)

    metrics = metrics.drop_duplicates(
        "gene_symbol",
        keep="first",
    ).set_index("gene_symbol")

    node_sizes: list[float] = []

    node_colors: list[str] = []

    for node in connected_graph.nodes:
        node_name = str(node)

        if node_name in metrics.index:
            weighted_degree = float(
                pd.to_numeric(
                    metrics.loc[
                        node_name,
                        "weighted_degree",
                    ]
                    if "weighted_degree" in metrics.columns
                    else 0.0,
                    errors="coerce",
                )
            )

            betweenness = float(
                pd.to_numeric(
                    metrics.loc[
                        node_name,
                        "betweenness",
                    ]
                    if "betweenness" in metrics.columns
                    else 0.0,
                    errors="coerce",
                )
            )

            if not np.isfinite(weighted_degree):
                weighted_degree = 0.0

            if not np.isfinite(betweenness):
                betweenness = 0.0

        else:
            weighted_degree = float(
                connected_graph.degree(
                    node,
                    weight="weight",
                )
            )

            betweenness = 0.0

        node_size = 70.0 + 28.0 * weighted_degree + 900.0 * betweenness

        node_sizes.append(
            min(
                max(
                    node_size,
                    70.0,
                ),
                900.0,
            )
        )

        source_cluster = _source_cluster_for_node(
            graph=connected_graph,
            node=node,
        )

        if source_cluster == "shared":
            node_color = SHARED_NODE_COLOR
        else:
            node_color = SUBTYPE_COLORS.get(
                source_cluster,
                DEFAULT_NODE_COLOR,
            )

        node_colors.append(node_color)

    edge_widths: list[float] = []

    for _, _, edge_attributes in connected_graph.edges(data=True):
        weight = edge_attributes.get(
            "weight",
            edge_attributes.get(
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

        edge_widths.append(0.5 + 2.0 * weight)

    nx.draw_networkx_edges(
        connected_graph,
        positions,
        ax=axis,
        edge_color="#777777",
        width=edge_widths,
        alpha=0.28,
    )

    nx.draw_networkx_nodes(
        connected_graph,
        positions,
        ax=axis,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="white",
        linewidths=0.7,
        alpha=0.95,
    )

    connected_metrics = node_metrics[
        node_metrics["gene_symbol"]
        .astype(str)
        .isin([str(node) for node in connected_graph.nodes])
    ].copy()

    if not connected_metrics.empty:
        sort_columns: list[str] = []

        ascending: list[bool] = []

        for column in [
            "combined_topology_score",
            "component_size",
            "weighted_degree",
            "betweenness",
        ]:
            if column in connected_metrics.columns:
                connected_metrics[column] = pd.to_numeric(
                    connected_metrics[column],
                    errors="coerce",
                ).fillna(0.0)

                sort_columns.append(column)

                ascending.append(False)

        if sort_columns:
            connected_metrics = connected_metrics.sort_values(
                sort_columns,
                ascending=ascending,
            )

        label_genes = (
            connected_metrics.head(label_count)["gene_symbol"].astype(str).tolist()
        )

        labels = {
            node: str(node)
            for node in connected_graph.nodes
            if str(node) in set(label_genes)
        }

        nx.draw_networkx_labels(
            connected_graph,
            positions,
            labels=labels,
            font_size=6.5,
            font_weight="bold",
            ax=axis,
        )

    axis.set_title(
        title,
        fontweight="bold",
        fontsize=12,
    )

    axis.axis("off")


# INTEGRATION HEATMAP


def _prepare_integration_heatmap_data(
    integrated_results: pd.DataFrame,
    top_n: int = 35,
) -> tuple[pd.DataFrame, np.ndarray,]:
    """
    Prepare corrected multi-evidence data for the integration heatmap.

    The new gene-level integration table does not need an is_marker column:
    every row originated from the marker analysis. Therefore, marker evidence
    is set to True when that column is absent.
    """
    if integrated_results is None:
        raise ValueError(
            "integrated_results is None. "
            "The integration function must return a DataFrame."
        )

    if not isinstance(
        integrated_results,
        pd.DataFrame,
    ):
        raise TypeError("integrated_results must be a pandas DataFrame.")

    if integrated_results.empty:
        return (
            pd.DataFrame(),
            np.empty(
                (
                    0,
                    4,
                )
            ),
        )

    data = integrated_results.copy()

    if "gene_symbol" not in data.columns:
        raise ValueError(
            "The integrated results table does not contain " "a gene_symbol column."
        )

    # Every row in the corrected integration output is marker-derived.
    if "is_marker" not in data.columns:
        data["is_marker"] = True
    else:
        data["is_marker"] = _safe_bool_series(
            data,
            "is_marker",
            default=True,
        )

    data["is_coexpression_hub"] = _safe_bool_series(
        data,
        "is_coexpression_hub",
        default=False,
    )

    data["is_interaction_hub"] = _safe_bool_series(
        data,
        "is_interaction_hub",
        default=False,
    )

    data["is_bridge_central"] = _safe_bool_series(
        data,
        "is_bridge_central",
        default=False,
    )

    if "n_evidence_layers" not in data.columns:
        data["n_evidence_layers"] = (
            data[
                [
                    "is_marker",
                    "is_coexpression_hub",
                    "is_interaction_hub",
                    "is_bridge_central",
                ]
            ]
            .astype(int)
            .sum(axis=1)
        )

    if "combined_evidence_score" not in data.columns:
        data["combined_evidence_score"] = _safe_numeric_series(
            data,
            "n_evidence_layers",
            default=1.0,
        )

    data["n_evidence_layers"] = _safe_numeric_series(
        data,
        "n_evidence_layers",
        default=1.0,
    )

    data["combined_evidence_score"] = _safe_numeric_series(
        data,
        "combined_evidence_score",
        default=0.0,
    )

    data = (
        data.sort_values(
            [
                "n_evidence_layers",
                "combined_evidence_score",
                "is_interaction_hub",
                "is_bridge_central",
                "is_coexpression_hub",
            ],
            ascending=[
                False,
                False,
                False,
                False,
                False,
            ],
        )
        .drop_duplicates(
            "gene_symbol",
            keep="first",
        )
        .head(top_n)
        .reset_index(drop=True)
    )

    evidence_columns = [
        "is_marker",
        "is_coexpression_hub",
        "is_interaction_hub",
        "is_bridge_central",
    ]

    evidence_matrix = data[evidence_columns].astype(float).to_numpy()

    return (
        data,
        evidence_matrix,
    )


def _make_integration_heatmap(
    integrated_results: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Create the corrected multi-evidence candidate heatmap.
    """
    top_candidates, evidence_matrix = _prepare_integration_heatmap_data(
        integrated_results=(integrated_results),
        top_n=35,
    )

    if top_candidates.empty:
        print(
            "  Skipping integration heatmap: "
            "no integrated candidates were available."
        )

        return

    figure_height = max(
        6.0,
        0.27 * len(top_candidates) + 2.0,
    )

    figure, axis = plt.subplots(
        figsize=(
            8.5,
            figure_height,
        )
    )

    image = axis.imshow(
        evidence_matrix,
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    axis.set_yticks(np.arange(len(top_candidates)))

    axis.set_yticklabels(
        top_candidates["gene_symbol"],
        fontsize=7.5,
    )

    axis.set_xticks(np.arange(evidence_matrix.shape[1]))

    axis.set_xticklabels(
        [
            "Subtype marker",
            "Co-expression hub",
            "Interaction hub",
            "Bridge-central",
        ],
        rotation=25,
        ha="right",
        fontsize=9,
    )

    # Add grid lines so binary evidence is easy to read.
    axis.set_xticks(
        np.arange(
            -0.5,
            evidence_matrix.shape[1],
            1,
        ),
        minor=True,
    )

    axis.set_yticks(
        np.arange(
            -0.5,
            evidence_matrix.shape[0],
            1,
        ),
        minor=True,
    )

    axis.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=0.8,
    )

    axis.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    # Display evidence-layer count beside each row.
    for row_index, row in top_candidates.iterrows():
        evidence_count = int(row["n_evidence_layers"])

        axis.text(
            evidence_matrix.shape[1] - 0.08,
            row_index,
            str(evidence_count),
            va="center",
            ha="right",
            fontsize=6.5,
            color=("white" if evidence_count >= 3 else "black"),
            fontweight="bold",
        )

    axis.set_title(
        "Integrated multi-evidence candidate genes",
        fontweight="bold",
        fontsize=13,
        pad=14,
    )

    axis.set_xlabel(
        "Evidence layer",
        fontsize=10,
    )

    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.035,
        pad=0.03,
        ticks=[
            0,
            1,
        ],
    )

    colorbar.ax.set_yticklabels(
        [
            "Absent",
            "Present",
        ]
    )

    figure.tight_layout()

    _save_figure(
        figure=figure,
        output_dir=output_dir,
        filename=("marker_coexpression_" "integration_heatmap"),
    )


# MAIN FIGURE FUNCTION


def make_all_marker_network_figures(
    networks: dict[str, nx.Graph],
    topology_results: dict[
        str,
        dict[str, object],
    ],
    integrated_results: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Generate all marker-interaction network figures.

    This version supports the corrected gene-level integration table and does
    not require an explicit is_marker column.
    """
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # Figure 1: Pan-subtype network
    # ------------------------------------------------------------------

    if "pan_subtype" in networks and "pan_subtype" in topology_results:
        figure, axis = plt.subplots(
            figsize=(
                11,
                9,
            )
        )

        _draw_marker_network(
            graph=networks["pan_subtype"],
            node_metrics=topology_results["pan_subtype"]["node_metrics"],
            axis=axis,
            title=("Pan-subtype marker " "interaction network"),
            label_count=20,
        )

        legend_handles = _create_subtype_legend(
            [
                f"C{cluster}"
                for cluster in range(
                    1,
                    8,
                )
            ]
        )

        axis.legend(
            handles=legend_handles,
            title="Marker subtype",
            loc="lower center",
            bbox_to_anchor=(
                0.5,
                -0.05,
            ),
            ncol=7,
            frameon=False,
            fontsize=8,
            title_fontsize=9,
        )

        figure.tight_layout()

        _save_figure(
            figure=figure,
            output_dir=output_dir,
            filename=("pan_subtype_marker_" "interaction_network"),
        )

    else:
        print(
            "  Skipping pan-subtype figure: "
            "required network or topology result missing."
        )

    # ------------------------------------------------------------------
    # Figure 2: Individual subtype panels
    # ------------------------------------------------------------------

    figure, axes = plt.subplots(
        2,
        4,
        figsize=(
            17,
            9,
        ),
    )

    flattened_axes = axes.ravel()

    for panel_index, cluster_number in enumerate(
        range(
            1,
            8,
        )
    ):
        network_name = f"C{cluster_number}"

        axis = flattened_axes[panel_index]

        if network_name in networks and network_name in topology_results:
            _draw_marker_network(
                graph=networks[network_name],
                node_metrics=topology_results[network_name]["node_metrics"],
                axis=axis,
                title=network_name,
                label_count=6,
            )
        else:
            axis.text(
                0.5,
                0.5,
                "Missing result",
                ha="center",
                va="center",
            )

            axis.set_title(
                network_name,
                fontweight="bold",
            )

            axis.axis("off")

    flattened_axes[-1].axis("off")

    figure.suptitle(
        "Subtype marker interaction networks",
        fontweight="bold",
        fontsize=15,
        y=0.99,
    )

    figure.tight_layout(
        rect=[
            0,
            0,
            1,
            0.96,
        ]
    )

    _save_figure(
        figure=figure,
        output_dir=output_dir,
        filename=("subtype_marker_" "network_panels"),
    )

    # ------------------------------------------------------------------
    # Figure 3: Family networks
    # ------------------------------------------------------------------

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            16,
            7.5,
        ),
    )

    family_definitions = [
        (
            "C1_C3_family",
            "Upper family: C1/C3",
            [
                "C1",
                "C3",
            ],
        ),
        (
            "C5_C6_C7_family",
            "Lower family: C5/C6/C7",
            [
                "C5",
                "C6",
                "C7",
            ],
        ),
    ]

    for axis, (
        network_name,
        title,
        family_clusters,
    ) in zip(
        axes,
        family_definitions,
    ):
        if network_name in networks and network_name in topology_results:
            _draw_marker_network(
                graph=networks[network_name],
                node_metrics=topology_results[network_name]["node_metrics"],
                axis=axis,
                title=title,
                label_count=14,
            )

            legend_handles = _create_subtype_legend(family_clusters)

            axis.legend(
                handles=legend_handles,
                title="Marker subtype",
                loc="lower center",
                bbox_to_anchor=(
                    0.5,
                    -0.04,
                ),
                ncol=len(family_clusters),
                frameon=False,
                fontsize=8,
                title_fontsize=9,
            )

        else:
            axis.text(
                0.5,
                0.5,
                "Missing result",
                ha="center",
                va="center",
            )

            axis.set_title(
                title,
                fontweight="bold",
            )

            axis.axis("off")

    figure.tight_layout()

    _save_figure(
        figure=figure,
        output_dir=output_dir,
        filename=("family_marker_" "interaction_networks"),
    )

    # ------------------------------------------------------------------
    # Figure 4: Corrected integration heatmap
    # ------------------------------------------------------------------

    _make_integration_heatmap(
        integrated_results=(integrated_results),
        output_dir=output_dir,
    )

    print(f"  Marker-network figures saved to: " f"{output_dir}")
