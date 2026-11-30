from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from pathway_module_utils import (
    CLUSTER_LABELS,
    shorten_text,
)


def save_figure(
    figure: plt.Figure,
    output_dir: Path,
    filename: str,
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_dir / f"{filename}.png",
        dpi=400,
        bbox_inches="tight",
    )

    figure.savefig(
        output_dir / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.close(figure)


def make_pathway_specificity_heatmap(
    selected_pathways: pd.DataFrame,
    output_dir: Path,
) -> None:
    if selected_pathways.empty:
        return

    ordered = selected_pathways.sort_values(
        [
            "cluster",
            "pathway_rank",
        ]
    )

    pathways = ordered["pathway"].drop_duplicates().tolist()

    clusters = list(CLUSTER_LABELS)

    matrix = np.full(
        (
            len(pathways),
            len(clusters),
        ),
        np.nan,
    )

    pathway_index = {pathway: index for index, pathway in enumerate(pathways)}

    cluster_index = {cluster: index for index, cluster in enumerate(clusters)}

    for _, row in ordered.iterrows():
        matrix[
            pathway_index[row["pathway"]],
            cluster_index[int(row["cluster"])],
        ] = row["specificity_score"]

    figure_height = max(
        6,
        0.35 * len(pathways),
    )

    figure, axis = plt.subplots(
        figsize=(
            9,
            figure_height,
        )
    )

    image = axis.imshow(
        matrix,
        aspect="auto",
        cmap="coolwarm",
    )

    axis.set_xticks(np.arange(len(clusters)))

    axis.set_xticklabels([CLUSTER_LABELS[cluster] for cluster in clusters])

    axis.set_yticks(np.arange(len(pathways)))

    axis.set_yticklabels(
        [
            shorten_text(
                pathway,
                62,
            )
            for pathway in pathways
        ],
        fontsize=7,
    )

    axis.set_xlabel("Subtype")

    axis.set_title(
        "Subtype specificity of selected pathway programs",
        fontweight="bold",
    )

    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.035,
        pad=0.02,
    )

    colorbar.set_label("Mean pathway score minus other-subtype mean")

    figure.tight_layout()

    save_figure(
        figure,
        output_dir,
        "pathway_specificity_heatmap",
    )


def make_pathway_structure_heatmap(
    significant_links: pd.DataFrame,
    output_dir: Path,
    maximum_pathways: int = 30,
    maximum_structures: int = 30,
) -> None:
    if significant_links.empty:
        return

    ranked_pathways = (
        significant_links.groupby("pathway")["edge_weight"]
        .max()
        .sort_values(ascending=False)
        .head(maximum_pathways)
        .index.tolist()
    )

    ranked_structures = (
        significant_links.groupby("structure_id")["edge_weight"]
        .max()
        .sort_values(ascending=False)
        .head(maximum_structures)
        .index.tolist()
    )

    subset = significant_links[
        significant_links["pathway"].isin(ranked_pathways)
        & significant_links["structure_id"].isin(ranked_structures)
    ].copy()

    matrix = np.zeros(
        (
            len(ranked_pathways),
            len(ranked_structures),
        ),
        dtype=float,
    )

    pathway_index = {pathway: index for index, pathway in enumerate(ranked_pathways)}

    structure_index = {
        structure: index for index, structure in enumerate(ranked_structures)
    }

    for _, row in subset.iterrows():
        matrix[
            pathway_index[row["pathway"]],
            structure_index[row["structure_id"]],
        ] = max(
            matrix[
                pathway_index[row["pathway"]],
                structure_index[row["structure_id"]],
            ],
            float(row["minus_log10_fdr"]),
        )

    figure, axis = plt.subplots(
        figsize=(
            max(
                11,
                0.38 * len(ranked_structures),
            ),
            max(
                8,
                0.34 * len(ranked_pathways),
            ),
        )
    )

    image = axis.imshow(
        matrix,
        aspect="auto",
        cmap="Blues",
    )

    axis.set_xticks(np.arange(len(ranked_structures)))

    axis.set_xticklabels(
        [
            shorten_text(
                structure,
                38,
            )
            for structure in ranked_structures
        ],
        rotation=65,
        ha="right",
        fontsize=7,
    )

    axis.set_yticks(np.arange(len(ranked_pathways)))

    axis.set_yticklabels(
        [
            shorten_text(
                pathway,
                58,
            )
            for pathway in ranked_pathways
        ],
        fontsize=7,
    )

    axis.set_title(
        "Significant pathway-to-network-structure enrichment",
        fontweight="bold",
    )

    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.025,
        pad=0.02,
    )

    colorbar.set_label(r"$-\log_{10}(\mathrm{FDR})$")

    figure.tight_layout()

    save_figure(
        figure,
        output_dir,
        "pathway_structure_enrichment_heatmap",
    )


def make_integrated_layered_network(
    significant_links: pd.DataFrame,
    supporting_genes: pd.DataFrame,
    output_dir: Path,
    maximum_pathways_per_cluster: int = 4,
    maximum_structures_per_pathway: int = 3,
    maximum_genes_per_link: int = 3,
) -> None:
    if significant_links.empty:
        return

    selected_link_frames: List[pd.DataFrame] = []

    for cluster, cluster_links in significant_links.groupby("cluster"):
        pathway_scores = (
            cluster_links.groupby("pathway")["edge_weight"]
            .max()
            .sort_values(ascending=False)
            .head(maximum_pathways_per_cluster)
        )

        for pathway in pathway_scores.index:
            pathway_links = (
                cluster_links[cluster_links["pathway"] == pathway]
                .sort_values(
                    "edge_weight",
                    ascending=False,
                )
                .head(maximum_structures_per_pathway)
            )

            selected_link_frames.append(pathway_links)

    if not selected_link_frames:
        return

    links = pd.concat(
        selected_link_frames,
        ignore_index=True,
    ).drop_duplicates(
        [
            "cluster",
            "pathway",
            "structure_id",
        ]
    )

    graph = nx.Graph()

    node_types: Dict[str, str] = {}
    node_labels: Dict[str, str] = {}

    for _, row in links.iterrows():
        subtype_node = f"subtype::{row['cluster_label']}"

        pathway_node = f"pathway::{row['cluster_label']}::" f"{row['pathway']}"

        structure_node = f"structure::{row['structure_id']}"

        graph.add_edge(
            subtype_node,
            pathway_node,
            weight=1.0,
        )

        graph.add_edge(
            pathway_node,
            structure_node,
            weight=float(row["edge_weight"]),
        )

        node_types[subtype_node] = "subtype"

        node_types[pathway_node] = "pathway"

        node_types[structure_node] = row["structure_type"]

        node_labels[subtype_node] = row["cluster_label"]

        node_labels[pathway_node] = shorten_text(
            row["pathway"],
            34,
        )

        node_labels[structure_node] = shorten_text(
            row["structure_id"],
            32,
        )

        if supporting_genes.empty:
            continue

        gene_subset = supporting_genes[
            (supporting_genes["cluster"] == row["cluster"])
            & (supporting_genes["pathway"] == row["pathway"])
            & (supporting_genes["structure_id"] == row["structure_id"])
        ].copy()

        gene_subset = gene_subset.sort_values(
            [
                "support_priority",
                "fold_enrichment",
            ],
            ascending=[
                False,
                False,
            ],
        ).head(maximum_genes_per_link)

        for _, gene_row in gene_subset.iterrows():
            gene_node = f"gene::{gene_row['gene_symbol']}"

            graph.add_edge(
                structure_node,
                gene_node,
                weight=1.0,
            )

            node_types[gene_node] = "gene"

            node_labels[gene_node] = gene_row["gene_symbol"]

    if graph.number_of_nodes() == 0:
        return

    layer_x = {
        "subtype": 0.0,
        "pathway": 1.0,
        "coexpression_module": 2.0,
        "interaction_community": 2.0,
        "gene": 3.0,
    }

    grouped_nodes: Dict[str, List[str]] = {}

    for node in graph.nodes:
        grouped_nodes.setdefault(
            node_types[node],
            [],
        ).append(node)

    positions: Dict[str, tuple] = {}

    for node_type, nodes in grouped_nodes.items():
        nodes = sorted(nodes)

        y_values = np.linspace(
            1.0,
            0.0,
            len(nodes),
        )

        for node, y_value in zip(
            nodes,
            y_values,
        ):
            positions[node] = (
                layer_x.get(
                    node_type,
                    2.0,
                ),
                float(y_value),
            )

    figure, axis = plt.subplots(
        figsize=(
            19,
            max(
                10,
                0.25 * graph.number_of_nodes(),
            ),
        )
    )

    node_size_mapping = {
        "subtype": 1500,
        "pathway": 900,
        "coexpression_module": 700,
        "interaction_community": 700,
        "gene": 500,
    }

    node_shape_mapping = {
        "subtype": "s",
        "pathway": "o",
        "coexpression_module": "D",
        "interaction_community": "h",
        "gene": "o",
    }

    for node_type, nodes in grouped_nodes.items():
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=nodes,
            node_size=node_size_mapping.get(
                node_type,
                600,
            ),
            node_shape=node_shape_mapping.get(
                node_type,
                "o",
            ),
            alpha=0.88,
            ax=axis,
        )

    edge_widths = [
        0.6
        + min(
            float(
                attributes.get(
                    "weight",
                    1.0,
                )
            ),
            6.0,
        )
        * 0.3
        for _, _, attributes in graph.edges(data=True)
    ]

    nx.draw_networkx_edges(
        graph,
        positions,
        width=edge_widths,
        alpha=0.28,
        ax=axis,
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        labels=node_labels,
        font_size=7,
        ax=axis,
    )

    axis.text(
        0.0,
        1.05,
        "Subtype",
        ha="center",
        fontweight="bold",
    )

    axis.text(
        1.0,
        1.05,
        "Pathway program",
        ha="center",
        fontweight="bold",
    )

    axis.text(
        2.0,
        1.05,
        "Module / interaction community",
        ha="center",
        fontweight="bold",
    )

    axis.text(
        3.0,
        1.05,
        "Supporting genes",
        ha="center",
        fontweight="bold",
    )

    axis.set_title(
        "Integrated pathway-to-network model of subtype architecture",
        fontweight="bold",
        fontsize=16,
    )

    axis.set_xlim(
        -0.3,
        3.3,
    )

    axis.set_ylim(
        -0.05,
        1.1,
    )

    axis.axis("off")

    figure.tight_layout()

    save_figure(
        figure,
        output_dir,
        "integrated_pathway_module_network",
    )


def make_all_pathway_module_figures(
    selected_pathways: pd.DataFrame,
    significant_links: pd.DataFrame,
    supporting_genes: pd.DataFrame,
    output_dir: Path,
) -> None:
    make_pathway_specificity_heatmap(
        selected_pathways=selected_pathways,
        output_dir=output_dir,
    )

    make_pathway_structure_heatmap(
        significant_links=significant_links,
        output_dir=output_dir,
    )

    make_integrated_layered_network(
        significant_links=significant_links,
        supporting_genes=supporting_genes,
        output_dir=output_dir,
    )
