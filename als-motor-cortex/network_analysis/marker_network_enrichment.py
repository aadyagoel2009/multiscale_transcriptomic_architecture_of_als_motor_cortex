from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.stats import hypergeom

from marker_interaction_utils import (
    benjamini_hochberg,
    normalize_gene_symbol,
)


def load_reactome_gene_sets(
    reactome_gmt_path: Path,
) -> dict[str, set[str]]:
    """
    Load Reactome pathways from a GMT file.
    """
    reactome_gmt_path = Path(reactome_gmt_path)

    if not reactome_gmt_path.exists():
        raise FileNotFoundError("Reactome GMT file not found:\n" f"{reactome_gmt_path}")

    reactome_gene_sets: dict[
        str,
        set[str],
    ] = {}

    with reactome_gmt_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            fields = line.rstrip("\n").split("\t")

            if len(fields) < 3:
                continue

            pathway_name = str(fields[0]).strip()

            if not pathway_name:
                pathway_name = f"unnamed_pathway_{line_number}"

            pathway_genes = {normalize_gene_symbol(gene) for gene in fields[2:]}

            pathway_genes.discard("")

            if pathway_genes:
                reactome_gene_sets[pathway_name] = pathway_genes

    if not reactome_gene_sets:
        raise ValueError("No valid pathways were loaded from:\n" f"{reactome_gmt_path}")

    return reactome_gene_sets


def build_reactome_background(
    expressed_genes: set[str],
    reactome_gene_sets: dict[str, set[str]],
) -> set[str]:
    """
    Construct the enrichment universe from genes that were expressed,
    mapped to symbols, and annotated in Reactome.
    """
    normalized_expressed_genes = {
        normalize_gene_symbol(gene) for gene in expressed_genes
    }

    normalized_expressed_genes.discard("")

    reactome_annotated_genes: set[str] = set()

    for pathway_genes in reactome_gene_sets.values():
        reactome_annotated_genes.update(pathway_genes)

    background = normalized_expressed_genes & reactome_annotated_genes

    if not background:
        raise ValueError(
            "No genes remain after intersecting the expressed-gene "
            "background with Reactome-annotated genes."
        )

    return background


def run_overrepresentation_analysis(
    query_genes: set[str],
    background_genes: set[str],
    reactome_gene_sets: dict[str, set[str]],
    min_overlap: int = 3,
) -> pd.DataFrame:
    """
    Run a one-sided hypergeometric overrepresentation test.
    """
    normalized_query = {normalize_gene_symbol(gene) for gene in query_genes}

    normalized_query.discard("")

    query = normalized_query & background_genes

    background_size = len(background_genes)

    query_size = len(query)

    output_columns = [
        "pathway",
        "n_overlap",
        "overlap_genes",
        "pathway_size_in_background",
        "query_size",
        "background_size",
        "gene_ratio",
        "background_ratio",
        "fold_enrichment",
        "p_value",
        "fdr",
    ]

    if background_size == 0 or query_size == 0:
        return pd.DataFrame(columns=output_columns)

    rows: list[dict[str, object]] = []

    for pathway_name, pathway_genes in reactome_gene_sets.items():
        pathway_in_background = pathway_genes & background_genes

        pathway_size = len(pathway_in_background)

        if pathway_size == 0:
            continue

        overlap = query & pathway_in_background

        overlap_size = len(overlap)

        if overlap_size < min_overlap:
            continue

        p_value = hypergeom.sf(
            overlap_size - 1,
            background_size,
            pathway_size,
            query_size,
        )

        gene_ratio = overlap_size / query_size

        background_ratio = pathway_size / background_size

        fold_enrichment = (
            gene_ratio / background_ratio if background_ratio > 0 else float("nan")
        )

        rows.append(
            {
                "pathway": pathway_name,
                "n_overlap": overlap_size,
                "overlap_genes": ",".join(sorted(overlap)),
                "pathway_size_in_background": (pathway_size),
                "query_size": query_size,
                "background_size": (background_size),
                "gene_ratio": gene_ratio,
                "background_ratio": (background_ratio),
                "fold_enrichment": (fold_enrichment),
                "p_value": float(p_value),
            }
        )

    if not rows:
        return pd.DataFrame(columns=output_columns)

    enrichment = pd.DataFrame(rows)

    enrichment["fdr"] = benjamini_hochberg(enrichment["p_value"].to_numpy(dtype=float))

    enrichment = enrichment.sort_values(
        [
            "fdr",
            "fold_enrichment",
            "n_overlap",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    ).reset_index(drop=True)

    return enrichment


def enrich_marker_network(
    network_name: str,
    node_metrics: pd.DataFrame,
    reactome_gene_sets: dict[str, set[str]],
    background_genes: set[str],
    output_dir: Path,
    min_overlap: int = 3,
) -> list[pd.DataFrame]:
    """
    Run enrichment for the complete connected network and each community.
    """
    network_output_dir = Path(output_dir) / network_name

    network_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    required_columns = {
        "gene_symbol",
        "degree",
        "community",
    }

    missing_columns = required_columns - set(node_metrics.columns)

    if missing_columns:
        raise ValueError(
            f"{network_name} node metrics are missing: " f"{sorted(missing_columns)}"
        )

    metrics = node_metrics.copy()

    metrics["gene_symbol"] = metrics["gene_symbol"].map(normalize_gene_symbol)

    metrics["degree"] = pd.to_numeric(
        metrics["degree"],
        errors="coerce",
    ).fillna(0)

    metrics["community"] = (
        pd.to_numeric(
            metrics["community"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    connected_metrics = metrics[metrics["degree"] > 0].copy()

    result_tables: list[pd.DataFrame] = []

    # --------------------------------------------------------------
    # Full network
    # --------------------------------------------------------------

    full_network_enrichment = run_overrepresentation_analysis(
        query_genes=set(connected_metrics["gene_symbol"].astype(str)),
        background_genes=background_genes,
        reactome_gene_sets=(reactome_gene_sets),
        min_overlap=min_overlap,
    )

    if not full_network_enrichment.empty:
        full_network_enrichment.insert(
            0,
            "network_name",
            network_name,
        )

        full_network_enrichment.insert(
            1,
            "community",
            "full_network",
        )

        result_tables.append(full_network_enrichment)

    full_network_enrichment.to_csv(
        network_output_dir / "full_network_enrichment.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Communities
    # --------------------------------------------------------------

    for community_id, community_table in connected_metrics.groupby("community"):
        community_id = int(community_id)

        if community_id <= 0:
            continue

        community_enrichment = run_overrepresentation_analysis(
            query_genes=set(community_table["gene_symbol"].astype(str)),
            background_genes=(background_genes),
            reactome_gene_sets=(reactome_gene_sets),
            min_overlap=min_overlap,
        )

        if community_enrichment.empty:
            continue

        community_enrichment.insert(
            0,
            "network_name",
            network_name,
        )

        community_enrichment.insert(
            1,
            "community",
            community_id,
        )

        community_enrichment.to_csv(
            network_output_dir / (f"community_{community_id}" "_enrichment.csv"),
            index=False,
        )

        result_tables.append(community_enrichment)

    return result_tables


def enrich_all_marker_networks(
    topology_results: dict[
        str,
        dict[str, object],
    ],
    output_dir: Path,
    background_genes: set[str],
    reactome_gmt_path: Path,
    min_overlap: int = 3,
) -> pd.DataFrame:
    """
    Run corrected Reactome enrichment for every network.
    """
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    reactome_gene_sets = load_reactome_gene_sets(reactome_gmt_path)

    corrected_background = build_reactome_background(
        expressed_genes=background_genes,
        reactome_gene_sets=(reactome_gene_sets),
    )

    print("  Corrected Reactome background size: " f"{len(corrected_background)} genes")

    pd.DataFrame({"gene_symbol": sorted(corrected_background)}).to_csv(
        output_dir / "reactome_background_genes.csv",
        index=False,
    )

    combined_tables: list[pd.DataFrame] = []

    for network_name, network_result in topology_results.items():
        print(f"  Enriching {network_name}...")

        node_metrics = network_result["node_metrics"]

        network_tables = enrich_marker_network(
            network_name=network_name,
            node_metrics=node_metrics,
            reactome_gene_sets=(reactome_gene_sets),
            background_genes=(corrected_background),
            output_dir=output_dir,
            min_overlap=min_overlap,
        )

        combined_tables.extend(network_tables)

    if combined_tables:
        combined_results = pd.concat(
            combined_tables,
            ignore_index=True,
        )

        combined_results = combined_results.sort_values(
            [
                "network_name",
                "community",
                "fdr",
                "fold_enrichment",
            ],
            ascending=[
                True,
                True,
                True,
                False,
            ],
        ).reset_index(drop=True)
    else:
        combined_results = pd.DataFrame()

    combined_results.to_csv(
        output_dir / "combined_module_annotations.csv",
        index=False,
    )

    return combined_results


def load_saved_enrichment_results(
    output_dir: Path,
) -> pd.DataFrame:
    path = Path(output_dir) / "combined_module_annotations.csv"

    if not path.exists():
        raise FileNotFoundError(f"Saved enrichment results not found: {path}")

    return pd.read_csv(path)
