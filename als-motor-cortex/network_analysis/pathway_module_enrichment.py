from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from pathway_module_utils import (
    MULTI_EVIDENCE_GENES,
    benjamini_hochberg,
    interaction_network_is_compatible,
    module_is_compatible,
    normalize_gene_symbol,
)


# PATHWAY-NAME MATCHING


def _canonicalize_pathway_name(value: object) -> str:
    """
    Convert pathway labels from the summary table and Reactome GMT file
    into a comparable canonical representation.

    This handles common differences such as:
        - leading Reactome identifiers, e.g. R-HSA-399719
        - leading numeric identifiers
        - underscores versus spaces
        - punctuation differences
        - ampersands versus "and"
        - repeated whitespace
        - capitalization differences
    """
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return ""

    text = text.replace("_", " ")

    # Remove a leading Reactome stable identifier.
    # Examples:
    #   R-HSA-399719 Activation of AMPA receptors
    #   R-HSA-399719: Activation of AMPA receptors
    #   R-HSA-399719_Activation of AMPA receptors
    text = re.sub(
        r"^\s*R-[A-Z]{3}-\d+\s*[:|_\-]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Remove a leading numeric identifier followed by punctuation.
    text = re.sub(
        r"^\s*\d+\s*[:|_\-]\s*",
        "",
        text,
    )

    text = text.replace("&", " and ")

    # Normalize punctuation to spaces.
    text = re.sub(
        r"[^A-Za-z0-9]+",
        " ",
        text,
    )

    text = (
        re.sub(
            r"\s+",
            " ",
            text,
        )
        .strip()
        .lower()
    )

    return text


def _tokenize_pathway_name(value: object) -> Set[str]:
    """
    Return informative tokens for a pathway name.

    Very common short words are excluded so that pathway matching is driven
    by biologically informative terms.
    """
    canonical = _canonicalize_pathway_name(value)

    if not canonical:
        return set()

    stopwords = {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "with",
    }

    return {token for token in canonical.split() if token not in stopwords}


def _pathway_name_similarity(
    first: str,
    second: str,
) -> float:
    """
    Calculate a conservative pathway-name similarity score.

    The score combines:
        - exact canonical equality
        - substring agreement
        - token-level Jaccard overlap
        - character-level SequenceMatcher similarity
    """
    first_canonical = _canonicalize_pathway_name(first)
    second_canonical = _canonicalize_pathway_name(second)

    if not first_canonical or not second_canonical:
        return 0.0

    if first_canonical == second_canonical:
        return 1.0

    if first_canonical in second_canonical or second_canonical in first_canonical:
        shorter_length = min(
            len(first_canonical),
            len(second_canonical),
        )

        longer_length = max(
            len(first_canonical),
            len(second_canonical),
        )

        if longer_length == 0:
            return 0.0

        return 0.90 + (0.10 * shorter_length / longer_length)

    first_tokens = _tokenize_pathway_name(first)
    second_tokens = _tokenize_pathway_name(second)

    token_union = first_tokens | second_tokens

    if token_union:
        token_jaccard = len(first_tokens & second_tokens) / len(token_union)
    else:
        token_jaccard = 0.0

    sequence_similarity = SequenceMatcher(
        None,
        first_canonical,
        second_canonical,
    ).ratio()

    # Give slightly more weight to informative token overlap.
    return 0.60 * token_jaccard + 0.40 * sequence_similarity


def _build_canonical_gmt_lookup(
    reactome_gene_sets: Dict[str, Set[str]],
) -> Dict[str, List[str]]:
    """
    Map canonical pathway names to one or more original GMT labels.
    """
    lookup: Dict[str, List[str]] = {}

    for pathway_name in reactome_gene_sets:
        canonical = _canonicalize_pathway_name(pathway_name)

        if not canonical:
            continue

        lookup.setdefault(
            canonical,
            [],
        ).append(pathway_name)

    return lookup


def _match_pathway_to_gmt(
    pathway: str,
    reactome_gene_sets: Dict[str, Set[str]],
    canonical_lookup: Dict[str, List[str]],
    minimum_similarity: float = 0.82,
) -> Tuple[str, Set[str], str, float]:
    """
    Match one pathway-summary label to the Reactome GMT collection.

    Returns
    -------
    matched_name
        Original GMT pathway label, or semicolon-separated labels when
        multiple GMT entries share the same canonical name.

    genes
        Union of matched pathway genes.

    matching_method
        One of:
            exact
            case_insensitive_exact
            canonical_exact
            fuzzy
            unmatched

    similarity
        Name-similarity score from zero to one.
    """
    pathway = str(pathway).strip()

    if pathway in reactome_gene_sets:
        return (
            pathway,
            set(reactome_gene_sets[pathway]),
            "exact",
            1.0,
        )

    lower_lookup = {str(gmt_name).lower(): gmt_name for gmt_name in reactome_gene_sets}

    lower_match = lower_lookup.get(pathway.lower())

    if lower_match is not None:
        return (
            lower_match,
            set(reactome_gene_sets[lower_match]),
            "case_insensitive_exact",
            1.0,
        )

    canonical_query = _canonicalize_pathway_name(pathway)

    canonical_matches = canonical_lookup.get(
        canonical_query,
        [],
    )

    if canonical_matches:
        combined_genes: Set[str] = set()

        for matched_name in canonical_matches:
            combined_genes.update(reactome_gene_sets[matched_name])

        return (
            ";".join(canonical_matches),
            combined_genes,
            "canonical_exact",
            1.0,
        )

    best_name = ""
    best_score = 0.0

    for gmt_name in reactome_gene_sets:
        score = _pathway_name_similarity(
            pathway,
            gmt_name,
        )

        if score > best_score:
            best_name = gmt_name
            best_score = score

    if best_name and best_score >= minimum_similarity:
        return (
            best_name,
            set(reactome_gene_sets[best_name]),
            "fuzzy",
            float(best_score),
        )

    return (
        "",
        set(),
        "unmatched",
        float(best_score),
    )


def _pathway_gene_sets_for_selected(
    selected_pathways: pd.DataFrame,
    reactome_gene_sets: Dict[str, Set[str]],
    minimum_name_similarity: float = 0.82,
) -> Tuple[Dict[str, Set[str]], pd.DataFrame,]:
    """
    Match each selected pathway to the Reactome GMT collection.
    """
    matched_gene_sets: Dict[
        str,
        Set[str],
    ] = {}

    rows: List[Dict[str, object]] = []

    canonical_lookup = _build_canonical_gmt_lookup(reactome_gene_sets)

    selected_names = sorted(
        selected_pathways["pathway"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda series: series != ""]
        .unique()
    )

    for pathway in selected_names:
        (
            matched_name,
            genes,
            matching_method,
            similarity,
        ) = _match_pathway_to_gmt(
            pathway=pathway,
            reactome_gene_sets=(reactome_gene_sets),
            canonical_lookup=(canonical_lookup),
            minimum_similarity=(minimum_name_similarity),
        )

        cleaned_genes = {normalize_gene_symbol(gene) for gene in genes}

        cleaned_genes.discard("")

        matched = bool(matched_name and cleaned_genes)

        if matched:
            matched_gene_sets[pathway] = cleaned_genes

        rows.append(
            {
                "pathway": pathway,
                "canonical_pathway_name": (_canonicalize_pathway_name(pathway)),
                "matched_gmt_pathway": (matched_name),
                "matched_gmt_canonical_name": (
                    _canonicalize_pathway_name(matched_name) if matched_name else ""
                ),
                "matching_method": (matching_method),
                "name_similarity": float(similarity),
                "matched": matched,
                "n_pathway_genes": len(cleaned_genes),
            }
        )

    mapping = pd.DataFrame(rows)

    return (
        matched_gene_sets,
        mapping,
    )


# STRUCTURE GENE SETS


def _structure_gene_sets(
    membership: pd.DataFrame,
) -> Dict[str, Set[str]]:
    """
    Convert a long-form structure-membership table into gene sets.
    """
    required_columns = {
        "structure_id",
        "gene_symbol",
    }

    missing_columns = required_columns - set(membership.columns)

    if missing_columns:
        raise ValueError(
            "Membership table is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    result: Dict[
        str,
        Set[str],
    ] = {}

    for structure_id, subset in membership.groupby("structure_id"):
        genes = {normalize_gene_symbol(gene) for gene in subset["gene_symbol"]}

        genes.discard("")

        if genes:
            result[str(structure_id)] = genes

    return result


# OVERLAP AND ENRICHMENT


def _calculate_single_overlap(
    pathway_genes: Set[str],
    structure_genes: Set[str],
    background: Set[str],
) -> Dict[str, object]:
    """
    Calculate a one-sided hypergeometric overlap test.
    """
    pathway_background = pathway_genes & background

    structure_background = structure_genes & background

    overlap = pathway_background & structure_background

    background_size = len(background)

    pathway_size = len(pathway_background)

    structure_size = len(structure_background)

    overlap_size = len(overlap)

    if background_size == 0 or pathway_size == 0 or structure_size == 0:
        return {
            "background_size": (background_size),
            "pathway_size_in_background": (pathway_size),
            "structure_size_in_background": (structure_size),
            "overlap_size": (overlap_size),
            "expected_overlap": 0.0,
            "p_value": 1.0,
            "fold_enrichment": 0.0,
            "overlap_genes": ";".join(sorted(overlap)),
        }

    expected_overlap = pathway_size * structure_size / background_size

    p_value = float(
        hypergeom.sf(
            overlap_size - 1,
            background_size,
            pathway_size,
            structure_size,
        )
    )

    if expected_overlap > 0:
        fold_enrichment = overlap_size / expected_overlap
    else:
        fold_enrichment = 0.0

    return {
        "background_size": (background_size),
        "pathway_size_in_background": (pathway_size),
        "structure_size_in_background": (structure_size),
        "overlap_size": (overlap_size),
        "expected_overlap": float(expected_overlap),
        "p_value": p_value,
        "fold_enrichment": float(fold_enrichment),
        "overlap_genes": ";".join(sorted(overlap)),
    }


def _empty_enrichment_table() -> pd.DataFrame:
    """
    Return an empty enrichment table with the complete expected schema.
    """
    columns = [
        "cluster",
        "cluster_label",
        "pathway",
        "pathway_rank",
        "pathway_specificity_score",
        "pathway_cluster_mean",
        "structure_type",
        "network_name",
        "structure_id",
        "module_id",
        "background_size",
        "pathway_size_in_background",
        "structure_size_in_background",
        "overlap_size",
        "expected_overlap",
        "p_value",
        "fold_enrichment",
        "overlap_genes",
        "fdr",
        "minus_log10_fdr",
        "passes_thresholds",
    ]

    return pd.DataFrame(columns=columns)


def calculate_pathway_structure_enrichment(
    selected_pathways: pd.DataFrame,
    reactome_gene_sets: Dict[str, Set[str]],
    membership: pd.DataFrame,
    structure_type: str,
    minimum_overlap: int = 2,
    minimum_fold_enrichment: float = 1.0,
    fdr_threshold: float = 0.10,
    minimum_name_similarity: float = 0.82,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,]:
    """
    Test selected pathways for enrichment in co-expression modules or
    marker-interaction communities.

    Parameters
    ----------
    selected_pathways
        Selected subtype-specific pathways.

    reactome_gene_sets
        Mapping from Reactome pathway name to gene symbols.

    membership
        Long-form network membership table.

    structure_type
        Either:
            coexpression_module
            interaction_community

    minimum_overlap
        Minimum number of overlapping genes required for a reported
        significant link.

    minimum_fold_enrichment
        Minimum observed-to-expected overlap ratio.

    fdr_threshold
        Benjamini-Hochberg threshold.

    minimum_name_similarity
        Minimum fuzzy name-similarity score for Reactome matching.
    """
    valid_structure_types = {
        "coexpression_module",
        "interaction_community",
    }

    if structure_type not in valid_structure_types:
        raise ValueError(
            "structure_type must be one of "
            f"{sorted(valid_structure_types)}; "
            f"received {structure_type!r}."
        )

    if selected_pathways.empty:
        raise ValueError(
            "selected_pathways is empty. No enrichment tests " "can be performed."
        )

    (
        pathway_gene_sets,
        pathway_mapping,
    ) = _pathway_gene_sets_for_selected(
        selected_pathways=(selected_pathways),
        reactome_gene_sets=(reactome_gene_sets),
        minimum_name_similarity=(minimum_name_similarity),
    )

    if not pathway_gene_sets:
        unmatched_names = (
            pathway_mapping.loc[
                ~pathway_mapping["matched"].astype(bool),
                "pathway",
            ]
            .astype(str)
            .tolist()
        )

        diagnostic_lines = []

        for _, row in pathway_mapping.iterrows():
            diagnostic_lines.append(
                f"{row['pathway']} "
                f"(best similarity="
                f"{row['name_similarity']:.3f})"
            )

        raise ValueError(
            "None of the selected pathways matched the Reactome "
            "GMT file. No pathway-to-structure tests can be "
            "performed.\n"
            "Unmatched pathways:\n  - "
            + "\n  - ".join(unmatched_names)
            + "\nMatching diagnostics:\n  - "
            + "\n  - ".join(diagnostic_lines)
        )

    structure_gene_sets = _structure_gene_sets(membership)

    if not structure_gene_sets:
        raise ValueError(
            "No usable structure gene sets could be created from "
            "the membership table."
        )

    all_structure_genes: Set[str] = set()

    for genes in structure_gene_sets.values():
        all_structure_genes.update(genes)

    all_reactome_genes: Set[str] = set()

    for genes in reactome_gene_sets.values():
        all_reactome_genes.update(
            {
                normalize_gene_symbol(gene)
                for gene in genes
                if normalize_gene_symbol(gene)
            }
        )

    # The test universe is composed of genes that:
    #   1. occur in the loaded network structures, and
    #   2. are represented somewhere in the Reactome GMT.
    #
    # This avoids restricting the background to only the five selected
    # representative pathways.
    background = all_structure_genes & all_reactome_genes

    if not background:
        raise ValueError(
            "The Reactome GMT genes and network-membership genes "
            "have no overlap. Check whether one source uses Ensembl "
            "IDs while the other uses gene symbols."
        )

    required_metadata_columns = {
        "structure_id",
        "network_name",
        "module_id",
    }

    missing_metadata_columns = required_metadata_columns - set(membership.columns)

    if missing_metadata_columns:
        raise ValueError(
            "Membership table is missing required metadata "
            "columns: " + ", ".join(sorted(missing_metadata_columns))
        )

    metadata = (
        membership[
            [
                "structure_id",
                "network_name",
                "module_id",
            ]
        ]
        .drop_duplicates("structure_id")
        .copy()
    )

    duplicate_metadata = metadata["structure_id"].duplicated(keep=False)

    if duplicate_metadata.any():
        problematic_ids = (
            metadata.loc[
                duplicate_metadata,
                "structure_id",
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            "Multiple metadata rows were found for one or more "
            "structure IDs: " + ", ".join(problematic_ids[:20])
        )

    metadata = metadata.set_index("structure_id")

    rows: List[Dict[str, object]] = []

    for _, pathway_row in selected_pathways.iterrows():
        pathway = str(pathway_row["pathway"])

        if pathway not in pathway_gene_sets:
            continue

        cluster = int(pathway_row["cluster"])

        pathway_genes = pathway_gene_sets[pathway]

        for (
            structure_id,
            structure_genes,
        ) in structure_gene_sets.items():
            if structure_id not in metadata.index:
                continue

            network_name = str(
                metadata.loc[
                    structure_id,
                    "network_name",
                ]
            )

            if structure_type == "coexpression_module":
                compatible = module_is_compatible(
                    cluster,
                    network_name,
                )
            else:
                compatible = interaction_network_is_compatible(
                    cluster,
                    network_name,
                )

            if not compatible:
                continue

            overlap_result = _calculate_single_overlap(
                pathway_genes=(pathway_genes),
                structure_genes=(structure_genes),
                background=background,
            )

            rows.append(
                {
                    "cluster": cluster,
                    "cluster_label": (pathway_row["cluster_label"]),
                    "pathway": pathway,
                    "pathway_rank": int(pathway_row["pathway_rank"]),
                    "pathway_specificity_score": float(
                        pathway_row["specificity_score"]
                    ),
                    "pathway_cluster_mean": float(pathway_row["cluster_mean"]),
                    "structure_type": (structure_type),
                    "network_name": (network_name),
                    "structure_id": (structure_id),
                    "module_id": str(
                        metadata.loc[
                            structure_id,
                            "module_id",
                        ]
                    ),
                    **overlap_result,
                }
            )

    if not rows:
        empty = _empty_enrichment_table()

        return (
            empty,
            empty.copy(),
            pathway_mapping,
        )

    results = pd.DataFrame(rows)

    results["p_value"] = pd.to_numeric(
        results["p_value"],
        errors="coerce",
    ).fillna(1.0)

    results["fdr"] = benjamini_hochberg(results["p_value"].to_numpy(dtype=float))

    results["minus_log10_fdr"] = -np.log10(results["fdr"].clip(lower=1e-300))

    results["passes_thresholds"] = (
        (results["fdr"] <= float(fdr_threshold))
        & (results["overlap_size"] >= int(minimum_overlap))
        & (results["fold_enrichment"] >= float(minimum_fold_enrichment))
    )

    results = results.sort_values(
        [
            "passes_thresholds",
            "fdr",
            "fold_enrichment",
            "overlap_size",
            "pathway",
            "structure_id",
        ],
        ascending=[
            False,
            True,
            False,
            False,
            True,
            True,
        ],
    ).reset_index(drop=True)

    significant = results.loc[results["passes_thresholds"]].copy()

    significant = significant.reset_index(drop=True)

    return (
        results,
        significant,
        pathway_mapping,
    )


# INTEGRATED RESULTS


def combine_significant_links(
    significant_coexpression: pd.DataFrame,
    significant_interaction: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine significant pathway-to-co-expression and
    pathway-to-interaction-community links.
    """
    frames = [
        dataframe.copy()
        for dataframe in (
            significant_coexpression,
            significant_interaction,
        )
        if dataframe is not None and not dataframe.empty
    ]

    if not frames:
        return _empty_enrichment_table().assign(edge_weight=pd.Series(dtype=float))

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    combined["edge_weight"] = combined["minus_log10_fdr"] * np.log2(
        combined["fold_enrichment"].clip(lower=1.0) + 1.0
    )

    combined = combined.sort_values(
        [
            "cluster",
            "edge_weight",
            "overlap_size",
            "fdr",
        ],
        ascending=[
            True,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    return combined


def _candidate_gene_set(
    multi_evidence_candidates: pd.DataFrame,
) -> Set[str]:
    candidate_genes: Set[str] = {
        normalize_gene_symbol(gene) for gene in MULTI_EVIDENCE_GENES
    }

    candidate_genes.discard("")

    if (
        multi_evidence_candidates is None
        or multi_evidence_candidates.empty
        or "gene_symbol" not in multi_evidence_candidates.columns
    ):
        return candidate_genes

    for gene in multi_evidence_candidates["gene_symbol"]:
        normalized = normalize_gene_symbol(gene)

        if normalized:
            candidate_genes.add(normalized)

    return candidate_genes


def _interaction_hub_gene_set(
    interaction_membership: pd.DataFrame,
    top_n_per_structure: int = 10,
) -> Set[str]:
    """
    Identify representative interaction-community hubs using the highest
    available topology score.
    """
    interaction_hubs: Set[str] = set()

    if (
        interaction_membership is None
        or interaction_membership.empty
        or "gene_symbol" not in interaction_membership.columns
        or "structure_id" not in interaction_membership.columns
    ):
        return interaction_hubs

    score_candidates = [
        "topology_score",
        "combined_topology_score",
        "weighted_degree",
        "degree",
    ]

    score_column = next(
        (
            column
            for column in score_candidates
            if column in interaction_membership.columns
        ),
        "",
    )

    if not score_column:
        return interaction_hubs

    working = interaction_membership.copy()

    working[score_column] = pd.to_numeric(
        working[score_column],
        errors="coerce",
    ).fillna(0.0)

    for _, subset in working.groupby("structure_id"):
        top_subset = subset.sort_values(
            score_column,
            ascending=False,
        ).head(top_n_per_structure)

        for gene in top_subset["gene_symbol"]:
            normalized = normalize_gene_symbol(gene)

            if normalized:
                interaction_hubs.add(normalized)

    return interaction_hubs


def _coexpression_hub_gene_set(
    coexpression_membership: pd.DataFrame,
    top_n_per_structure: int = 10,
) -> Set[str]:
    """
    Identify representative co-expression hubs when a hub-score column
    is available in the module-membership table.

    If no score column is present, no genes are labeled as co-expression
    hubs here. They may still be represented through the previously
    integrated multi-evidence candidate table.
    """
    coexpression_hubs: Set[str] = set()

    if (
        coexpression_membership is None
        or coexpression_membership.empty
        or "gene_symbol" not in coexpression_membership.columns
        or "structure_id" not in coexpression_membership.columns
    ):
        return coexpression_hubs

    score_candidates = [
        "hub_score",
        "within_module_degree",
        "weighted_degree",
        "degree",
        "module_membership_score",
        "kME",
    ]

    score_column = next(
        (
            column
            for column in score_candidates
            if column in coexpression_membership.columns
        ),
        "",
    )

    if not score_column:
        return coexpression_hubs

    working = coexpression_membership.copy()

    working[score_column] = pd.to_numeric(
        working[score_column],
        errors="coerce",
    ).fillna(0.0)

    for _, subset in working.groupby("structure_id"):
        top_subset = subset.sort_values(
            score_column,
            ascending=False,
        ).head(top_n_per_structure)

        for gene in top_subset["gene_symbol"]:
            normalized = normalize_gene_symbol(gene)

            if normalized:
                coexpression_hubs.add(normalized)

    return coexpression_hubs


def build_supporting_gene_table(
    significant_links: pd.DataFrame,
    coexpression_membership: pd.DataFrame,
    interaction_membership: pd.DataFrame,
    multi_evidence_candidates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Expand significant pathway-to-structure links into individual
    supporting-gene rows.
    """
    output_columns = [
        "cluster",
        "cluster_label",
        "pathway",
        "structure_type",
        "network_name",
        "structure_id",
        "gene_symbol",
        "is_multi_evidence_candidate",
        "is_interaction_community_hub",
        "is_coexpression_hub",
        "support_priority",
        "fdr",
        "fold_enrichment",
        "overlap_size",
    ]

    if significant_links is None or significant_links.empty:
        return pd.DataFrame(columns=output_columns)

    candidate_genes = _candidate_gene_set(multi_evidence_candidates)

    interaction_hubs = _interaction_hub_gene_set(interaction_membership)

    coexpression_hubs = _coexpression_hub_gene_set(coexpression_membership)

    rows: List[Dict[str, object]] = []

    for _, link in significant_links.iterrows():
        overlap_value = link.get(
            "overlap_genes",
            "",
        )

        if pd.isna(overlap_value):
            overlap_value = ""

        overlap_genes = {
            normalize_gene_symbol(gene) for gene in str(overlap_value).split(";")
        }

        overlap_genes.discard("")

        for gene in sorted(overlap_genes):
            is_candidate = gene in candidate_genes

            is_interaction_hub = gene in interaction_hubs

            is_coexpression_hub = gene in coexpression_hubs

            support_priority = (
                3 * int(is_candidate)
                + 1 * int(is_interaction_hub)
                + 1 * int(is_coexpression_hub)
            )

            rows.append(
                {
                    "cluster": int(link["cluster"]),
                    "cluster_label": (link["cluster_label"]),
                    "pathway": (link["pathway"]),
                    "structure_type": (link["structure_type"]),
                    "network_name": (link["network_name"]),
                    "structure_id": (link["structure_id"]),
                    "gene_symbol": gene,
                    "is_multi_evidence_candidate": (is_candidate),
                    "is_interaction_community_hub": (is_interaction_hub),
                    "is_coexpression_hub": (is_coexpression_hub),
                    "support_priority": (support_priority),
                    "fdr": float(link["fdr"]),
                    "fold_enrichment": float(link["fold_enrichment"]),
                    "overlap_size": int(link["overlap_size"]),
                }
            )

    if not rows:
        return pd.DataFrame(columns=output_columns)

    supporting_genes = pd.DataFrame(rows)

    supporting_genes = (
        supporting_genes.drop_duplicates(
            [
                "cluster",
                "pathway",
                "structure_id",
                "gene_symbol",
            ]
        )
        .sort_values(
            [
                "support_priority",
                "fdr",
                "fold_enrichment",
                "overlap_size",
                "gene_symbol",
            ],
            ascending=[
                False,
                True,
                False,
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )

    return supporting_genes
