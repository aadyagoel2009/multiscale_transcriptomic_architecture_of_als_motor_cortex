from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, Set, Tuple

import pandas as pd


# PATH SETUP

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(SCRIPT_DIR),
    )


# IMPORT ANALYSIS HELPERS

from pathway_module_enrichment import (
    build_supporting_gene_table,
    calculate_pathway_structure_enrichment,
    combine_significant_links,
)

from pathway_module_figures import (
    make_all_pathway_module_figures,
)

from pathway_module_loaders import (
    derive_pathway_specificity,
    load_coexpression_modules,
    load_interaction_communities,
    load_multi_evidence_candidates,
    load_reactome_gmt,
)

from pathway_module_utils import normalize_gene_symbol


# CONFIGURATION

RESULTS_ROOT = PROJECT_ROOT / "results_motor_cortex"

MARKER_ANALYSIS_ROOT = RESULTS_ROOT / "marker_interaction_analysis"

REACTOME_GMT_PATH = PROJECT_ROOT / "ReactomePathways.gmt"

PATHWAY_SUMMARY_FILE = (
    RESULTS_ROOT / "pathway_module_inputs" / "all_reactome_pathways_cluster_summary.csv"
)

OUTPUT_ROOT = RESULTS_ROOT / "pathway_module_integration"

TABLE_DIR = OUTPUT_ROOT / "tables"

FIGURE_DIR = OUTPUT_ROOT / "figures"


# Use the full all-Reactome pathway summary created from the GSVA matrix.
TOP_PATHWAYS_PER_CLUSTER = 20

# Final analysis thresholds.
MINIMUM_OVERLAP_GENES = 3
MINIMUM_FOLD_ENRICHMENT = 1.5
FDR_THRESHOLD = 0.05

REQUIRE_POSITIVE_SPECIFICITY = True

# Used only as a fallback if pathway names differ slightly between
# the pathway summary and Reactome GMT.
MINIMUM_PATHWAY_NAME_SIMILARITY = 0.82


# Pathway-selection filters.
# These filters are applied BEFORE choosing the top pathways per subtype.
MIN_REACTOME_GENES_FOR_SELECTION = 10
MAX_REACTOME_GENES_FOR_SELECTION = 500

EXCLUDE_DISEASE_OR_ARTIFACT_TERMS = True

EXCLUDED_PATHWAY_NAME_PATTERNS = [
    r"\bdefective\b",
    r"\bdeficiency\b",
    r"\bdeficiencies\b",
    r"\bdisease\b",
    r"\bdiseases\b",
    r"\bcauses\b",
    r"\bsyndrome\b",
    r"\bcancer\b",
    r"\btumou?r\b",
    r"\bmutant\b",
    r"\bmutants\b",
    r"\bmutation\b",
    r"\bframeshift\b",
    r"\bloss of function\b",
    r"\bgain of function\b",
    r"\bvirus\b",
    r"\bviral\b",
    r"\bvirion\b",
    r"\binfluenza\b",
    r"\bsars\b",
    r"\btoxicity\b",
    r"\btoxin\b",
]


# Final high-confidence multi-evidence genes from marker/co-expression/bridge
# integration. No other genes should be labeled as multi-evidence candidates.
TRUE_MULTI_EVIDENCE_GENES = {
    "PRKACB",
    "RPL3",
    "COX4I1",
    "UBQLN1",
    "G3BP2",
    "HK1",
}


# GENERAL HELPERS


def print_header(
    title: str,
) -> None:
    print()
    print("=" * 88)
    print(title)
    print("=" * 88)


def ensure_output_directories() -> None:
    for directory in (
        OUTPUT_ROOT,
        TABLE_DIR,
        FIGURE_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def save_dataframe(
    dataframe: pd.DataFrame,
    filename: str,
) -> Path:
    path = TABLE_DIR / filename

    dataframe.to_csv(
        path,
        index=False,
    )

    print(f"  Saved {len(dataframe):,} rows: {path}")

    return path


def validate_pathway_summary(
    pathway_summary: pd.DataFrame,
) -> None:
    required_columns = {
        "pathway",
        "cluster",
        "mean",
    }

    missing_columns = required_columns - set(pathway_summary.columns)

    if missing_columns:
        raise ValueError(
            "The full pathway summary is missing required columns: "
            + ", ".join(sorted(missing_columns))
            + "\nRequired columns are: pathway, cluster, mean."
        )

    if pathway_summary.empty:
        raise ValueError("The full pathway summary file is empty.")

    unique_pathways = pathway_summary["pathway"].nunique()

    unique_clusters = pathway_summary["cluster"].nunique()

    if unique_pathways < 50:
        raise ValueError(
            "The pathway summary has too few unique pathways "
            f"({unique_pathways}). This looks like the old representative "
            "pathway file, not the full all-Reactome summary."
        )

    if unique_clusters < 5:
        raise ValueError(
            "The pathway summary has too few clusters "
            f"({unique_clusters}). Expected C1-C7 cluster-level rows."
        )


def pathway_is_excluded_by_name(
    pathway_name: str,
) -> Tuple[bool, str]:
    pathway_text = str(pathway_name).lower()

    if not EXCLUDE_DISEASE_OR_ARTIFACT_TERMS:
        return False, ""

    for pattern in EXCLUDED_PATHWAY_NAME_PATTERNS:
        if re.search(pattern, pathway_text, flags=re.IGNORECASE):
            return True, pattern

    return False, ""


def build_pathway_gene_count_table(
    reactome_gene_sets: Dict[str, Set[str]],
) -> pd.DataFrame:
    rows = []

    for pathway, genes in reactome_gene_sets.items():
        cleaned_genes = {normalize_gene_symbol(gene) for gene in genes}

        cleaned_genes.discard("")

        rows.append(
            {
                "pathway": pathway,
                "reactome_gene_count": len(cleaned_genes),
            }
        )

    return pd.DataFrame(rows)


def filter_pathway_summary_for_selection(
    pathway_summary: pd.DataFrame,
    reactome_gene_sets: Dict[str, Set[str]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter pathway candidates before subtype-specific pathway selection.

    Removes:
      1. very small Reactome terms,
      2. extremely broad Reactome terms,
      3. disease/defect/artifact-heavy terms.

    Returns:
      filtered_summary,
      pathway_filter_summary
    """
    gene_count_table = build_pathway_gene_count_table(reactome_gene_sets)

    pathway_level = (
        pathway_summary[["pathway"]]
        .drop_duplicates()
        .merge(
            gene_count_table,
            on="pathway",
            how="left",
        )
    )

    pathway_level["reactome_gene_count"] = (
        pathway_level["reactome_gene_count"].fillna(0).astype(int)
    )

    exclusion_results = pathway_level["pathway"].apply(pathway_is_excluded_by_name)

    pathway_level["excluded_by_name"] = [item[0] for item in exclusion_results]

    pathway_level["name_exclusion_pattern"] = [item[1] for item in exclusion_results]

    pathway_level["excluded_by_small_gene_set"] = (
        pathway_level["reactome_gene_count"] < MIN_REACTOME_GENES_FOR_SELECTION
    )

    pathway_level["excluded_by_large_gene_set"] = (
        pathway_level["reactome_gene_count"] > MAX_REACTOME_GENES_FOR_SELECTION
    )

    pathway_level["included_for_selection"] = ~(
        pathway_level["excluded_by_name"]
        | pathway_level["excluded_by_small_gene_set"]
        | pathway_level["excluded_by_large_gene_set"]
    )

    pathway_level["exclusion_reason"] = ""

    pathway_level.loc[
        pathway_level["excluded_by_name"],
        "exclusion_reason",
    ] = "excluded_by_name"

    pathway_level.loc[
        pathway_level["excluded_by_small_gene_set"],
        "exclusion_reason",
    ] = "excluded_by_small_gene_set"

    pathway_level.loc[
        pathway_level["excluded_by_large_gene_set"],
        "exclusion_reason",
    ] = "excluded_by_large_gene_set"

    included_pathways = set(
        pathway_level.loc[
            pathway_level["included_for_selection"],
            "pathway",
        ]
    )

    filtered_summary = pathway_summary[
        pathway_summary["pathway"].isin(included_pathways)
    ].copy()

    return (
        filtered_summary,
        pathway_level,
    )


def enforce_true_multi_evidence_flags(
    supporting_genes: pd.DataFrame,
) -> pd.DataFrame:
    """
    Fix candidate flags so only the final six multi-evidence genes are
    marked as multi-evidence candidates.

    This prevents broad bridge/hub tables from causing many unrelated
    genes, such as mitochondrial genes, to be marked as candidates.
    """
    if supporting_genes is None or supporting_genes.empty:
        return supporting_genes

    if "gene_symbol" not in supporting_genes.columns:
        return supporting_genes

    output = supporting_genes.copy()

    normalized_true_candidates = {
        normalize_gene_symbol(gene) for gene in TRUE_MULTI_EVIDENCE_GENES
    }

    output["gene_symbol"] = output["gene_symbol"].map(normalize_gene_symbol)

    output["is_multi_evidence_candidate"] = output["gene_symbol"].isin(
        normalized_true_candidates
    )

    if "is_interaction_community_hub" not in output.columns:
        output["is_interaction_community_hub"] = False

    if "is_coexpression_hub" not in output.columns:
        output["is_coexpression_hub"] = False

    output["is_interaction_community_hub"] = output[
        "is_interaction_community_hub"
    ].astype(bool)

    output["is_coexpression_hub"] = output["is_coexpression_hub"].astype(bool)

    output["support_priority"] = (
        3 * output["is_multi_evidence_candidate"].astype(int)
        + output["is_interaction_community_hub"].astype(int)
        + output["is_coexpression_hub"].astype(int)
    )

    sort_columns = [
        column
        for column in [
            "support_priority",
            "fdr",
            "fold_enrichment",
            "overlap_size",
            "cluster",
            "pathway",
            "gene_symbol",
        ]
        if column in output.columns
    ]

    ascending = []

    for column in sort_columns:
        if column in {
            "support_priority",
            "fold_enrichment",
            "overlap_size",
        }:
            ascending.append(False)
        else:
            ascending.append(True)

    if sort_columns:
        output = output.sort_values(
            sort_columns,
            ascending=ascending,
        ).reset_index(drop=True)

    return output


def print_selected_pathway_summary(
    selected_pathways: pd.DataFrame,
) -> None:
    if selected_pathways.empty:
        print("  No subtype-specific pathways were selected.")

        return

    for cluster_label, subset in selected_pathways.groupby("cluster_label"):
        print(f"  {cluster_label}: " f"{len(subset)} selected pathway(s)")

        for _, row in subset.sort_values("pathway_rank").iterrows():
            print(
                "    "
                f"{int(row['pathway_rank'])}. "
                f"{row['pathway']} "
                f"(specificity="
                f"{float(row['specificity_score']):.4f})"
            )


def print_pathway_mapping_summary(
    pathway_mapping: pd.DataFrame,
) -> None:
    if pathway_mapping.empty:
        print("  No pathway-name mapping rows were generated.")

        return

    matched = pathway_mapping[pathway_mapping["matched"].astype(bool)]

    unmatched = pathway_mapping[~pathway_mapping["matched"].astype(bool)]

    print(f"  Matched pathways: " f"{len(matched)}/{len(pathway_mapping)}")

    if not matched.empty:
        print("  First matched pathways:")

        for _, row in matched.head(20).iterrows():
            print(
                "    MATCHED: "
                f"{row['pathway']} -> "
                f"{row['matched_gmt_pathway']} "
                f"[{row['matching_method']}, "
                f"similarity="
                f"{float(row['name_similarity']):.3f}, "
                f"genes="
                f"{int(row['n_pathway_genes'])}]"
            )

    if not unmatched.empty:
        print("  First unmatched pathways:")

        for _, row in unmatched.head(20).iterrows():
            print(
                "    UNMATCHED: "
                f"{row['pathway']} "
                f"[best similarity="
                f"{float(row['name_similarity']):.3f}]"
            )


def write_run_configuration(
    pathway_summary_path: Path,
    pathway_summary_unfiltered: pd.DataFrame,
    pathway_summary_filtered: pd.DataFrame,
    pathway_filter_summary: pd.DataFrame,
    selected_pathways: pd.DataFrame,
    coexpression_membership: pd.DataFrame,
    interaction_membership: pd.DataFrame,
    significant_coexpression: pd.DataFrame,
    significant_interaction: pd.DataFrame,
    significant_links: pd.DataFrame,
    supporting_genes: pd.DataFrame,
    pathway_mapping: pd.DataFrame,
) -> None:
    if pathway_mapping.empty:
        number_matched_pathways = 0
        number_unmatched_pathways = 0
    else:
        matched_mask = pathway_mapping["matched"].astype(bool)

        number_matched_pathways = int(matched_mask.sum())

        number_unmatched_pathways = int((~matched_mask).sum())

    configuration = {
        "pathway_summary_mode": ("full_all_reactome_cluster_summary_filtered"),
        "pathway_summary_file": str(pathway_summary_path),
        "reactome_gmt_path": str(REACTOME_GMT_PATH),
        "top_pathways_per_cluster": (TOP_PATHWAYS_PER_CLUSTER),
        "minimum_overlap_genes": (MINIMUM_OVERLAP_GENES),
        "minimum_fold_enrichment": (MINIMUM_FOLD_ENRICHMENT),
        "fdr_threshold": (FDR_THRESHOLD),
        "require_positive_specificity": (REQUIRE_POSITIVE_SPECIFICITY),
        "minimum_pathway_name_similarity": (MINIMUM_PATHWAY_NAME_SIMILARITY),
        "min_reactome_genes_for_selection": (MIN_REACTOME_GENES_FOR_SELECTION),
        "max_reactome_genes_for_selection": (MAX_REACTOME_GENES_FOR_SELECTION),
        "exclude_disease_or_artifact_terms": (EXCLUDE_DISEASE_OR_ARTIFACT_TERMS),
        "true_multi_evidence_genes": sorted(TRUE_MULTI_EVIDENCE_GENES),
        "n_unfiltered_pathway_summary_rows": int(len(pathway_summary_unfiltered)),
        "n_unfiltered_unique_pathways": int(
            pathway_summary_unfiltered["pathway"].nunique()
            if "pathway" in pathway_summary_unfiltered.columns
            else 0
        ),
        "n_filtered_pathway_summary_rows": int(len(pathway_summary_filtered)),
        "n_filtered_unique_pathways": int(
            pathway_summary_filtered["pathway"].nunique()
            if "pathway" in pathway_summary_filtered.columns
            else 0
        ),
        "n_pathways_excluded_by_name": int(
            pathway_filter_summary["excluded_by_name"].sum()
            if (
                not pathway_filter_summary.empty
                and "excluded_by_name" in pathway_filter_summary.columns
            )
            else 0
        ),
        "n_pathways_excluded_by_small_gene_set": int(
            pathway_filter_summary["excluded_by_small_gene_set"].sum()
            if (
                not pathway_filter_summary.empty
                and "excluded_by_small_gene_set" in pathway_filter_summary.columns
            )
            else 0
        ),
        "n_pathways_excluded_by_large_gene_set": int(
            pathway_filter_summary["excluded_by_large_gene_set"].sum()
            if (
                not pathway_filter_summary.empty
                and "excluded_by_large_gene_set" in pathway_filter_summary.columns
            )
            else 0
        ),
        "n_selected_pathway_rows": int(len(selected_pathways)),
        "n_selected_unique_pathways": int(
            selected_pathways["pathway"].nunique()
            if (not selected_pathways.empty and "pathway" in selected_pathways.columns)
            else 0
        ),
        "n_matched_pathways": (number_matched_pathways),
        "n_unmatched_pathways": (number_unmatched_pathways),
        "n_coexpression_structures": int(
            coexpression_membership["structure_id"].nunique()
            if (
                not coexpression_membership.empty
                and "structure_id" in coexpression_membership.columns
            )
            else 0
        ),
        "n_interaction_structures": int(
            interaction_membership["structure_id"].nunique()
            if (
                not interaction_membership.empty
                and "structure_id" in interaction_membership.columns
            )
            else 0
        ),
        "n_significant_coexpression_links": int(len(significant_coexpression)),
        "n_significant_interaction_links": int(len(significant_interaction)),
        "n_integrated_pathway_structure_links": int(len(significant_links)),
        "n_pathway_supporting_gene_rows": int(len(supporting_genes)),
        "n_unique_pathway_supporting_genes": int(
            supporting_genes["gene_symbol"].nunique()
            if (
                not supporting_genes.empty and "gene_symbol" in supporting_genes.columns
            )
            else 0
        ),
        "n_true_multi_evidence_pathway_support_rows": int(
            supporting_genes["is_multi_evidence_candidate"].astype(bool).sum()
            if (
                not supporting_genes.empty
                and "is_multi_evidence_candidate" in supporting_genes.columns
            )
            else 0
        ),
    }

    configuration_path = OUTPUT_ROOT / "run_configuration.json"

    with configuration_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            configuration,
            handle,
            indent=2,
        )

    print(f"  Saved configuration: " f"{configuration_path}")


# MAIN ANALYSIS


def main() -> None:
    ensure_output_directories()

    print_header("PATHWAY-TO-GENE AND PATHWAY-TO-MODULE NETWORK ANALYSIS")

    print(f"Project root: {PROJECT_ROOT}")

    print(f"Results root: {RESULTS_ROOT}")

    print(f"Marker-interaction root: " f"{MARKER_ANALYSIS_ROOT}")

    print(f"Reactome GMT: {REACTOME_GMT_PATH}")

    print(f"Full pathway summary: {PATHWAY_SUMMARY_FILE}")

    print(f"Output root: {OUTPUT_ROOT}")

    print("\nAnalysis thresholds:")

    print("  Top pathways per cluster: " f"{TOP_PATHWAYS_PER_CLUSTER}")

    print("  Minimum overlap genes: " f"{MINIMUM_OVERLAP_GENES}")

    print("  Minimum fold enrichment: " f"{MINIMUM_FOLD_ENRICHMENT}")

    print("  FDR threshold: " f"{FDR_THRESHOLD}")

    print("  Minimum pathway-name similarity: " f"{MINIMUM_PATHWAY_NAME_SIMILARITY}")

    print("\nPathway-selection filters:")

    print("  Minimum Reactome genes: " f"{MIN_REACTOME_GENES_FOR_SELECTION}")

    print("  Maximum Reactome genes: " f"{MAX_REACTOME_GENES_FOR_SELECTION}")

    print("  Exclude disease/artifact terms: " f"{EXCLUDE_DISEASE_OR_ARTIFACT_TERMS}")

    if not REACTOME_GMT_PATH.exists():
        raise FileNotFoundError(
            "Reactome GMT file was not found:\n" f"  {REACTOME_GMT_PATH}"
        )

    if not PATHWAY_SUMMARY_FILE.exists():
        raise FileNotFoundError(
            "Full all-Reactome pathway cluster summary was not found:\n"
            f"  {PATHWAY_SUMMARY_FILE}\n\n"
            "Run this first:\n"
            "  python network_analysis/summarize_pathways.py"
        )

    if not MARKER_ANALYSIS_ROOT.exists():
        raise FileNotFoundError(
            "Marker-interaction analysis directory was not found:\n"
            f"  {MARKER_ANALYSIS_ROOT}"
        )

    # ------------------------------------------------------------------
    # Stage 1: full pathway summary and Reactome memberships
    # ------------------------------------------------------------------

    print_header("[1/8] Loading full pathway summary and Reactome gene sets")

    pathway_summary_unfiltered = pd.read_csv(PATHWAY_SUMMARY_FILE)

    validate_pathway_summary(pathway_summary_unfiltered)

    pathway_summary_path = PATHWAY_SUMMARY_FILE

    print(f"  Pathway summary file: " f"{pathway_summary_path}")

    print(f"  Loaded " f"{len(pathway_summary_unfiltered):,} " "pathway-cluster rows.")

    print(
        f"  Unique pathways before filtering: "
        f"{pathway_summary_unfiltered['pathway'].nunique():,}"
    )

    reactome_gene_sets = load_reactome_gmt(REACTOME_GMT_PATH)

    print(f"  Loaded " f"{len(reactome_gene_sets):,} " "Reactome pathway gene sets.")

    (
        pathway_summary_filtered,
        pathway_filter_summary,
    ) = filter_pathway_summary_for_selection(
        pathway_summary=pathway_summary_unfiltered,
        reactome_gene_sets=reactome_gene_sets,
    )

    save_dataframe(
        pathway_filter_summary,
        "pathway_selection_filter_summary.csv",
    )

    save_dataframe(
        pathway_summary_filtered,
        "filtered_pathway_summary_for_selection.csv",
    )

    print(
        f"  Unique pathways after filtering: "
        f"{pathway_summary_filtered['pathway'].nunique():,}"
    )

    if pathway_summary_filtered.empty:
        raise ValueError(
            "All pathways were removed by the selection filters. "
            "Relax MIN_REACTOME_GENES_FOR_SELECTION or excluded-name patterns."
        )

    # ------------------------------------------------------------------
    # Stage 2: subtype-specific pathway selection
    # ------------------------------------------------------------------

    print_header("[2/8] Selecting subtype-enriched pathways")

    (
        pathway_specificity,
        selected_pathways,
    ) = derive_pathway_specificity(
        pathway_summary=pathway_summary_filtered,
        top_n_per_cluster=(TOP_PATHWAYS_PER_CLUSTER),
        require_positive_specificity=(REQUIRE_POSITIVE_SPECIFICITY),
    )

    save_dataframe(
        pathway_specificity,
        "pathway_specificity_all.csv",
    )

    save_dataframe(
        selected_pathways,
        "selected_subtype_pathways.csv",
    )

    print_selected_pathway_summary(selected_pathways)

    if selected_pathways.empty:
        raise ValueError(
            "No subtype-specific pathways were selected from the "
            "filtered pathway summary table."
        )

    # ------------------------------------------------------------------
    # Stage 3: co-expression module memberships
    # ------------------------------------------------------------------

    print_header("[3/8] Loading co-expression module memberships")

    (
        coexpression_membership,
        coexpression_files,
    ) = load_coexpression_modules(RESULTS_ROOT)

    save_dataframe(
        coexpression_membership,
        "coexpression_module_membership.csv",
    )

    print(
        "  Loaded "
        f"{coexpression_membership['structure_id'].nunique():,} "
        "co-expression modules."
    )

    print("  Selected co-expression membership files:")

    for network_name, path in sorted(coexpression_files.items()):
        print(f"    {network_name}: {path}")

    # ------------------------------------------------------------------
    # Stage 4: marker-interaction communities and candidate genes
    # ------------------------------------------------------------------

    print_header("[4/8] Loading marker-interaction communities")

    interaction_membership = load_interaction_communities(MARKER_ANALYSIS_ROOT)

    save_dataframe(
        interaction_membership,
        "interaction_community_membership.csv",
    )

    print(
        "  Loaded "
        f"{interaction_membership['structure_id'].nunique():,} "
        "interaction communities."
    )

    multi_evidence_candidates = load_multi_evidence_candidates(MARKER_ANALYSIS_ROOT)

    save_dataframe(
        multi_evidence_candidates,
        "multi_evidence_candidate_input.csv",
    )

    print(
        "  True multi-evidence genes enforced downstream: "
        + ", ".join(sorted(TRUE_MULTI_EVIDENCE_GENES))
    )

    # ------------------------------------------------------------------
    # Stage 5: pathway-to-co-expression enrichment
    # ------------------------------------------------------------------

    print_header("[5/8] Testing pathway-to-co-expression module overlap")

    (
        coexpression_results,
        significant_coexpression,
        pathway_mapping_coexpression,
    ) = calculate_pathway_structure_enrichment(
        selected_pathways=selected_pathways,
        reactome_gene_sets=reactome_gene_sets,
        membership=coexpression_membership,
        structure_type=("coexpression_module"),
        minimum_overlap=(MINIMUM_OVERLAP_GENES),
        minimum_fold_enrichment=(MINIMUM_FOLD_ENRICHMENT),
        fdr_threshold=(FDR_THRESHOLD),
        minimum_name_similarity=(MINIMUM_PATHWAY_NAME_SIMILARITY),
    )

    save_dataframe(
        coexpression_results,
        "pathway_coexpression_module_enrichment_all.csv",
    )

    save_dataframe(
        significant_coexpression,
        "pathway_coexpression_module_enrichment_significant.csv",
    )

    print("  Tested pathway-to-co-expression links: " f"{len(coexpression_results):,}")

    print(
        "  Significant pathway-to-co-expression links: "
        f"{len(significant_coexpression):,}"
    )

    # ------------------------------------------------------------------
    # Stage 6: pathway-to-interaction-community enrichment
    # ------------------------------------------------------------------

    print_header("[6/8] Testing pathway-to-interaction-community overlap")

    (
        interaction_results,
        significant_interaction,
        pathway_mapping_interaction,
    ) = calculate_pathway_structure_enrichment(
        selected_pathways=selected_pathways,
        reactome_gene_sets=reactome_gene_sets,
        membership=interaction_membership,
        structure_type=("interaction_community"),
        minimum_overlap=(MINIMUM_OVERLAP_GENES),
        minimum_fold_enrichment=(MINIMUM_FOLD_ENRICHMENT),
        fdr_threshold=(FDR_THRESHOLD),
        minimum_name_similarity=(MINIMUM_PATHWAY_NAME_SIMILARITY),
    )

    save_dataframe(
        interaction_results,
        "pathway_interaction_community_enrichment_all.csv",
    )

    save_dataframe(
        significant_interaction,
        "pathway_interaction_community_enrichment_significant.csv",
    )

    print("  Tested pathway-to-interaction links: " f"{len(interaction_results):,}")

    print(
        "  Significant pathway-to-interaction links: "
        f"{len(significant_interaction):,}"
    )

    # ------------------------------------------------------------------
    # Combine and validate pathway-name mapping
    # ------------------------------------------------------------------

    mapping_frames = [
        mapping.copy()
        for mapping in (
            pathway_mapping_coexpression,
            pathway_mapping_interaction,
        )
        if (mapping is not None and not mapping.empty)
    ]

    if mapping_frames:
        pathway_mapping = (
            pd.concat(
                mapping_frames,
                ignore_index=True,
            )
            .sort_values(
                [
                    "pathway",
                    "matched",
                    "name_similarity",
                ],
                ascending=[
                    True,
                    False,
                    False,
                ],
            )
            .drop_duplicates(
                "pathway",
                keep="first",
            )
            .reset_index(drop=True)
        )

    else:
        pathway_mapping = pd.DataFrame(
            columns=[
                "pathway",
                "canonical_pathway_name",
                "matched_gmt_pathway",
                "matched_gmt_canonical_name",
                "matching_method",
                "name_similarity",
                "matched",
                "n_pathway_genes",
            ]
        )

    save_dataframe(
        pathway_mapping,
        "selected_pathway_gmt_mapping.csv",
    )

    print("\nPathway-name matching summary:")

    print_pathway_mapping_summary(pathway_mapping)

    # ------------------------------------------------------------------
    # Stage 7: integrated pathway-structure links and supporting genes
    # ------------------------------------------------------------------

    print_header("[7/8] Building the integrated pathway-network model")

    significant_links = combine_significant_links(
        significant_coexpression=(significant_coexpression),
        significant_interaction=(significant_interaction),
    )

    save_dataframe(
        significant_links,
        "integrated_pathway_structure_links.csv",
    )

    supporting_genes_raw = build_supporting_gene_table(
        significant_links=(significant_links),
        coexpression_membership=(coexpression_membership),
        interaction_membership=(interaction_membership),
        multi_evidence_candidates=(multi_evidence_candidates),
    )

    save_dataframe(
        supporting_genes_raw,
        "pathway_supporting_genes_raw_before_candidate_fix.csv",
    )

    supporting_genes = enforce_true_multi_evidence_flags(supporting_genes_raw)

    save_dataframe(
        supporting_genes,
        "pathway_supporting_genes.csv",
    )

    if (
        not supporting_genes.empty
        and "is_multi_evidence_candidate" in supporting_genes.columns
    ):
        priority_candidates = supporting_genes[
            supporting_genes["is_multi_evidence_candidate"].astype(bool)
        ].copy()

    else:
        priority_candidates = pd.DataFrame(columns=supporting_genes.columns)

    save_dataframe(
        priority_candidates,
        "multi_evidence_pathway_support.csv",
    )

    print("  Integrated significant links: " f"{len(significant_links):,}")

    print("  Pathway-supporting gene rows: " f"{len(supporting_genes):,}")

    if not supporting_genes.empty and "gene_symbol" in supporting_genes.columns:
        print(
            "  Unique pathway-supporting genes: "
            f"{supporting_genes['gene_symbol'].nunique():,}"
        )

    print(
        "  True multi-evidence pathway-support rows: " f"{len(priority_candidates):,}"
    )

    # ------------------------------------------------------------------
    # Stage 8: figures
    # ------------------------------------------------------------------

    print_header("[8/8] Generating pathway-module figures")

    make_all_pathway_module_figures(
        selected_pathways=selected_pathways,
        significant_links=significant_links,
        supporting_genes=supporting_genes,
        output_dir=FIGURE_DIR,
    )

    expected_figures = (
        "pathway_specificity_heatmap.png",
        "pathway_structure_enrichment_heatmap.png",
        "integrated_pathway_module_network.png",
    )

    for filename in expected_figures:
        path = FIGURE_DIR / filename

        if path.exists():
            print(f"  Created figure: {path}")

        else:
            print(
                "  Figure was not created, usually because no "
                f"eligible data were available: {path}"
            )

    # ------------------------------------------------------------------
    # Save complete run metadata
    # ------------------------------------------------------------------

    write_run_configuration(
        pathway_summary_path=(pathway_summary_path),
        pathway_summary_unfiltered=(pathway_summary_unfiltered),
        pathway_summary_filtered=(pathway_summary_filtered),
        pathway_filter_summary=(pathway_filter_summary),
        selected_pathways=(selected_pathways),
        coexpression_membership=(coexpression_membership),
        interaction_membership=(interaction_membership),
        significant_coexpression=(significant_coexpression),
        significant_interaction=(significant_interaction),
        significant_links=(significant_links),
        supporting_genes=(supporting_genes),
        pathway_mapping=(pathway_mapping),
    )

    # ------------------------------------------------------------------
    # Final output summary
    # ------------------------------------------------------------------

    print_header("PATHWAY-MODULE INTEGRATION COMPLETE")

    print("Primary diagnostic and result tables:")

    for filename in (
        "pathway_selection_filter_summary.csv",
        "filtered_pathway_summary_for_selection.csv",
        "selected_subtype_pathways.csv",
        "selected_pathway_gmt_mapping.csv",
        "pathway_coexpression_module_enrichment_all.csv",
        "pathway_coexpression_module_enrichment_significant.csv",
        "pathway_interaction_community_enrichment_all.csv",
        "pathway_interaction_community_enrichment_significant.csv",
        "integrated_pathway_structure_links.csv",
        "pathway_supporting_genes.csv",
        "multi_evidence_pathway_support.csv",
    ):
        print(f"  {TABLE_DIR / filename}")

    print("\nFigures:")

    for filename in expected_figures:
        print(f"  {FIGURE_DIR / filename}")

    print("\nInterpretation note:")

    print(
        "  This run uses the full all-Reactome pathway cluster summary "
        "derived from the GSVA pathway activity matrix. Disease/defect-"
        "heavy Reactome terms and very small or very broad pathway sets "
        "are filtered before selecting subtype-enriched pathways. Retained "
        "links represent subtype-enriched Reactome pathways whose gene sets "
        "are significantly concentrated within compatible co-expression "
        "modules or marker-interaction communities. Multi-evidence candidate "
        "flags are restricted to PRKACB, RPL3, COX4I1, UBQLN1, G3BP2, and HK1."
    )


if __name__ == "__main__":
    main()
