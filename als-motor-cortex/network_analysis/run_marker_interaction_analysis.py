from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# PROJECT PATHS

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


# IMPORT EXISTING PROJECT DATA-LOADING FUNCTIONS

from load_data import build_data_multiindex_matrix


# IMPORT MARKER-INTERACTION HELPER FUNCTIONS

from marker_selection import identify_all_subtype_markers

from marker_gene_sets import prepare_all_marker_gene_sets

from marker_interactions import (
    build_all_marker_interaction_networks,
)

from marker_network_topology import (
    analyze_all_marker_networks,
)

from marker_network_enrichment import (
    enrich_all_marker_networks,
)

from marker_coexpression_integration import (
    integrate_marker_and_coexpression_results,
)

from marker_network_figures import (
    make_all_marker_network_figures,
)

from marker_edge_composition import (
    analyze_all_edge_compositions,
)

# INPUT PATHS

DATA_DIR = (
    Path(
        os.environ.get(
            "ALS_BULK_DATA",
            Path(__file__).resolve().parents[1] / "data" / "Postmortem_Tissue_Core",
        )
    )
    .expanduser()
    .resolve()
)

TISSUE_FILES = [
    "BA4_Motor_Cortex_counts.csv",
    "Cortex_Motor_BA4_counts.csv",
    "Cortex_Motor_Unspecified_counts.csv",
    "Lateral_Motor_Cortex_counts.csv",
    "Medial_Motor_Cortex_counts.csv",
    "Motor_Cortex_counts.csv",
    "Motor_Cortex_Lateral_counts.csv",
    "Motor_Cortex_Medial_counts.csv",
    "Primary_Motor_Cortex_L_counts.csv",
    "Primary_Motor_Cortex_M_counts.csv",
]

LABELS_PATH = PROJECT_DIR / "results_motor_cortex" / "labels_k7.csv"

ENSEMBL_TO_SYMBOL_PATH = PROJECT_DIR / "ensembl_to_symbol.csv"

REACTOME_GMT_PATH = Path(PROJECT_DIR / "ReactomePathways.gmt")


# OUTPUT PATHS

RESULTS_ROOT = PROJECT_DIR / "results_motor_cortex"

ANALYSIS_ROOT = RESULTS_ROOT / "marker_interaction_analysis"

MARKER_RESULTS_DIR = ANALYSIS_ROOT / "marker_results"

MARKER_GENE_SET_DIR = ANALYSIS_ROOT / "marker_gene_sets"

INTERACTION_NETWORK_DIR = ANALYSIS_ROOT / "interaction_networks"

TOPOLOGY_DIR = ANALYSIS_ROOT / "network_topology"

ENRICHMENT_DIR = ANALYSIS_ROOT / "network_enrichment"

INTEGRATION_DIR = ANALYSIS_ROOT / "integrated_results"

FIGURE_DIR = ANALYSIS_ROOT / "figures"

EDGE_COMPOSITION_DIR = ANALYSIS_ROOT / "edge_composition"


# BASIC HELPERS


def clean_ensembl_id(
    value: object,
) -> str:
    """
    Remove Ensembl version suffixes.

    Example:
        ENSG000001234.5 -> ENSG000001234
    """
    return str(value).strip().split(".")[0]


def normalize_gene_symbol(
    value: object,
) -> str:
    """
    Normalize a gene symbol for STRING and cross-file matching.
    """
    if pd.isna(value):
        return ""

    symbol = str(value).strip()

    if symbol.lower() in {
        "",
        "nan",
        "none",
    }:
        return ""

    return symbol.upper()


def make_output_directories() -> None:
    """
    Create all marker-interaction output directories.
    """
    directories = [
        ANALYSIS_ROOT,
        MARKER_RESULTS_DIR,
        MARKER_GENE_SET_DIR,
        INTERACTION_NETWORK_DIR,
        TOPOLOGY_DIR,
        ENRICHMENT_DIR,
        INTEGRATION_DIR,
        FIGURE_DIR,
        EDGE_COMPOSITION_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# LABEL LOADING


def load_cluster_labels(
    labels_path: Path,
) -> pd.Series:
    """
    Load the final k=7 cluster assignments.

    Returns
    -------
    pd.Series
        Index: sample IDs
        Values: integer cluster assignments
    """
    if not labels_path.exists():
        raise FileNotFoundError(f"Cluster-label file was not found: {labels_path}")

    df = pd.read_csv(labels_path)

    # Handle files where sample IDs were saved as the index.
    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        sample_col = df.columns[0]
        cluster_col = df.columns[1]

    else:
        sample_candidates = [
            column for column in df.columns if "sample" in str(column).lower()
        ]

        cluster_candidates = [
            column
            for column in df.columns
            if ("cluster" in str(column).lower() or "label" in str(column).lower())
        ]

        if not sample_candidates or not cluster_candidates:
            raise ValueError(
                "Could not identify sample and cluster columns "
                f"in {labels_path}.\n"
                f"Available columns: {list(df.columns)}"
            )

        sample_col = sample_candidates[0]
        cluster_col = cluster_candidates[0]

    labels = pd.Series(
        pd.to_numeric(
            df[cluster_col],
            errors="raise",
        )
        .astype(int)
        .values,
        index=df[sample_col].astype(str),
        name="cluster",
    )

    labels = labels[~labels.index.duplicated(keep="first")]

    return labels


# GENE-SYMBOL MAPPING


def load_gene_metadata(
    ensembl_ids: pd.Index,
    mapping_path: Path,
) -> pd.DataFrame:
    """
    Map Ensembl IDs to gene symbols.

    Unmapped genes retain their Ensembl IDs so they are not silently removed.
    """
    clean_ids = [clean_ensembl_id(gene) for gene in ensembl_ids]

    metadata = pd.DataFrame(
        {
            "ensembl_id": clean_ids,
        }
    )

    if not mapping_path.exists():
        print("\nWARNING: Ensembl-to-symbol mapping file was not found.")
        print(f"Expected path: {mapping_path}")
        print("Unmapped genes will retain their Ensembl IDs.")

        metadata["gene_symbol"] = metadata["ensembl_id"]

        return metadata

    mapping = pd.read_csv(mapping_path)

    ensembl_candidates = [
        column for column in mapping.columns if "ensembl" in str(column).lower()
    ]

    symbol_candidates = [
        column
        for column in mapping.columns
        if (
            "symbol" in str(column).lower()
            or str(column).lower()
            in {
                "gene",
                "gene_name",
            }
        )
    ]

    if not ensembl_candidates or not symbol_candidates:
        raise ValueError(
            "Could not identify Ensembl and gene-symbol "
            f"columns in {mapping_path}.\n"
            f"Available columns: {list(mapping.columns)}"
        )

    mapping = mapping[
        [
            ensembl_candidates[0],
            symbol_candidates[0],
        ]
    ].copy()

    mapping.columns = [
        "ensembl_id",
        "gene_symbol",
    ]

    mapping["ensembl_id"] = mapping["ensembl_id"].map(clean_ensembl_id)

    mapping["gene_symbol"] = mapping["gene_symbol"].map(normalize_gene_symbol)

    mapping = mapping[mapping["gene_symbol"] != ""]

    mapping = mapping.drop_duplicates(
        "ensembl_id",
        keep="first",
    )

    metadata = metadata.merge(
        mapping,
        on="ensembl_id",
        how="left",
    )

    metadata["gene_symbol"] = (
        metadata["gene_symbol"]
        .fillna(metadata["ensembl_id"])
        .map(normalize_gene_symbol)
    )

    return metadata


# EXPRESSION LOADING AND NORMALIZATION


def load_expression_and_labels() -> (
    tuple[
        pd.DataFrame,
        pd.Series,
        pd.DataFrame,
    ]
):
    """
    Load motor-cortex counts, align samples to the final labels, and calculate
    log2(CPM + 1).

    Returns
    -------
    expression
        Genes x samples log2(CPM + 1) matrix.

    labels
        Sample-indexed cluster labels.

    gene_metadata
        Ensembl-to-symbol mapping for the expression genes.
    """
    labels = load_cluster_labels(LABELS_PATH)

    print("Loading motor-cortex count files...")

    _, counts_matrix, _ = build_data_multiindex_matrix(
        DATA_DIR,
        TISSUE_FILES,
    )

    counts = counts_matrix.copy()

    sample_ids = set(labels.index.astype(str))

    samples_in_columns = sum(str(column) in sample_ids for column in counts.columns)

    samples_in_index = sum(
        str(index_value) in sample_ids for index_value in counts.index
    )

    # Ensure genes are rows and samples are columns.
    if samples_in_index > samples_in_columns:
        counts = counts.T

    counts.columns = counts.columns.astype(str)

    counts.index = pd.Index([clean_ensembl_id(gene) for gene in counts.index])

    # Multiple Ensembl versions can collapse to the same cleaned identifier.
    if counts.index.duplicated().any():
        counts = counts.groupby(level=0).sum()

    counts = counts.apply(
        pd.to_numeric,
        errors="coerce",
    ).fillna(0.0)

    common_samples = [sample for sample in labels.index if sample in counts.columns]

    if not common_samples:
        raise ValueError(
            "No samples overlap between the expression matrix "
            "and the final cluster-label file."
        )

    labels = labels.loc[common_samples]

    counts = counts.loc[
        :,
        common_samples,
    ]

    print(f"Number of label samples: {len(labels)}")

    print(f"Count matrix shape before filtering: {counts.shape}")

    # Remove genes with no counts anywhere.
    counts = counts.loc[counts.sum(axis=1) > 0]

    library_sizes = counts.sum(axis=0)

    zero_library_samples = library_sizes[library_sizes <= 0].index.tolist()

    if zero_library_samples:
        raise ValueError(
            "The following samples have zero total counts: "
            f"{zero_library_samples[:10]}"
        )

    cpm = (
        counts.div(
            library_sizes,
            axis=1,
        )
        * 1_000_000.0
    )

    expression = np.log2(cpm + 1.0)

    gene_metadata = load_gene_metadata(
        expression.index,
        ENSEMBL_TO_SYMBOL_PATH,
    )

    # Ensure expression index and metadata IDs are identical.
    expression.index = gene_metadata["ensembl_id"].astype(str)

    print(f"Final expression matrix shape: {expression.shape}")

    return (
        expression,
        labels,
        gene_metadata,
    )


# INPUT VALIDATION


def validate_required_files() -> None:
    required_files = [
        LABELS_PATH,
        REACTOME_GMT_PATH,
    ]

    missing = [path for path in required_files if not path.exists()]

    if missing:
        message = "\n".join(str(path) for path in missing)

        raise FileNotFoundError(
            "The following required files were not found:\n" f"{message}"
        )


# MAIN EXECUTION


def main() -> None:
    print("=" * 78)

    print("Marker-gene interaction network analysis")

    print("=" * 78)

    validate_required_files()
    make_output_directories()

    # ------------------------------------------------------------------
    # Stage 1
    # ------------------------------------------------------------------

    print("\n[1/7] Loading and normalizing expression data...")

    (
        expression,
        labels,
        gene_metadata,
    ) = load_expression_and_labels()

    print(
        f"Expression matrix: {expression.shape[0]} genes x "
        f"{expression.shape[1]} samples"
    )

    print("Cluster counts:")

    print(labels.value_counts().sort_index().to_string())

    # ------------------------------------------------------------------
    # Stage 2
    # ------------------------------------------------------------------

    print("\n[2/7] Identifying one-versus-rest subtype markers...")

    marker_tables = identify_all_subtype_markers(
        expression=expression,
        cluster_labels=labels,
        gene_metadata=gene_metadata,
        output_dir=MARKER_RESULTS_DIR,
    )

    # ------------------------------------------------------------------
    # Stage 3
    # ------------------------------------------------------------------

    print("\n[3/7] Preparing subtype, family, and pan-subtype gene sets...")

    gene_sets = prepare_all_marker_gene_sets(
        marker_tables=marker_tables,
        output_dir=MARKER_GENE_SET_DIR,
        top_n_per_subtype=100,
    )

    # ------------------------------------------------------------------
    # Stage 4
    # ------------------------------------------------------------------

    print("\n[4/7] Retrieving STRING interactions and building networks...")

    networks = build_all_marker_interaction_networks(
        gene_sets=gene_sets,
        output_dir=INTERACTION_NETWORK_DIR,
    )

    # ------------------------------------------------------------------
    # Stage 5
    # ------------------------------------------------------------------

    print("\n[5/7] Calculating network topology and communities...")

    topology_results = analyze_all_marker_networks(
        networks=networks,
        output_dir=TOPOLOGY_DIR,
    )

    print("\n[5b/7] Analyzing within-subtype and " "cross-subtype interactions...")

    edge_composition_results = analyze_all_edge_compositions(
        networks=networks,
        output_dir=EDGE_COMPOSITION_DIR,
        network_names=(
            "C1_C3_family",
            "C5_C6_C7_family",
            "pan_subtype",
        ),
    )

    print(
        "Edge-composition analyses completed for: "
        + ", ".join(edge_composition_results.keys())
    )

    # ------------------------------------------------------------------
    # Stage 6
    # ------------------------------------------------------------------

    print("\n[6/7] Running Reactome enrichment...")

    enrichment_results = enrich_all_marker_networks(
        topology_results=topology_results,
        output_dir=ENRICHMENT_DIR,
        background_genes=set(gene_metadata["gene_symbol"].dropna().astype(str)),
        reactome_gmt_path=REACTOME_GMT_PATH,
    )

    print(f"Enrichment result rows: {len(enrichment_results)}")

    # ------------------------------------------------------------------
    # Stage 6b
    # ------------------------------------------------------------------

    print(
        "\n[6b/7] Integrating marker, interaction, "
        "co-expression, and bridge evidence..."
    )

    integrated_results = integrate_marker_and_coexpression_results(
        selected_gene_sets=gene_sets,
        topology_results=topology_results,
        coexpression_results_dir=RESULTS_ROOT,
        output_dir=INTEGRATION_DIR,
    )

    print(f"Integrated gene rows: {len(integrated_results)}")

    # ------------------------------------------------------------------
    # Stage 7
    # ------------------------------------------------------------------

    print("\n[7/7] Generating marker-network figures...")

    make_all_marker_network_figures(
        networks=networks,
        topology_results=topology_results,
        integrated_results=integrated_results,
        output_dir=FIGURE_DIR,
    )

    print("\n" + "=" * 78)

    print("Marker-gene interaction analysis complete.")

    print(f"Results saved under: {ANALYSIS_ROOT}")

    print("=" * 78)


if __name__ == "__main__":
    main()
