from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd


# Project paths

NETWORK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = NETWORK_DIR.parent

sys.path.insert(0, str(PROJECT_DIR))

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

RESULTS_MOTOR_DIR = PROJECT_DIR / "results_motor_cortex"
ANALYSIS_DIR = RESULTS_MOTOR_DIR / "marker_interaction_analysis"

MARKER_RESULTS_DIR = ANALYSIS_DIR / "marker_results"
GENE_SET_DIR = ANALYSIS_DIR / "marker_gene_sets"
INTERACTION_DIR = ANALYSIS_DIR / "interaction_networks"
TOPOLOGY_DIR = ANALYSIS_DIR / "network_topology"
ENRICHMENT_DIR = ANALYSIS_DIR / "network_enrichment"
INTEGRATION_DIR = ANALYSIS_DIR / "integrated_results"
FIGURE_DIR = ANALYSIS_DIR / "figures"

LABELS_PATH = RESULTS_MOTOR_DIR / "labels_k7.csv"

ENSEMBL_MAPPING_PATH = PROJECT_DIR / "ensembl_to_symbol.csv"

# Update this if your Reactome GMT file is elsewhere.
REACTOME_GMT_PATH = PROJECT_DIR / "gene_sets" / "ReactomePathways.gmt"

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


# Analysis settings

TARGET_CLUSTERS = tuple(range(1, 8))

FDR_THRESHOLD = 0.05
LOG2FC_THRESHOLD = 0.50
TOP_N_PER_SUBTYPE = 100
MIN_MARKERS_PER_SUBTYPE = 20

PSEUDOCOUNT = 1.0
MIN_NONZERO_FRACTION = 0.20

STRING_SPECIES_ID = 9606
STRING_MIN_SCORE = 0.70
STRING_CALLER_IDENTITY = "als_motor_cortex_subtype_project"

TOP_INTERACTION_HUB_FRACTION = 0.10
TOP_COEXPRESSION_HUB_FRACTION = 0.10


@dataclass(frozen=True)
class MarkerAnalysisData:
    expression: pd.DataFrame
    labels: pd.Series
    gene_metadata: pd.DataFrame


# Generic utilities


def make_output_directories() -> None:
    for path in [
        ANALYSIS_DIR,
        MARKER_RESULTS_DIR,
        GENE_SET_DIR,
        INTERACTION_DIR,
        TOPOLOGY_DIR,
        ENRICHMENT_DIR,
        INTEGRATION_DIR,
        FIGURE_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def clean_ensembl_id(value: object) -> str:
    return str(value).strip().split(".")[0]


def normalize_gene_symbol(value: object) -> str:
    if pd.isna(value):
        return ""

    symbol = str(value).strip()
    if symbol.lower() in {"", "nan", "none"}:
        return ""

    return symbol.upper()


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)

    if values.size == 0:
        return np.asarray([], dtype=float)

    order = np.argsort(values)
    ranked = values[order]

    adjusted = ranked * values.size / np.arange(1, values.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def load_cluster_labels(path: Path = LABELS_PATH) -> pd.Series:
    df = pd.read_csv(path)

    unnamed = [col for col in df.columns if str(col).startswith("Unnamed")]

    if unnamed and df.shape[1] >= 2:
        sample_col = unnamed[0]
        cluster_col = df.columns[1]
    else:
        sample_candidates = [col for col in df.columns if "sample" in str(col).lower()]
        cluster_candidates = [
            col
            for col in df.columns
            if "cluster" in str(col).lower() or "label" in str(col).lower()
        ]

        if not sample_candidates or not cluster_candidates:
            raise ValueError(
                "Could not identify sample and cluster columns in "
                f"{path}. Columns: {list(df.columns)}"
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


def load_gene_mapping(
    path: Path = ENSEMBL_MAPPING_PATH,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Gene mapping file not found: {path}")

    df = pd.read_csv(path)

    ensembl_candidates = [col for col in df.columns if "ensembl" in str(col).lower()]
    symbol_candidates = [
        col
        for col in df.columns
        if "symbol" in str(col).lower() or str(col).lower() in {"gene_name", "gene"}
    ]

    if not ensembl_candidates or not symbol_candidates:
        raise ValueError(
            "Could not identify Ensembl and symbol columns in "
            f"{path}. Columns: {list(df.columns)}"
        )

    mapping = df[[ensembl_candidates[0], symbol_candidates[0]]].copy()

    mapping.columns = ["ensembl_id", "gene_symbol"]
    mapping["ensembl_id"] = mapping["ensembl_id"].map(clean_ensembl_id)
    mapping["gene_symbol"] = mapping["gene_symbol"].map(normalize_gene_symbol)

    mapping = mapping[(mapping["ensembl_id"] != "") & (mapping["gene_symbol"] != "")]

    mapping = mapping.drop_duplicates(
        "ensembl_id",
        keep="first",
    )

    return mapping


def load_log_expression() -> MarkerAnalysisData:
    """
    Build a genes x samples log-CPM expression matrix.

    This uses the same project loaders used by the clustering pipeline.
    """
    try:
        from load_data import build_data_multiindex_matrix
    except ImportError as exc:
        raise ImportError(
            "Could not import build_data_multiindex_matrix from load_data.py"
        ) from exc

    _, counts_matrix, _ = build_data_multiindex_matrix(
        DATA_DIR,
        TISSUE_FILES,
    )

    counts = counts_matrix.copy()

    # Standardize orientation to genes x samples.
    labels = load_cluster_labels()

    column_overlap = len(
        set(counts.columns.astype(str)) & set(labels.index.astype(str))
    )
    index_overlap = len(set(counts.index.astype(str)) & set(labels.index.astype(str)))

    if index_overlap > column_overlap:
        counts = counts.T

    counts.columns = counts.columns.astype(str)
    counts.index = counts.index.map(clean_ensembl_id)

    counts = counts.apply(
        pd.to_numeric,
        errors="coerce",
    ).fillna(0.0)

    counts = counts.groupby(level=0).sum()

    common_samples = [sample for sample in labels.index if sample in counts.columns]

    if not common_samples:
        raise ValueError("No overlap between expression samples and label samples.")

    counts = counts.loc[:, common_samples]
    labels = labels.loc[common_samples]

    nonzero_fraction = (counts > 0).mean(axis=1)
    counts = counts.loc[nonzero_fraction >= MIN_NONZERO_FRACTION]

    library_sizes = counts.sum(axis=0)

    if (library_sizes <= 0).any():
        bad = library_sizes[library_sizes <= 0].index.tolist()
        raise ValueError(f"Samples with non-positive library sizes: {bad[:10]}")

    cpm = (
        counts.divide(
            library_sizes,
            axis=1,
        )
        * 1_000_000.0
    )

    log_cpm = np.log2(cpm + PSEUDOCOUNT)

    mapping = load_gene_mapping()
    mapping_indexed = mapping.set_index("ensembl_id")

    gene_metadata = pd.DataFrame(
        {
            "ensembl_id": log_cpm.index.astype(str),
        }
    )

    gene_metadata["gene_symbol"] = gene_metadata["ensembl_id"].map(
        mapping_indexed["gene_symbol"]
    )

    gene_metadata["gene_symbol"] = gene_metadata["gene_symbol"].fillna(
        gene_metadata["ensembl_id"]
    )

    gene_metadata = gene_metadata.drop_duplicates(
        "ensembl_id",
        keep="first",
    )

    return MarkerAnalysisData(
        expression=log_cpm,
        labels=labels,
        gene_metadata=gene_metadata,
    )


def write_gene_list(
    genes: Iterable[str],
    path: Path,
) -> None:
    clean_genes = sorted(
        {normalize_gene_symbol(gene) for gene in genes if normalize_gene_symbol(gene)}
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(clean_genes) + "\n",
        encoding="utf-8",
    )


def read_gene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)

    return [
        normalize_gene_symbol(line)
        for line in path.read_text(
            encoding="utf-8",
        ).splitlines()
        if normalize_gene_symbol(line)
    ]


def load_saved_marker_tables() -> dict[int, pd.DataFrame]:
    tables: dict[int, pd.DataFrame] = {}

    for cluster in TARGET_CLUSTERS:
        path = MARKER_RESULTS_DIR / f"C{cluster}_markers.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing marker table: {path}")

        tables[cluster] = pd.read_csv(path)

    return tables


def load_saved_gene_sets() -> dict[str, pd.DataFrame]:
    metadata_path = GENE_SET_DIR / "marker_gene_metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    metadata = pd.read_csv(metadata_path)

    result: dict[str, pd.DataFrame] = {}

    for path in sorted(GENE_SET_DIR.glob("*_genes.txt")):
        network_name = path.stem.replace("_genes", "")
        genes = set(read_gene_list(path))

        subset = metadata[metadata["gene_symbol"].isin(genes)].copy()

        result[network_name] = subset

    return result


def require_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    table_name: str,
) -> None:
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")
