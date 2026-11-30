from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd

from load_data import build_data_multiindex_matrix
from prepare_data import prepare_data_for_clustering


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


@dataclass
class ExpressionData:
    expr: pd.DataFrame  # genes x samples
    pathway_activity: pd.DataFrame  # pathways x samples
    counts_matrix: pd.DataFrame
    sample_ids: list[str]


def load_expression_and_pathways(
    data_dir: Path = DATA_DIR,
    tissue_files: list[str] = TISSUE_FILES,
) -> ExpressionData:
    """
    Loads counts and pathway matrix.
    Uses prepared.expr_log if available; otherwise falls back to counts_matrix.T
    because counts_matrix is samples x genes in this codebase.
    """
    _, counts_matrix, _ = build_data_multiindex_matrix(data_dir, tissue_files)
    prepared = prepare_data_for_clustering(counts_matrix)

    pathway_activity = prepared.pathway_activity.copy()
    pathway_activity.columns = pathway_activity.columns.astype(str)

    # Preferred case: normalized/log expression already available
    if hasattr(prepared, "expr_log") and isinstance(prepared.expr_log, pd.DataFrame):
        expr = prepared.expr_log.copy()
        expr.columns = expr.columns.astype(str)
        print("Using prepared.expr_log as expression matrix")

    else:
        # In your codebase, counts_matrix is samples x genes, so transpose it
        print(
            "PreparedData has no expr_log; using counts_matrix.T as expression matrix"
        )
        expr = counts_matrix.T.copy()
        expr.columns = expr.columns.astype(str)

    common_samples = [s for s in pathway_activity.columns if s in expr.columns]
    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples between expression matrix and pathway_activity."
        )

    expr = expr.loc[:, common_samples]
    pathway_activity = pathway_activity.loc[:, common_samples]

    return ExpressionData(
        expr=expr,
        pathway_activity=pathway_activity,
        counts_matrix=counts_matrix,
        sample_ids=common_samples,
    )


def subset_samples(expr: pd.DataFrame, sample_ids: list[str]) -> pd.DataFrame:
    keep = [s for s in sample_ids if s in expr.columns]
    if len(keep) == 0:
        raise ValueError("No requested sample IDs were found in expression matrix.")
    return expr.loc[:, keep].copy()


def filter_low_variance_genes(
    expr: pd.DataFrame,
    min_var_quantile: float = 0.75,
    min_genes: int = 500,
    max_genes: int | None = 3500,
) -> pd.DataFrame:
    gene_var = expr.var(axis=1).sort_values(ascending=False)

    threshold = gene_var.quantile(min_var_quantile)
    keep = gene_var[gene_var >= threshold].index
    filtered = expr.loc[keep].copy()

    if filtered.shape[0] < min_genes:
        keep = gene_var.head(min_genes).index
        filtered = expr.loc[keep].copy()

    if max_genes is not None and filtered.shape[0] > max_genes:
        keep = gene_var.head(max_genes).index
        filtered = expr.loc[keep].copy()

    return filtered


def filter_genes_by_presence(
    expr: pd.DataFrame,
    min_nonzero_fraction: float = 0.2,
) -> pd.DataFrame:
    frac_nonzero = (expr > 0).mean(axis=1)
    keep = frac_nonzero >= min_nonzero_fraction
    filtered = expr.loc[keep].copy()

    if filtered.shape[0] == 0:
        raise ValueError("No genes passed the presence filter.")

    return filtered


def prepare_expression_subset(
    expr: pd.DataFrame,
    sample_ids: list[str],
    min_nonzero_fraction: float = 0.2,
    min_var_quantile: float = 0.75,
    min_genes: int = 500,
    max_genes: int | None = 3500,
) -> pd.DataFrame:
    expr_sub = subset_samples(expr, sample_ids)
    expr_sub = filter_genes_by_presence(
        expr_sub, min_nonzero_fraction=min_nonzero_fraction
    )
    expr_sub = filter_low_variance_genes(
        expr_sub,
        min_var_quantile=min_var_quantile,
        min_genes=min_genes,
        max_genes=max_genes,
    )
    return expr_sub
