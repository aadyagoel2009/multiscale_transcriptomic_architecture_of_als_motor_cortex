from __future__ import annotations

import pandas as pd


def compute_gene_correlation(
    expr: pd.DataFrame,
    method: str = "pearson",
) -> pd.DataFrame:
    """
    Compute gene-gene correlation matrix.

    Parameters
    ----------
    expr
        genes x samples
    method
        'pearson' or 'spearman'
    """
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")

    corr = expr.T.corr(method=method)
    return corr


def correlation_long_format(
    corr: pd.DataFrame,
    upper_only: bool = True,
) -> pd.DataFrame:
    """
    Convert correlation matrix to long format.
    Useful for inspection/debugging.
    """
    rows = []
    genes = corr.index.tolist()

    for i, g1 in enumerate(genes):
        j_start = i + 1 if upper_only else 0
        for j in range(j_start, len(genes)):
            g2 = genes[j]
            if g1 == g2:
                continue
            rows.append(
                {
                    "gene_1": g1,
                    "gene_2": g2,
                    "correlation": corr.loc[g1, g2],
                }
            )
    return pd.DataFrame(rows)
