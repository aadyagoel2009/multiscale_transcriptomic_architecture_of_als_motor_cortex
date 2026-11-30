from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from marker_interaction_utils import (
    TARGET_CLUSTERS,
    benjamini_hochberg,
    normalize_gene_symbol,
)


def _marker_statistics_for_cluster(
    expression: pd.DataFrame,
    labels: pd.Series,
    gene_metadata: pd.DataFrame,
    cluster: int,
) -> pd.DataFrame:
    in_samples = labels.index[labels == cluster].tolist()
    out_samples = labels.index[labels != cluster].tolist()

    if not in_samples:
        raise ValueError(f"No samples assigned to cluster {cluster}.")

    if not out_samples:
        raise ValueError(f"No comparison samples available for cluster {cluster}.")

    in_values = expression.loc[:, in_samples]
    out_values = expression.loc[:, out_samples]

    mean_in = in_values.mean(axis=1)
    mean_out = out_values.mean(axis=1)
    median_in = in_values.median(axis=1)
    median_out = out_values.median(axis=1)

    # Expression is already log2(CPM + 1), so this is a difference
    # on the log2 scale.
    log2_fold_change = mean_in - mean_out

    statistics = np.zeros(expression.shape[0], dtype=float)
    p_values = np.ones(expression.shape[0], dtype=float)

    for idx, gene in enumerate(expression.index):
        x = in_values.loc[gene].to_numpy(dtype=float)
        y = out_values.loc[gene].to_numpy(dtype=float)

        combined_values = np.concatenate([x, y])

        if (
            combined_values.size == 0
            or not np.isfinite(combined_values).any()
            or np.nanmax(combined_values) - np.nanmin(combined_values) < 1e-12
        ):
            statistics[idx] = 0.0
            p_values[idx] = 1.0
            continue

        try:
            test = mannwhitneyu(
                x,
                y,
                alternative="greater",
                method="auto",
            )
            statistics[idx] = float(test.statistic)
            p_values[idx] = float(test.pvalue)
        except ValueError:
            statistics[idx] = 0.0
            p_values[idx] = 1.0

    fdr = benjamini_hochberg(p_values)

    result = pd.DataFrame(
        {
            "ensembl_id": expression.index.astype(str),
            "cluster": cluster,
            "n_in_cluster": len(in_samples),
            "n_out_cluster": len(out_samples),
            "mean_in_cluster": mean_in.values,
            "mean_out_cluster": mean_out.values,
            "median_in_cluster": median_in.values,
            "median_out_cluster": median_out.values,
            "log2_fold_change": log2_fold_change.values,
            "test_statistic": statistics,
            "p_value": p_values,
            "fdr": fdr,
        }
    )

    metadata = gene_metadata[["ensembl_id", "gene_symbol"]].drop_duplicates(
        "ensembl_id"
    )

    result = result.merge(
        metadata,
        on="ensembl_id",
        how="left",
    )

    result["gene_symbol"] = (
        result["gene_symbol"].fillna(result["ensembl_id"]).map(normalize_gene_symbol)
    )

    result["marker_score"] = result["log2_fold_change"].clip(lower=0) * -np.log10(
        result["fdr"].clip(lower=1e-300)
    )

    result = result.sort_values(
        [
            "fdr",
            "log2_fold_change",
            "marker_score",
        ],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    result["rank"] = np.arange(1, len(result) + 1)

    return result


def identify_all_subtype_markers(
    expression: pd.DataFrame,
    cluster_labels: pd.Series,
    gene_metadata: pd.DataFrame,
    output_dir: Path,
    clusters: tuple[int, ...] = TARGET_CLUSTERS,
) -> dict[int, pd.DataFrame]:
    common_samples = [
        sample for sample in cluster_labels.index if sample in expression.columns
    ]

    if not common_samples:
        raise ValueError("No common samples between expression and labels.")

    expression = expression.loc[:, common_samples]
    cluster_labels = cluster_labels.loc[common_samples]

    output_dir.mkdir(parents=True, exist_ok=True)

    marker_tables: dict[int, pd.DataFrame] = {}
    combined: list[pd.DataFrame] = []

    for cluster in clusters:
        print(
            f"  Identifying markers for C{cluster} "
            f"({int((cluster_labels == cluster).sum())} samples)..."
        )

        table = _marker_statistics_for_cluster(
            expression=expression,
            labels=cluster_labels,
            gene_metadata=gene_metadata,
            cluster=cluster,
        )

        marker_tables[cluster] = table
        combined.append(table)

        table.to_csv(
            output_dir / f"C{cluster}_markers.csv",
            index=False,
        )

    combined_df = pd.concat(
        combined,
        ignore_index=True,
    )

    combined_df.to_csv(
        output_dir / "all_subtype_markers.csv",
        index=False,
    )

    summary = (
        combined_df.groupby("cluster")
        .agg(
            n_tested=("gene_symbol", "size"),
            n_fdr_005=("fdr", lambda x: int((x < 0.05).sum())),
            n_fdr_005_log2fc_05=(
                "log2_fold_change",
                lambda x: 0,
            ),
        )
        .reset_index()
    )

    for row_idx, cluster in enumerate(summary["cluster"]):
        table = marker_tables[int(cluster)]
        summary.loc[
            row_idx,
            "n_fdr_005_log2fc_05",
        ] = int(((table["fdr"] < 0.05) & (table["log2_fold_change"] > 0.5)).sum())

    summary.to_csv(
        output_dir / "marker_analysis_summary.csv",
        index=False,
    )

    return marker_tables
