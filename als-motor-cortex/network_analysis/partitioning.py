from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import pandas as pd
import numpy as np


@dataclass
class SamplePartition:
    family_name: str
    cluster_a: int
    cluster_b: int
    family_samples: list[str]
    core_a: list[str]
    core_b: list[str]
    bridge: list[str]
    thresholds: dict


def _validate_overlap_df(overlap_df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"sample_id", "top_prob", "top_minus_second"}
    missing = required_cols - set(overlap_df.columns)
    if missing:
        raise ValueError(f"overlap_df is missing required columns: {sorted(missing)}")
    return overlap_df.copy()


def _compute_quantile_thresholds(
    family_df: pd.DataFrame,
    core_quantile: float = 0.70,
    bridge_quantile: float = 0.30,
    use_cross_cluster_fraction: bool = False,
) -> dict:
    thresholds = {
        "core_top_prob_threshold": family_df["top_prob"].quantile(core_quantile),
        "core_gap_threshold": family_df["top_minus_second"].quantile(core_quantile),
        "bridge_top_prob_threshold": family_df["top_prob"].quantile(bridge_quantile),
        "bridge_gap_threshold": family_df["top_minus_second"].quantile(bridge_quantile),
    }

    if use_cross_cluster_fraction:
        if "cross_cluster_fraction" not in family_df.columns:
            raise ValueError(
                "use_cross_cluster_fraction=True but overlap_df has no "
                "'cross_cluster_fraction' column."
            )
        thresholds["bridge_cross_cluster_fraction_threshold"] = family_df[
            "cross_cluster_fraction"
        ].median()

    return thresholds


def define_two_cluster_family_partition(
    cluster_labels: pd.Series,
    overlap_df: pd.DataFrame,
    cluster_a: int,
    cluster_b: int,
    family_name: Optional[str] = None,
    threshold_mode: str = "quantile",
    core_quantile: float = 0.70,
    bridge_quantile: float = 0.30,
    core_top_prob_threshold: Optional[float] = None,
    core_gap_threshold: Optional[float] = None,
    bridge_top_prob_threshold: Optional[float] = None,
    bridge_gap_threshold: Optional[float] = None,
    use_cross_cluster_fraction: bool = False,
    bridge_cross_cluster_fraction_threshold: Optional[float] = None,
) -> SamplePartition:
    """
    Define family/core/bridge samples for a 2-cluster family.

    Parameters
    ----------
    cluster_labels
        pd.Series indexed by sample_id, values are integer cluster labels.
    overlap_df
        Must contain columns:
            - sample_id
            - top_prob
            - top_minus_second
        Optional:
            - cross_cluster_fraction
    cluster_a, cluster_b
        The two clusters forming the family.
    threshold_mode
        'quantile' or 'manual'
    """

    overlap_df = _validate_overlap_df(overlap_df)

    if family_name is None:
        family_name = f"C{cluster_a}_C{cluster_b}"

    cluster_labels = cluster_labels.copy()
    cluster_labels.index = cluster_labels.index.astype(str)
    overlap_df["sample_id"] = overlap_df["sample_id"].astype(str)

    family_samples = cluster_labels[
        cluster_labels.isin([cluster_a, cluster_b])
    ].index.tolist()
    if len(family_samples) == 0:
        raise ValueError(f"No samples found for family C{cluster_a}/C{cluster_b}.")

    family_df = overlap_df[overlap_df["sample_id"].isin(family_samples)].copy()

    if threshold_mode == "quantile":
        thresholds = _compute_quantile_thresholds(
            family_df=family_df,
            core_quantile=core_quantile,
            bridge_quantile=bridge_quantile,
            use_cross_cluster_fraction=use_cross_cluster_fraction,
        )
    elif threshold_mode == "manual":
        required_manual = [
            core_top_prob_threshold,
            core_gap_threshold,
            bridge_top_prob_threshold,
            bridge_gap_threshold,
        ]
        if any(x is None for x in required_manual):
            raise ValueError(
                "For threshold_mode='manual', provide core_top_prob_threshold, "
                "core_gap_threshold, bridge_top_prob_threshold, and bridge_gap_threshold."
            )
        thresholds = {
            "core_top_prob_threshold": core_top_prob_threshold,
            "core_gap_threshold": core_gap_threshold,
            "bridge_top_prob_threshold": bridge_top_prob_threshold,
            "bridge_gap_threshold": bridge_gap_threshold,
        }
        if use_cross_cluster_fraction:
            if bridge_cross_cluster_fraction_threshold is None:
                raise ValueError(
                    "For manual mode with use_cross_cluster_fraction=True, "
                    "provide bridge_cross_cluster_fraction_threshold."
                )
            thresholds[
                "bridge_cross_cluster_fraction_threshold"
            ] = bridge_cross_cluster_fraction_threshold
    else:
        raise ValueError("threshold_mode must be 'quantile' or 'manual'")

    family_df = family_df.merge(
        cluster_labels.rename("cluster"),
        left_on="sample_id",
        right_index=True,
        how="left",
    )

    core_a_mask = (
        (family_df["cluster"] == cluster_a)
        & (family_df["top_prob"] >= thresholds["core_top_prob_threshold"])
        & (family_df["top_minus_second"] >= thresholds["core_gap_threshold"])
    )

    core_b_mask = (
        (family_df["cluster"] == cluster_b)
        & (family_df["top_prob"] >= thresholds["core_top_prob_threshold"])
        & (family_df["top_minus_second"] >= thresholds["core_gap_threshold"])
    )

    bridge_mask = (family_df["top_prob"] <= thresholds["bridge_top_prob_threshold"]) | (
        family_df["top_minus_second"] <= thresholds["bridge_gap_threshold"]
    )

    if use_cross_cluster_fraction:
        bridge_mask = bridge_mask & (
            family_df["cross_cluster_fraction"]
            >= thresholds["bridge_cross_cluster_fraction_threshold"]
        )

    core_a = family_df.loc[core_a_mask, "sample_id"].tolist()
    core_b = family_df.loc[core_b_mask, "sample_id"].tolist()
    bridge = family_df.loc[bridge_mask, "sample_id"].tolist()

    return SamplePartition(
        family_name=family_name,
        cluster_a=cluster_a,
        cluster_b=cluster_b,
        family_samples=family_samples,
        core_a=core_a,
        core_b=core_b,
        bridge=bridge,
        thresholds=thresholds,
    )


def summarize_partition(
    partition: SamplePartition,
    cluster_labels: pd.Series,
    overlap_df: pd.DataFrame,
) -> pd.DataFrame:
    cluster_labels = cluster_labels.copy()
    cluster_labels.index = cluster_labels.index.astype(str)
    overlap_df = overlap_df.copy()
    overlap_df["sample_id"] = overlap_df["sample_id"].astype(str)

    def _subset_summary(sample_ids: list[str], group_name: str) -> dict:
        if len(sample_ids) == 0:
            return {
                "group": group_name,
                "n": 0,
                "mean_top_prob": np.nan,
                "mean_gap": np.nan,
                "mean_cross_cluster_fraction": np.nan,
            }

        sub = overlap_df[overlap_df["sample_id"].isin(sample_ids)].copy()
        row = {
            "group": group_name,
            "n": len(sample_ids),
            "mean_top_prob": sub["top_prob"].mean(),
            "mean_gap": sub["top_minus_second"].mean(),
        }
        if "cross_cluster_fraction" in sub.columns:
            row["mean_cross_cluster_fraction"] = sub["cross_cluster_fraction"].mean()
        else:
            row["mean_cross_cluster_fraction"] = np.nan
        return row

    rows = [
        _subset_summary(partition.family_samples, "family"),
        _subset_summary(partition.core_a, f"C{partition.cluster_a}_core"),
        _subset_summary(partition.core_b, f"C{partition.cluster_b}_core"),
        _subset_summary(partition.bridge, "bridge"),
    ]
    return pd.DataFrame(rows)
