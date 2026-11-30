from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


TARGET_CLUSTERS = (1, 2, 3, 4, 5, 6, 7)

CLUSTER_LABELS = {
    1: "C1",
    2: "C2",
    3: "C3",
    4: "C4",
    5: "C5",
    6: "C6",
    7: "C7",
}

UPPER_FAMILY_CLUSTERS = {1, 3}
LOWER_FAMILY_CLUSTERS = {5, 6, 7}

MULTI_EVIDENCE_GENES = {
    "PRKACB",
    "RPL3",
    "COX4I1",
    "UBQLN1",
    "G3BP2",
    "HK1",
}


def normalize_gene_symbol(value: object) -> str:
    """Normalize gene symbols for matching across files."""
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    symbol = str(value).strip().upper()

    if symbol in {"", "NAN", "NONE", "NULL"}:
        return ""

    return symbol


def normalize_pathway_name(value: object) -> str:
    """Normalize pathway names without destroying human-readable labels."""
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return " ".join(str(value).strip().split())


def benjamini_hochberg(
    p_values: Sequence[float],
) -> np.ndarray:
    """Benjamini--Hochberg false-discovery-rate correction."""
    values = np.asarray(p_values, dtype=float)

    if values.size == 0:
        return np.asarray([], dtype=float)

    values = np.where(
        np.isfinite(values),
        values,
        1.0,
    )

    values = np.clip(values, 0.0, 1.0)

    order = np.argsort(values)
    ranked = values[order]

    adjusted_ranked = np.empty_like(ranked)

    running_minimum = 1.0
    number_of_tests = len(ranked)

    for reverse_index in range(
        number_of_tests - 1,
        -1,
        -1,
    ):
        rank = reverse_index + 1

        adjusted_value = ranked[reverse_index] * number_of_tests / rank

        running_minimum = min(
            running_minimum,
            adjusted_value,
        )

        adjusted_ranked[reverse_index] = min(
            running_minimum,
            1.0,
        )

    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked

    return adjusted


def find_existing_file(
    candidate_paths: Iterable[Path],
    description: str,
) -> Path:
    """Return the first existing file from a list of candidates."""
    checked: List[str] = []

    for path in candidate_paths:
        checked.append(str(path))

        if path.exists() and path.is_file():
            return path

    raise FileNotFoundError(
        f"Could not locate {description}.\n" "Checked:\n  - " + "\n  - ".join(checked)
    )


def find_column(
    dataframe: pd.DataFrame,
    candidates: Sequence[str],
    required: bool = True,
) -> str:
    """Locate a column using exact and case-insensitive matching."""
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate

    lower_mapping: Dict[str, str] = {
        str(column).lower(): str(column) for column in dataframe.columns
    }

    for candidate in candidates:
        matched = lower_mapping.get(candidate.lower())

        if matched is not None:
            return matched

    if required:
        raise ValueError(
            "Could not find any of the expected columns "
            f"{list(candidates)}. Available columns: "
            f"{list(dataframe.columns)}"
        )

    return ""


def cluster_family(cluster: int) -> str:
    if cluster in UPPER_FAMILY_CLUSTERS:
        return "upper"

    if cluster in LOWER_FAMILY_CLUSTERS:
        return "lower"

    return "unassigned"


def module_is_compatible(
    cluster: int,
    network_name: str,
) -> bool:
    """
    Restrict pathway-to-co-expression comparisons to biologically
    compatible subtype and family networks.
    """
    name = network_name.lower()

    if cluster == 1:
        return any(
            token in name
            for token in (
                "c1_core",
                "c1_c3_backbone",
                "c1_c3_bridge",
            )
        )

    if cluster == 3:
        return any(
            token in name
            for token in (
                "c3_core",
                "c1_c3_backbone",
                "c1_c3_bridge",
            )
        )

    if cluster == 5:
        return any(
            token in name
            for token in (
                "c5_core",
                "c5_c6_c7_backbone",
                "c5_c7_bridge",
            )
        )

    if cluster == 6:
        return any(
            token in name
            for token in (
                "c6_core",
                "c5_c6_c7_backbone",
                "c6_c7_bridge",
            )
        )

    if cluster == 7:
        return any(
            token in name
            for token in (
                "c7_core",
                "c5_c6_c7_backbone",
                "c5_c7_bridge",
                "c6_c7_bridge",
            )
        )

    # C2 and C4 were not included in the family co-expression analyses.
    return False


def interaction_network_is_compatible(
    cluster: int,
    network_name: str,
) -> bool:
    """
    Match pathway clusters to subtype, family, and pan-subtype
    interaction networks.
    """
    name = network_name.lower()
    subtype_name = f"c{cluster}"

    if name == subtype_name:
        return True

    if name == "pan_subtype":
        return True

    if cluster in UPPER_FAMILY_CLUSTERS:
        return name == "c1_c3_family"

    if cluster in LOWER_FAMILY_CLUSTERS:
        return name == "c5_c6_c7_family"

    return False


def shorten_text(
    value: object,
    maximum_length: int = 48,
) -> str:
    text = str(value)

    if len(text) <= maximum_length:
        return text

    return text[: maximum_length - 3] + "..."
