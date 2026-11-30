from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from marker_interaction_utils import normalize_gene_symbol


# CONFIGURATION

TARGET_CLUSTERS = tuple(range(1, 8))

INTERACTION_HUB_FRACTION = 0.10

BRIDGE_TOP_N_PER_COMPARISON = 20
MIN_BRIDGE_CENTRALITY_DIFFERENCE = 1.0

ALLOWED_COEXPRESSION_DIRECTORY_PREFIXES = (
    "results_c1_c3_backbone",
    "results_c1_c3_bridge",
    "results_c1_c3_refinement",
    "results_c5_c6_c7_backbone",
    "results_c5_c6_c7_bridge",
    "results_c5_c6_c7_refinement",
)

UPPER_FAMILY = "C1_C3_family"
LOWER_FAMILY = "C5_C6_C7_family"
NO_NETWORK_FAMILY = "none"

MARKER_CLUSTER_TO_FAMILY = {
    "C1": UPPER_FAMILY,
    "C2": NO_NETWORK_FAMILY,
    "C3": UPPER_FAMILY,
    "C4": NO_NETWORK_FAMILY,
    "C5": LOWER_FAMILY,
    "C6": LOWER_FAMILY,
    "C7": LOWER_FAMILY,
}

UPPER_COEXPRESSION_GROUPS = {
    "C1_C3_backbone",
    "C1_core",
    "C3_core",
    "C1_C3_bridge",
}

LOWER_COEXPRESSION_GROUPS = {
    "C5_C6_C7_backbone",
    "C5_core",
    "C6_core",
    "C7_core",
    "C5_C7_bridge",
    "C6_C7_bridge",
}


# GENERAL HELPERS


def _safe_string(
    value: object,
) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if text.lower() in {
        "",
        "nan",
        "none",
        "null",
    }:
        return ""

    return text


def _join_unique(
    values: Iterable[object],
) -> str:
    cleaned = {_safe_string(value) for value in values if _safe_string(value)}

    return ";".join(sorted(cleaned))


def _numeric_max(
    values: pd.Series,
) -> float:
    numeric = pd.to_numeric(
        values,
        errors="coerce",
    )

    if numeric.notna().any():
        return float(numeric.max())

    return np.nan


def _numeric_min(
    values: pd.Series,
) -> float:
    numeric = pd.to_numeric(
        values,
        errors="coerce",
    )

    if numeric.notna().any():
        return float(numeric.min())

    return np.nan


def _looks_like_ensembl(
    value: object,
) -> bool:
    text = _safe_string(value).upper()

    return text.startswith("ENSG")


def _normalize_symbol(
    value: object,
) -> str:
    symbol = normalize_gene_symbol(value)

    if not symbol:
        return ""

    symbol = str(symbol).strip()

    if _looks_like_ensembl(symbol):
        return ""

    return symbol


def _find_first_column(
    dataframe: pd.DataFrame,
    candidates: Iterable[str],
) -> Optional[str]:
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate

    return None


def _find_symbol_column(
    dataframe: pd.DataFrame,
) -> Optional[str]:
    return _find_first_column(
        dataframe,
        (
            "gene_symbol",
            "symbol",
            "gene",
            "gene_name",
        ),
    )


def _cluster_key(
    cluster: int,
) -> str:
    return f"C{int(cluster)}"


def _marker_family(
    marker_cluster: object,
) -> str:
    cluster = _safe_string(marker_cluster)

    return MARKER_CLUSTER_TO_FAMILY.get(
        cluster,
        NO_NETWORK_FAMILY,
    )


def _coexpression_group_family(
    canonical_group: object,
) -> str:
    group = _safe_string(canonical_group)

    if group in UPPER_COEXPRESSION_GROUPS:
        return UPPER_FAMILY

    if group in LOWER_COEXPRESSION_GROUPS:
        return LOWER_FAMILY

    return NO_NETWORK_FAMILY


def _bridge_comparison_family(
    bridge_comparison: object,
) -> str:
    comparison = _safe_string(bridge_comparison)

    if comparison.startswith("C1_C3_"):
        return UPPER_FAMILY

    if comparison.startswith("C5_C7_") or comparison.startswith("C6_C7_"):
        return LOWER_FAMILY

    return NO_NETWORK_FAMILY


def _is_allowed_result_directory(
    directory: Path,
) -> bool:
    return any(
        directory.name.startswith(prefix)
        for prefix in ALLOWED_COEXPRESSION_DIRECTORY_PREFIXES
    )


def _allowed_result_directories(
    results_root: Path,
) -> list[Path]:
    results_root = Path(results_root)

    if not results_root.exists():
        return []

    return sorted(
        directory
        for directory in results_root.iterdir()
        if (directory.is_dir() and _is_allowed_result_directory(directory))
    )


def _prefer_symbol_mapped_files(
    paths: Iterable[Path],
) -> list[Path]:
    """
    Prefer *_with_symbols.csv over a corresponding unmapped file.

    Python 3.8 compatible.
    """
    resolved_paths = sorted({Path(path).resolve() for path in paths})

    mapped_base_paths: set[str] = set()

    suffix = "_with_symbols"

    for path in resolved_paths:
        stem = path.stem

        if stem.endswith(suffix):
            base_stem = stem[: -len(suffix)]

            base_path = path.with_name(base_stem + path.suffix)

            mapped_base_paths.add(str(base_path))

    selected: list[Path] = []

    for path in resolved_paths:
        if path.stem.endswith(suffix):
            selected.append(path)
            continue

        if str(path) in mapped_base_paths:
            continue

        selected.append(path)

    return selected


def _find_csv_files(
    results_root: Path,
    patterns: Iterable[str],
) -> list[Path]:
    found: set[Path] = set()

    for directory in _allowed_result_directories(results_root):
        for pattern in patterns:
            for path in directory.rglob(pattern):
                if path.is_file():
                    found.add(path.resolve())

    return _prefer_symbol_mapped_files(found)


# SELECTED MARKER EVIDENCE


def _select_marker_table_from_gene_sets(
    selected_gene_sets: dict[str, pd.DataFrame],
    cluster: int,
) -> pd.DataFrame:
    key = _cluster_key(cluster)

    if key not in selected_gene_sets:
        raise KeyError(
            f"Selected marker gene set {key} was not found. "
            "The integration must use the selected gene sets returned by "
            "prepare_all_marker_gene_sets()."
        )

    table = selected_gene_sets[key].copy()

    if "gene_symbol" not in table.columns:
        raise ValueError(f"{key} selected marker table has no gene_symbol column.")

    table["gene_symbol"] = table["gene_symbol"].map(_normalize_symbol)

    table = table[table["gene_symbol"] != ""].copy()

    table["marker_cluster"] = key

    table["marker_family"] = _marker_family(key)

    table["is_marker"] = True

    defaults = {
        "ensembl_id": "",
        "log2_fold_change": np.nan,
        "fdr": np.nan,
        "marker_score": np.nan,
        "rank": np.nan,
        "selection_rule": "",
        "passes_primary_thresholds": True,
    }

    for column, default in defaults.items():
        if column not in table.columns:
            table[column] = default

    for column in [
        "log2_fold_change",
        "fdr",
        "marker_score",
        "rank",
    ]:
        table[column] = pd.to_numeric(
            table[column],
            errors="coerce",
        )

    table = (
        table.sort_values(
            [
                "fdr",
                "log2_fold_change",
                "marker_score",
                "rank",
            ],
            ascending=[
                True,
                False,
                False,
                True,
            ],
            na_position="last",
        )
        .drop_duplicates(
            "gene_symbol",
            keep="first",
        )
        .reset_index(drop=True)
    )

    return table[
        [
            "gene_symbol",
            "ensembl_id",
            "marker_cluster",
            "marker_family",
            "log2_fold_change",
            "fdr",
            "marker_score",
            "rank",
            "selection_rule",
            "passes_primary_thresholds",
            "is_marker",
        ]
    ]


def _prepare_selected_marker_evidence(
    selected_gene_sets: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    frames = [
        _select_marker_table_from_gene_sets(
            selected_gene_sets=(selected_gene_sets),
            cluster=cluster,
        )
        for cluster in TARGET_CLUSTERS
    ]

    markers = pd.concat(
        frames,
        ignore_index=True,
    )

    markers = (
        markers.sort_values(
            [
                "marker_cluster",
                "fdr",
                "log2_fold_change",
                "marker_score",
            ],
            ascending=[
                True,
                True,
                False,
                False,
            ],
            na_position="last",
        )
        .drop_duplicates(
            [
                "gene_symbol",
                "marker_cluster",
            ],
            keep="first",
        )
        .reset_index(drop=True)
    )

    if len(markers) > 700:
        raise ValueError(
            "Selected marker integration contains more than 700 "
            f"subtype-specific rows: {len(markers)}. "
            "Full marker-statistics tables may have been passed instead "
            "of the selected top-marker gene sets."
        )

    return markers


# INTERACTION-NETWORK EVIDENCE


def _interaction_source_cluster(
    row: pd.Series,
    network_name: str,
) -> str:
    source_cluster = _safe_string(
        row.get(
            "source_cluster",
            "",
        )
    )

    if source_cluster:
        return source_cluster

    source_clusters = _safe_string(
        row.get(
            "source_clusters",
            "",
        )
    )

    if source_clusters:
        parsed = [
            value.strip() for value in source_clusters.split(";") if value.strip()
        ]

        if len(parsed) == 1:
            return parsed[0]

    if network_name.startswith("C") and network_name[1:].isdigit():
        return network_name

    return ""


def _prepare_interaction_evidence(
    topology_results: dict[
        str,
        dict[str, object],
    ],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    valid_clusters = {_cluster_key(cluster) for cluster in TARGET_CLUSTERS}

    for (
        network_name,
        result,
    ) in topology_results.items():
        metrics = result.get("node_metrics")

        if (
            not isinstance(
                metrics,
                pd.DataFrame,
            )
            or metrics.empty
        ):
            continue

        if "gene_symbol" not in metrics.columns:
            continue

        metrics = metrics.copy()

        metrics["gene_symbol"] = metrics["gene_symbol"].map(_normalize_symbol)

        metrics = metrics[metrics["gene_symbol"] != ""].copy()

        numeric_defaults = {
            "degree": 0.0,
            "weighted_degree": 0.0,
            "betweenness": 0.0,
            "combined_topology_score": 0.0,
            "component_size": 0.0,
            "community": 0.0,
        }

        for (
            column,
            default,
        ) in numeric_defaults.items():
            if column not in metrics.columns:
                metrics[column] = default

            metrics[column] = pd.to_numeric(
                metrics[column],
                errors="coerce",
            ).fillna(default)

        metrics["interaction_source_cluster"] = metrics.apply(
            lambda row: _interaction_source_cluster(
                row=row,
                network_name=network_name,
            ),
            axis=1,
        )

        metrics = metrics[
            metrics["interaction_source_cluster"].isin(valid_clusters)
        ].copy()

        connected = metrics[metrics["degree"] > 0].copy()

        metrics["is_interaction_hub_in_network"] = False

        if not connected.empty:
            number_of_hubs = max(
                1,
                int(np.ceil(len(connected) * INTERACTION_HUB_FRACTION)),
            )

            top_hub_rows = connected.sort_values(
                [
                    "combined_topology_score",
                    "component_size",
                    "weighted_degree",
                    "betweenness",
                    "degree",
                ],
                ascending=[
                    False,
                    False,
                    False,
                    False,
                    False,
                ],
            ).head(number_of_hubs)

            hub_genes = set(top_hub_rows["gene_symbol"])

            metrics["is_interaction_hub_in_network"] = metrics["gene_symbol"].isin(
                hub_genes
            )

        metrics["interaction_network"] = network_name

        frames.append(
            metrics[
                [
                    "gene_symbol",
                    "interaction_source_cluster",
                    "interaction_network",
                    "degree",
                    "weighted_degree",
                    "betweenness",
                    "combined_topology_score",
                    "component_size",
                    "community",
                    "is_interaction_hub_in_network",
                ]
            ].copy()
        )

    if not frames:
        return pd.DataFrame(
            columns=[
                "gene_symbol",
                "interaction_source_cluster",
                "interaction_networks",
                "interaction_degree",
                "interaction_weighted_degree",
                "interaction_betweenness",
                "combined_topology_score",
                "interaction_component_size",
                "interaction_communities",
                "is_interaction_hub",
            ]
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    aggregated = combined.groupby(
        [
            "gene_symbol",
            "interaction_source_cluster",
        ],
        as_index=False,
    ).agg(
        interaction_networks=(
            "interaction_network",
            _join_unique,
        ),
        interaction_degree=(
            "degree",
            "max",
        ),
        interaction_weighted_degree=(
            "weighted_degree",
            "max",
        ),
        interaction_betweenness=(
            "betweenness",
            "max",
        ),
        combined_topology_score=(
            "combined_topology_score",
            "max",
        ),
        interaction_component_size=(
            "component_size",
            "max",
        ),
        interaction_communities=(
            "community",
            lambda values: _join_unique(
                [int(value) for value in values if (pd.notna(value) and int(value) > 0)]
            ),
        ),
        is_interaction_hub=(
            "is_interaction_hub_in_network",
            "max",
        ),
    )

    aggregated["is_interaction_hub"] = (
        aggregated["is_interaction_hub"].fillna(False).astype(bool)
    )

    return aggregated


# CO-EXPRESSION EVIDENCE


def _canonical_coexpression_group(
    path: Path,
    results_root: Path,
) -> str:
    try:
        relative_path = path.resolve().relative_to(Path(results_root).resolve())

        full_text = "/".join(part.lower() for part in relative_path.parts)

    except ValueError:
        full_text = str(path).lower()

    if "results_c1_c3_backbone" in full_text:
        return "C1_C3_backbone"

    if "c1_reference" in full_text or "c1_core" in full_text:
        return "C1_core"

    if "c3_reference" in full_text or "c3_core" in full_text:
        return "C3_core"

    if "c1_c3_bridge" in full_text:
        return "C1_C3_bridge"

    if "results_c5_c6_c7_backbone" in full_text:
        return "C5_C6_C7_backbone"

    if "c5_core" in full_text:
        return "C5_core"

    if "c6_core" in full_text:
        return "C6_core"

    if "c7_core" in full_text:
        return "C7_core"

    if "c5_c7_bridge" in full_text:
        return "C5_C7_bridge"

    if "c6_c7_bridge" in full_text:
        return "C6_C7_bridge"

    return ""


def load_coexpression_hubs(
    coexpression_results_dir: Path,
) -> pd.DataFrame:
    files = _find_csv_files(
        results_root=(coexpression_results_dir),
        patterns=(
            "*top_hubs_per_module_with_symbols.csv",
            "*top_hubs_with_symbols.csv",
            "*top_hubs_per_module.csv",
            "*top_hubs.csv",
        ),
    )

    rows: list[dict[str, object]] = []

    for path in files:
        canonical_group = _canonical_coexpression_group(
            path=path,
            results_root=(coexpression_results_dir),
        )

        if not canonical_group:
            continue

        coexpression_family = _coexpression_group_family(canonical_group)

        if coexpression_family == NO_NETWORK_FAMILY:
            continue

        try:
            dataframe = pd.read_csv(path)

        except Exception as error:
            print(
                "  Skipping unreadable co-expression file: "
                f"{path}\n"
                f"  Reason: {error}"
            )
            continue

        symbol_column = _find_symbol_column(dataframe)

        if symbol_column is None:
            continue

        weighted_column = _find_first_column(
            dataframe,
            (
                "weighted_degree",
                "hub_weighted_degree",
                "k_within",
            ),
        )

        degree_column = _find_first_column(
            dataframe,
            (
                "degree",
                "hub_degree",
            ),
        )

        module_column = _find_first_column(
            dataframe,
            (
                "module",
                "community",
                "module_id",
            ),
        )

        for _, row in dataframe.iterrows():
            gene_symbol = _normalize_symbol(row[symbol_column])

            if not gene_symbol:
                continue

            if weighted_column:
                weighted_degree = pd.to_numeric(
                    pd.Series([row[weighted_column]]),
                    errors="coerce",
                ).iloc[0]
            else:
                weighted_degree = np.nan

            if degree_column:
                degree = pd.to_numeric(
                    pd.Series([row[degree_column]]),
                    errors="coerce",
                ).iloc[0]
            else:
                degree = np.nan

            module = row[module_column] if module_column else np.nan

            rows.append(
                {
                    "gene_symbol": gene_symbol,
                    "coexpression_group": (canonical_group),
                    "coexpression_family": (coexpression_family),
                    "coexpression_module": (module),
                    "coexpression_weighted_degree": (weighted_degree),
                    "coexpression_degree": (degree),
                    "coexpression_source_file": (str(path)),
                }
            )

    output_columns = [
        "gene_symbol",
        "coexpression_group",
        "coexpression_family",
        "coexpression_module",
        "coexpression_weighted_degree",
        "coexpression_degree",
        "coexpression_source_file",
    ]

    if not rows:
        return pd.DataFrame(columns=output_columns)

    hubs = pd.DataFrame(rows)

    hubs = (
        hubs.sort_values(
            [
                "gene_symbol",
                "coexpression_family",
                "coexpression_group",
                "coexpression_module",
                "coexpression_weighted_degree",
                "coexpression_degree",
            ],
            ascending=[
                True,
                True,
                True,
                True,
                False,
                False,
            ],
            na_position="last",
        )
        .drop_duplicates(
            [
                "gene_symbol",
                "coexpression_family",
                "coexpression_group",
                "coexpression_module",
            ],
            keep="first",
        )
        .reset_index(drop=True)
    )

    return hubs[output_columns]


def _aggregate_coexpression_hubs(
    hubs: pd.DataFrame,
) -> pd.DataFrame:
    output_columns = [
        "gene_symbol",
        "evidence_family",
        "coexpression_groups",
        "coexpression_modules",
        "max_coexpression_weighted_degree",
        "max_coexpression_degree",
        "n_coexpression_groups",
        "coexpression_source_files",
        "is_coexpression_hub",
    ]

    if hubs.empty:
        return pd.DataFrame(columns=output_columns)

    result = hubs.groupby(
        [
            "gene_symbol",
            "coexpression_family",
        ],
        as_index=False,
    ).agg(
        coexpression_groups=(
            "coexpression_group",
            _join_unique,
        ),
        coexpression_modules=(
            "coexpression_module",
            _join_unique,
        ),
        max_coexpression_weighted_degree=(
            "coexpression_weighted_degree",
            _numeric_max,
        ),
        max_coexpression_degree=(
            "coexpression_degree",
            _numeric_max,
        ),
        n_coexpression_groups=(
            "coexpression_group",
            "nunique",
        ),
        coexpression_source_files=(
            "coexpression_source_file",
            _join_unique,
        ),
    )

    result = result.rename(columns={"coexpression_family": ("evidence_family")})

    result["is_coexpression_hub"] = True

    return result[output_columns]


# BRIDGE-CENTRALITY EVIDENCE


def _canonical_bridge_comparison(
    path: Path,
) -> str:
    stem = path.stem

    for suffix in (
        "_hub_comparison_with_symbols",
        "_hub_comparison",
    ):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]

    normalized = stem.lower().replace(
        "-",
        "_",
    )

    path_text = str(path).lower()

    if "bridge" not in normalized:
        return ""

    # Exclude bridge-versus-bridge comparisons.
    if normalized.count("bridge") > 1:
        return ""

    if "results_c1_c3" in path_text:
        upper_mapping = {
            "bridge_vs_c1": ("C1_C3_bridge_vs_C1"),
            "c1_c3_bridge_vs_c1": ("C1_C3_bridge_vs_C1"),
            "c1_c3_bridge_vs_c1_core": ("C1_C3_bridge_vs_C1"),
            "bridge_vs_c3": ("C1_C3_bridge_vs_C3"),
            "c1_c3_bridge_vs_c3": ("C1_C3_bridge_vs_C3"),
            "c1_c3_bridge_vs_c3_core": ("C1_C3_bridge_vs_C3"),
        }

        return upper_mapping.get(
            normalized,
            "",
        )

    if "results_c5_c6_c7" in path_text:
        lower_mapping = {
            "c5_c7_bridge_vs_c5_core": ("C5_C7_bridge_vs_C5"),
            "c5_c7_bridge_vs_c5": ("C5_C7_bridge_vs_C5"),
            "c5_c7_bridge_vs_c7_core": ("C5_C7_bridge_vs_C7"),
            "c5_c7_bridge_vs_c7": ("C5_C7_bridge_vs_C7"),
            "c6_c7_bridge_vs_c6_core": ("C6_C7_bridge_vs_C6"),
            "c6_c7_bridge_vs_c6": ("C6_C7_bridge_vs_C6"),
            "c6_c7_bridge_vs_c7_core": ("C6_C7_bridge_vs_C7"),
            "c6_c7_bridge_vs_c7": ("C6_C7_bridge_vs_C7"),
        }

        return lower_mapping.get(
            normalized,
            "",
        )

    return ""


def load_bridge_centrality(
    coexpression_results_dir: Path,
) -> pd.DataFrame:
    files = _find_csv_files(
        results_root=(coexpression_results_dir),
        patterns=(
            "*hub_comparison_with_symbols.csv",
            "*hub_comparison.csv",
        ),
    )

    all_rows: list[pd.DataFrame] = []

    for path in files:
        canonical_name = _canonical_bridge_comparison(path)

        if not canonical_name:
            continue

        bridge_family = _bridge_comparison_family(canonical_name)

        if bridge_family == NO_NETWORK_FAMILY:
            continue

        try:
            dataframe = pd.read_csv(path)

        except Exception as error:
            print(
                "  Skipping unreadable bridge file: " f"{path}\n" f"  Reason: {error}"
            )
            continue

        symbol_column = _find_symbol_column(dataframe)

        difference_column = _find_first_column(
            dataframe,
            (
                "weighted_degree_diff",
                "weighted_degree_difference",
                "delta_weighted_degree",
                "weighted_degree_shift",
            ),
        )

        if symbol_column is None or difference_column is None:
            continue

        temporary = dataframe[
            [
                symbol_column,
                difference_column,
            ]
        ].copy()

        temporary.columns = [
            "gene_symbol",
            "bridge_centrality_difference",
        ]

        temporary["gene_symbol"] = temporary["gene_symbol"].map(_normalize_symbol)

        temporary["bridge_centrality_difference"] = pd.to_numeric(
            temporary["bridge_centrality_difference"],
            errors="coerce",
        )

        temporary = temporary[
            (temporary["gene_symbol"] != "")
            & temporary["bridge_centrality_difference"].notna()
        ].copy()

        temporary["bridge_comparison"] = canonical_name

        temporary["bridge_family"] = bridge_family

        temporary["bridge_source_file"] = str(path)

        all_rows.append(temporary)

    output_columns = [
        "bridge_family",
        "bridge_comparison",
        "gene_symbol",
        "bridge_centrality_difference",
        "bridge_source_files",
        "bridge_rank",
        "qualifies_as_bridge_central",
    ]

    if not all_rows:
        return pd.DataFrame(columns=output_columns)

    bridge = pd.concat(
        all_rows,
        ignore_index=True,
    )

    # Collapse duplicate bridge/refinement copies.
    bridge = bridge.groupby(
        [
            "bridge_family",
            "bridge_comparison",
            "gene_symbol",
        ],
        as_index=False,
    ).agg(
        bridge_centrality_difference=(
            "bridge_centrality_difference",
            "max",
        ),
        bridge_source_files=(
            "bridge_source_file",
            _join_unique,
        ),
    )

    processed_frames: list[pd.DataFrame] = []

    for (
        bridge_family,
        comparison,
    ), subset in bridge.groupby(
        [
            "bridge_family",
            "bridge_comparison",
        ],
        sort=True,
    ):
        subset = subset.copy()

        subset = subset[
            subset["bridge_centrality_difference"] >= MIN_BRIDGE_CENTRALITY_DIFFERENCE
        ].copy()

        if subset.empty:
            continue

        subset = subset.sort_values(
            [
                "bridge_centrality_difference",
                "gene_symbol",
            ],
            ascending=[
                False,
                True,
            ],
        ).reset_index(drop=True)

        subset["bridge_rank"] = np.arange(
            1,
            len(subset) + 1,
        )

        subset["qualifies_as_bridge_central"] = (
            subset["bridge_rank"] <= BRIDGE_TOP_N_PER_COMPARISON
        )

        processed_frames.append(subset)

    if not processed_frames:
        return pd.DataFrame(columns=output_columns)

    result = pd.concat(
        processed_frames,
        ignore_index=True,
    )

    return result[output_columns]


def _aggregate_bridge_centrality(
    bridge: pd.DataFrame,
) -> pd.DataFrame:
    output_columns = [
        "gene_symbol",
        "evidence_family",
        "all_bridge_comparisons",
        "qualified_bridge_comparisons",
        "max_positive_bridge_centrality",
        "best_bridge_rank",
        "n_qualified_bridge_comparisons",
        "bridge_source_files",
        "is_bridge_central",
    ]

    if bridge.empty:
        return pd.DataFrame(columns=output_columns)

    all_summary = bridge.groupby(
        [
            "gene_symbol",
            "bridge_family",
        ],
        as_index=False,
    ).agg(
        all_bridge_comparisons=(
            "bridge_comparison",
            _join_unique,
        ),
        max_positive_bridge_centrality=(
            "bridge_centrality_difference",
            _numeric_max,
        ),
        best_bridge_rank=(
            "bridge_rank",
            _numeric_min,
        ),
        bridge_source_files=(
            "bridge_source_files",
            _join_unique,
        ),
    )

    all_summary = all_summary.rename(columns={"bridge_family": ("evidence_family")})

    qualified = bridge[bridge["qualifies_as_bridge_central"].fillna(False)].copy()

    if qualified.empty:
        all_summary["qualified_bridge_comparisons"] = ""

        all_summary["n_qualified_bridge_comparisons"] = 0

        all_summary["is_bridge_central"] = False

        return all_summary[output_columns]

    qualified_summary = qualified.groupby(
        [
            "gene_symbol",
            "bridge_family",
        ],
        as_index=False,
    ).agg(
        qualified_bridge_comparisons=(
            "bridge_comparison",
            _join_unique,
        ),
        n_qualified_bridge_comparisons=(
            "bridge_comparison",
            "nunique",
        ),
    )

    qualified_summary = qualified_summary.rename(
        columns={"bridge_family": ("evidence_family")}
    )

    result = all_summary.merge(
        qualified_summary,
        on=[
            "gene_symbol",
            "evidence_family",
        ],
        how="left",
    )

    result["qualified_bridge_comparisons"] = result[
        "qualified_bridge_comparisons"
    ].fillna("")

    result["n_qualified_bridge_comparisons"] = (
        result["n_qualified_bridge_comparisons"].fillna(0).astype(int)
    )

    result["is_bridge_central"] = result["n_qualified_bridge_comparisons"] > 0

    return result[output_columns]


# FINAL INTEGRATION


def _marker_strength_percentile(
    dataframe: pd.DataFrame,
) -> pd.Series:
    scores = pd.to_numeric(
        dataframe["marker_score"],
        errors="coerce",
    ).fillna(0.0)

    return scores.groupby(dataframe["marker_cluster"]).rank(
        pct=True,
        method="average",
    )


def integrate_marker_and_coexpression_results(
    selected_gene_sets: dict[
        str,
        pd.DataFrame,
    ],
    topology_results: dict[
        str,
        dict[str, object],
    ],
    coexpression_results_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    markers = _prepare_selected_marker_evidence(selected_gene_sets=(selected_gene_sets))

    interactions = _prepare_interaction_evidence(topology_results=(topology_results))

    raw_coexpression = load_coexpression_hubs(
        coexpression_results_dir=(coexpression_results_dir)
    )

    coexpression = _aggregate_coexpression_hubs(hubs=raw_coexpression)

    raw_bridge = load_bridge_centrality(
        coexpression_results_dir=(coexpression_results_dir)
    )

    bridge = _aggregate_bridge_centrality(bridge=raw_bridge)

    # Match interaction evidence by exact subtype source.
    integrated = markers.merge(
        interactions,
        left_on=[
            "gene_symbol",
            "marker_cluster",
        ],
        right_on=[
            "gene_symbol",
            "interaction_source_cluster",
        ],
        how="left",
    )

    integrated = integrated.drop(
        columns=[
            "interaction_source_cluster",
        ],
        errors="ignore",
    )

    # Match co-expression evidence by marker family.
    integrated = integrated.merge(
        coexpression,
        left_on=[
            "gene_symbol",
            "marker_family",
        ],
        right_on=[
            "gene_symbol",
            "evidence_family",
        ],
        how="left",
    )

    integrated = integrated.drop(
        columns=[
            "evidence_family",
        ],
        errors="ignore",
    )

    # Match bridge evidence by marker family.
    integrated = integrated.merge(
        bridge,
        left_on=[
            "gene_symbol",
            "marker_family",
        ],
        right_on=[
            "gene_symbol",
            "evidence_family",
        ],
        how="left",
    )

    integrated = integrated.drop(
        columns=[
            "evidence_family",
        ],
        errors="ignore",
    )

    string_columns = [
        "interaction_networks",
        "interaction_communities",
        "coexpression_groups",
        "coexpression_modules",
        "coexpression_source_files",
        "all_bridge_comparisons",
        "qualified_bridge_comparisons",
        "bridge_source_files",
    ]

    for column in string_columns:
        if column not in integrated.columns:
            integrated[column] = ""

        integrated[column] = integrated[column].fillna("").astype(str)

    numeric_columns = [
        "interaction_degree",
        "interaction_weighted_degree",
        "interaction_betweenness",
        "combined_topology_score",
        "interaction_component_size",
        "max_coexpression_weighted_degree",
        "max_coexpression_degree",
        "n_coexpression_groups",
        "max_positive_bridge_centrality",
        "best_bridge_rank",
        "n_qualified_bridge_comparisons",
    ]

    for column in numeric_columns:
        if column not in integrated.columns:
            integrated[column] = 0.0

        integrated[column] = pd.to_numeric(
            integrated[column],
            errors="coerce",
        ).fillna(0.0)

    boolean_columns = [
        "is_marker",
        "is_interaction_hub",
        "is_coexpression_hub",
        "is_bridge_central",
    ]

    for column in boolean_columns:
        if column not in integrated.columns:
            integrated[column] = False

        integrated[column] = integrated[column].fillna(False).astype(bool)

    integrated["has_interaction_connection"] = integrated["interaction_degree"] > 0

    integrated["has_family_matched_coexpression"] = integrated["is_coexpression_hub"]

    integrated["has_family_matched_bridge"] = integrated["is_bridge_central"]

    integrated["family_specific_evidence_allowed"] = (
        integrated["marker_family"] != NO_NETWORK_FAMILY
    )

    # C2 and C4 must never receive family-specific network evidence.
    invalid_c2_c4_rows = integrated[
        (
            integrated["marker_cluster"].isin(
                [
                    "C2",
                    "C4",
                ]
            )
        )
        & (integrated["is_coexpression_hub"] | integrated["is_bridge_central"])
    ]

    if not invalid_c2_c4_rows.empty:
        raise ValueError(
            "C2 or C4 markers received family-specific co-expression "
            "or bridge evidence. Family matching failed."
        )

    integrated["marker_strength_percentile"] = _marker_strength_percentile(integrated)

    integrated["n_evidence_layers"] = (
        integrated[
            [
                "is_marker",
                "is_interaction_hub",
                "is_coexpression_hub",
                "is_bridge_central",
            ]
        ]
        .astype(int)
        .sum(axis=1)
    )

    inverse_bridge_rank = (
        1.0
        / integrated["best_bridge_rank"].replace(
            0,
            np.nan,
        )
    ).fillna(0.0)

    integrated["combined_evidence_score"] = (
        integrated["marker_strength_percentile"]
        + integrated["is_interaction_hub"].astype(float)
        + integrated["is_coexpression_hub"].astype(float)
        + integrated["is_bridge_central"].astype(float)
        + integrated["combined_topology_score"]
        + (integrated["is_bridge_central"].astype(float) * inverse_bridge_rank)
    )

    integrated = integrated.sort_values(
        [
            "n_evidence_layers",
            "combined_evidence_score",
            "is_interaction_hub",
            "is_bridge_central",
            "is_coexpression_hub",
            "fdr",
            "log2_fold_change",
        ],
        ascending=[
            False,
            False,
            False,
            False,
            False,
            True,
            False,
        ],
        na_position="last",
    ).reset_index(drop=True)

    integrated["integrated_rank"] = np.arange(
        1,
        len(integrated) + 1,
    )

    # -------------------------------------------------------------------------
    # Gene-level summary
    # -------------------------------------------------------------------------

    gene_level = (
        integrated.sort_values(
            [
                "gene_symbol",
                "n_evidence_layers",
                "combined_evidence_score",
                "fdr",
            ],
            ascending=[
                True,
                False,
                False,
                True,
            ],
        )
        .groupby(
            "gene_symbol",
            as_index=False,
        )
        .agg(
            best_marker_cluster=(
                "marker_cluster",
                "first",
            ),
            marker_clusters=(
                "marker_cluster",
                _join_unique,
            ),
            marker_family=(
                "marker_family",
                "first",
            ),
            ensembl_id=(
                "ensembl_id",
                "first",
            ),
            best_log2_fold_change=(
                "log2_fold_change",
                _numeric_max,
            ),
            best_fdr=(
                "fdr",
                _numeric_min,
            ),
            best_marker_score=(
                "marker_score",
                _numeric_max,
            ),
            interaction_networks=(
                "interaction_networks",
                _join_unique,
            ),
            interaction_degree=(
                "interaction_degree",
                "max",
            ),
            interaction_weighted_degree=(
                "interaction_weighted_degree",
                "max",
            ),
            interaction_betweenness=(
                "interaction_betweenness",
                "max",
            ),
            combined_topology_score=(
                "combined_topology_score",
                "max",
            ),
            is_interaction_hub=(
                "is_interaction_hub",
                "max",
            ),
            coexpression_groups=(
                "coexpression_groups",
                _join_unique,
            ),
            coexpression_modules=(
                "coexpression_modules",
                _join_unique,
            ),
            max_coexpression_weighted_degree=(
                "max_coexpression_weighted_degree",
                "max",
            ),
            n_coexpression_groups=(
                "n_coexpression_groups",
                "max",
            ),
            is_coexpression_hub=(
                "is_coexpression_hub",
                "max",
            ),
            qualified_bridge_comparisons=(
                "qualified_bridge_comparisons",
                _join_unique,
            ),
            max_positive_bridge_centrality=(
                "max_positive_bridge_centrality",
                "max",
            ),
            best_bridge_rank=(
                "best_bridge_rank",
                lambda values: (
                    pd.to_numeric(
                        values,
                        errors="coerce",
                    )
                    .replace(
                        0,
                        np.nan,
                    )
                    .min()
                ),
            ),
            n_qualified_bridge_comparisons=(
                "n_qualified_bridge_comparisons",
                "max",
            ),
            is_bridge_central=(
                "is_bridge_central",
                "max",
            ),
            n_evidence_layers=(
                "n_evidence_layers",
                "max",
            ),
            combined_evidence_score=(
                "combined_evidence_score",
                "max",
            ),
        )
    )

    gene_level = gene_level.sort_values(
        [
            "n_evidence_layers",
            "combined_evidence_score",
            "is_interaction_hub",
            "is_bridge_central",
            "is_coexpression_hub",
            "best_fdr",
        ],
        ascending=[
            False,
            False,
            False,
            False,
            False,
            True,
        ],
        na_position="last",
    ).reset_index(drop=True)

    gene_level["integrated_rank"] = np.arange(
        1,
        len(gene_level) + 1,
    )

    multi_evidence = gene_level[gene_level["n_evidence_layers"] >= 2].copy()

    summary = pd.DataFrame(
        [
            {
                "metric": ("selected_subtype_specific_rows"),
                "value": int(len(integrated)),
            },
            {
                "metric": ("selected_unique_genes"),
                "value": int(integrated["gene_symbol"].nunique()),
            },
            {
                "metric": ("genes_selected_for_multiple_subtypes"),
                "value": int((gene_level["marker_clusters"].str.count(";") >= 1).sum()),
            },
            {
                "metric": ("upper_family_marker_genes"),
                "value": int((gene_level["marker_family"] == UPPER_FAMILY).sum()),
            },
            {
                "metric": ("lower_family_marker_genes"),
                "value": int((gene_level["marker_family"] == LOWER_FAMILY).sum()),
            },
            {
                "metric": ("markers_without_family_network"),
                "value": int((gene_level["marker_family"] == NO_NETWORK_FAMILY).sum()),
            },
            {
                "metric": ("unique_interaction_hub_genes"),
                "value": int(gene_level["is_interaction_hub"].sum()),
            },
            {
                "metric": ("family_matched_coexpression_genes"),
                "value": int(gene_level["is_coexpression_hub"].sum()),
            },
            {
                "metric": ("family_matched_bridge_genes"),
                "value": int(gene_level["is_bridge_central"].sum()),
            },
            {
                "metric": ("four_layer_genes"),
                "value": int((gene_level["n_evidence_layers"] == 4).sum()),
            },
            {
                "metric": ("three_or_more_layer_genes"),
                "value": int((gene_level["n_evidence_layers"] >= 3).sum()),
            },
            {
                "metric": ("bridge_top_n_per_comparison"),
                "value": int(BRIDGE_TOP_N_PER_COMPARISON),
            },
            {
                "metric": ("minimum_bridge_difference"),
                "value": float(MIN_BRIDGE_CENTRALITY_DIFFERENCE),
            },
            {
                "metric": ("interaction_hub_fraction"),
                "value": float(INTERACTION_HUB_FRACTION),
            },
        ]
    )

    # -------------------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------------------

    markers.to_csv(
        output_dir / "selected_marker_evidence.csv",
        index=False,
    )

    raw_coexpression.to_csv(
        output_dir / "filtered_coexpression_hub_evidence.csv",
        index=False,
    )

    raw_bridge.to_csv(
        output_dir / "canonical_bridge_comparison_evidence.csv",
        index=False,
    )

    integrated.to_csv(
        output_dir / "integrated_subtype_specific_evidence.csv",
        index=False,
    )

    gene_level.to_csv(
        output_dir / "integrated_gene_level_summary.csv",
        index=False,
    )

    gene_level.to_csv(
        output_dir / "integrated_gene_evidence.csv",
        index=False,
    )

    multi_evidence.to_csv(
        output_dir / "multi_evidence_candidates.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "integration_summary.csv",
        index=False,
    )

    family_matching_diagnostic = integrated[
        [
            "gene_symbol",
            "marker_cluster",
            "marker_family",
            "coexpression_groups",
            "is_coexpression_hub",
            "qualified_bridge_comparisons",
            "is_bridge_central",
            "interaction_networks",
            "is_interaction_hub",
            "n_evidence_layers",
        ]
    ].copy()

    family_matching_diagnostic.to_csv(
        output_dir / "family_matched_evidence_diagnostic.csv",
        index=False,
    )

    print("  Family-matched integration complete.")

    print(
        "    selected subtype-specific rows:",
        len(integrated),
    )

    print(
        "    selected unique genes:",
        integrated["gene_symbol"].nunique(),
    )

    print(
        "    unique interaction hubs:",
        int(gene_level["is_interaction_hub"].sum()),
    )

    print(
        "    family-matched co-expression hubs:",
        int(gene_level["is_coexpression_hub"].sum()),
    )

    print(
        "    family-matched bridge-central genes:",
        int(gene_level["is_bridge_central"].sum()),
    )

    print(
        "    three-or-more-layer genes:",
        int((gene_level["n_evidence_layers"] >= 3).sum()),
    )

    return gene_level


def load_saved_integrated_results(
    output_dir: Path,
) -> pd.DataFrame:
    output_dir = Path(output_dir)

    preferred_path = output_dir / "integrated_gene_level_summary.csv"

    fallback_path = output_dir / "integrated_gene_evidence.csv"

    if preferred_path.exists():
        return pd.read_csv(preferred_path)

    if fallback_path.exists():
        return pd.read_csv(fallback_path)

    raise FileNotFoundError(
        "No saved integration table was found.\n"
        f"Expected: {preferred_path}\n"
        f"or: {fallback_path}"
    )
