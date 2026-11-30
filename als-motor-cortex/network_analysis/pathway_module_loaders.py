from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from pathway_module_utils import (
    CLUSTER_LABELS,
    TARGET_CLUSTERS,
    find_column,
    normalize_gene_symbol,
    normalize_pathway_name,
)


def find_pathway_summary_file(
    results_root: Path,
) -> Path:
    """
    Find the representative pathway-by-cluster summary file shown in
    representative_pathway_cluster_plots.
    """
    preferred_directory = results_root / "representative_pathway_cluster_plots"

    candidates: List[Path] = []

    if preferred_directory.exists():
        candidates.extend(
            sorted(preferred_directory.glob("representative_pathways_cluster_sum*.csv"))
        )

        candidates.extend(sorted(preferred_directory.glob("*.csv")))

    candidates.extend(
        sorted(results_root.rglob("representative_pathways_cluster_sum*.csv"))
    )

    candidates = list(dict.fromkeys(candidates))

    for path in candidates:
        try:
            dataframe = pd.read_csv(
                path,
                nrows=5,
            )
        except Exception:
            continue

        required_columns = {
            "pathway",
            "cluster",
            "mean",
        }

        if required_columns.issubset(set(dataframe.columns)):
            return path

    raise FileNotFoundError(
        "Could not locate the representative pathway cluster-summary "
        f"CSV under {results_root}."
    )


def load_pathway_activity_summary(
    results_root: Path,
) -> Tuple[pd.DataFrame, Path]:
    path = find_pathway_summary_file(results_root)

    dataframe = pd.read_csv(path)

    pathway_column = find_column(
        dataframe,
        ["pathway", "pathway_name", "term"],
    )

    cluster_column = find_column(
        dataframe,
        ["cluster", "subtype", "group"],
    )

    mean_column = find_column(
        dataframe,
        ["mean", "mean_score", "average"],
    )

    dataframe = dataframe.rename(
        columns={
            pathway_column: "pathway",
            cluster_column: "cluster",
            mean_column: "mean",
        }
    )

    dataframe["pathway"] = dataframe["pathway"].map(normalize_pathway_name)

    dataframe["cluster"] = pd.to_numeric(
        dataframe["cluster"],
        errors="coerce",
    )

    dataframe["mean"] = pd.to_numeric(
        dataframe["mean"],
        errors="coerce",
    )

    dataframe = dataframe[dataframe["cluster"].isin(TARGET_CLUSTERS)].copy()

    dataframe = dataframe.dropna(
        subset=[
            "pathway",
            "cluster",
            "mean",
        ]
    )

    dataframe["cluster"] = dataframe["cluster"].astype(int)

    duplicate_counts = dataframe.groupby(
        [
            "pathway",
            "cluster",
        ]
    ).size()

    if (duplicate_counts > 1).any():
        dataframe = dataframe.groupby(
            [
                "pathway",
                "cluster",
            ],
            as_index=False,
        ).agg(
            mean=("mean", "mean"),
            n=("n", "sum") if "n" in dataframe.columns else ("mean", "size"),
        )

    return dataframe, path


def derive_pathway_specificity(
    pathway_summary: pd.DataFrame,
    top_n_per_cluster: int,
    require_positive_specificity: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate one-versus-rest pathway specificity using cluster means.

    specificity = cluster mean - mean of the other six cluster means
    """
    pivot = pathway_summary.pivot_table(
        index="pathway",
        columns="cluster",
        values="mean",
        aggfunc="mean",
    )

    for cluster in TARGET_CLUSTERS:
        if cluster not in pivot.columns:
            pivot[cluster] = pd.NA

    pivot = pivot[list(TARGET_CLUSTERS)]

    rows: List[Dict[str, object]] = []

    for pathway, values in pivot.iterrows():
        for cluster in TARGET_CLUSTERS:
            cluster_mean = values.get(cluster)

            other_values = values.drop(labels=[cluster]).dropna()

            if pd.isna(cluster_mean):
                continue

            if other_values.empty:
                continue

            other_mean = float(other_values.mean())

            other_maximum = float(other_values.max())

            specificity = float(cluster_mean) - other_mean

            margin_over_next = float(cluster_mean) - other_maximum

            rows.append(
                {
                    "pathway": pathway,
                    "cluster": cluster,
                    "cluster_label": (CLUSTER_LABELS[cluster]),
                    "cluster_mean": float(cluster_mean),
                    "other_cluster_mean": (other_mean),
                    "specificity_score": (specificity),
                    "margin_over_best_other": (margin_over_next),
                    "is_highest_cluster": bool(float(cluster_mean) >= other_maximum),
                }
            )

    specificity_table = pd.DataFrame(rows)

    specificity_table = specificity_table.sort_values(
        [
            "cluster",
            "specificity_score",
            "cluster_mean",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    )

    selected_frames: List[pd.DataFrame] = []

    for cluster in TARGET_CLUSTERS:
        subset = specificity_table[specificity_table["cluster"] == cluster].copy()

        subset = subset[subset["is_highest_cluster"]]

        if require_positive_specificity:
            subset = subset[subset["specificity_score"] > 0]

        subset = subset.head(top_n_per_cluster)

        subset["pathway_rank"] = range(
            1,
            len(subset) + 1,
        )

        selected_frames.append(subset)

    if selected_frames:
        selected = pd.concat(
            selected_frames,
            ignore_index=True,
        )
    else:
        selected = pd.DataFrame(
            columns=list(specificity_table.columns) + ["pathway_rank"]
        )

    return specificity_table, selected


def load_reactome_gmt(
    gmt_path: Path,
) -> Dict[str, Set[str]]:
    if not gmt_path.exists():
        raise FileNotFoundError(f"Reactome GMT file does not exist: {gmt_path}")

    gene_sets: Dict[str, Set[str]] = {}

    with gmt_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            line = line.rstrip("\n")

            if not line:
                continue

            parts = line.split("\t")

            if len(parts) < 3:
                continue

            pathway = normalize_pathway_name(parts[0])

            genes = {normalize_gene_symbol(gene) for gene in parts[2:]}

            genes.discard("")

            if not pathway or not genes:
                continue

            if pathway not in gene_sets:
                gene_sets[pathway] = set()

            gene_sets[pathway].update(genes)

    if not gene_sets:
        raise ValueError(f"No pathway gene sets were parsed from {gmt_path}")

    return gene_sets


def _infer_coexpression_network_name(
    membership_path: Path,
    results_root: Path,
) -> str:
    relative_parts = [
        part.lower() for part in membership_path.relative_to(results_root).parts
    ]

    full_text = "/".join(relative_parts)

    mappings = (
        (
            "results_c1_c3_backbone",
            "C1_C3_backbone",
        ),
        (
            "results_c1_c3_refinement/c1_core",
            "C1_core",
        ),
        (
            "results_c1_c3_refinement/c3_core",
            "C3_core",
        ),
        (
            "results_c1_c3_bridge/bridge",
            "C1_C3_bridge",
        ),
        (
            "results_c5_c6_c7_backbone",
            "C5_C6_C7_backbone",
        ),
        (
            "results_c5_c6_c7_refinement/c5_core",
            "C5_core",
        ),
        (
            "results_c5_c6_c7_refinement/c6_core",
            "C6_core",
        ),
        (
            "results_c5_c6_c7_refinement/c7_core",
            "C7_core",
        ),
        (
            "results_c5_c6_c7_refinement/c5_c7_bridge",
            "C5_C7_bridge",
        ),
        (
            "results_c5_c6_c7_refinement/c6_c7_bridge",
            "C6_C7_bridge",
        ),
        (
            "results_c5_c6_c7_bridge/c5_c7_bridge",
            "C5_C7_bridge",
        ),
        (
            "results_c5_c6_c7_bridge/c6_c7_bridge",
            "C6_C7_bridge",
        ),
    )

    for token, network_name in mappings:
        if token in full_text:
            return network_name

    return membership_path.parent.name


def _path_priority(
    path: Path,
) -> int:
    text = str(path).lower()

    if "refinement" in text:
        return 0

    if "backbone" in text:
        return 1

    if "bridge" in text:
        return 2

    return 3


def discover_coexpression_membership_files(
    results_root: Path,
) -> Dict[str, Path]:
    paths = sorted(
        results_root.rglob("module_membership_with_symbols.csv"),
        key=lambda path: (
            _path_priority(path),
            str(path),
        ),
    )

    selected: Dict[str, Path] = {}

    for path in paths:
        network_name = _infer_coexpression_network_name(
            path,
            results_root,
        )

        if network_name not in selected:
            selected[network_name] = path

    return selected


def load_coexpression_modules(
    results_root: Path,
) -> Tuple[pd.DataFrame, Dict[str, Path]]:
    membership_files = discover_coexpression_membership_files(results_root)

    if not membership_files:
        raise FileNotFoundError(
            "No module_membership_with_symbols.csv files were found "
            f"under {results_root}."
        )

    rows: List[Dict[str, object]] = []

    for network_name, path in membership_files.items():
        dataframe = pd.read_csv(path)

        gene_column = find_column(
            dataframe,
            [
                "gene_symbol",
                "symbol",
                "gene",
            ],
        )

        module_column = find_column(
            dataframe,
            [
                "module",
                "module_id",
                "community",
                "cluster",
            ],
        )

        ensembl_column = find_column(
            dataframe,
            [
                "ensembl_id",
                "gene_id",
            ],
            required=False,
        )

        for _, row in dataframe.iterrows():
            gene_symbol = normalize_gene_symbol(row[gene_column])

            if not gene_symbol:
                continue

            module_value = row[module_column]

            module_id = str(module_value).strip()

            if module_id in {
                "",
                "nan",
                "None",
            }:
                continue

            rows.append(
                {
                    "structure_type": ("coexpression_module"),
                    "network_name": (network_name),
                    "structure_id": (f"{network_name}::M{module_id}"),
                    "module_id": module_id,
                    "gene_symbol": gene_symbol,
                    "ensembl_id": (row[ensembl_column] if ensembl_column else ""),
                    "source_file": str(path),
                }
            )

    modules = pd.DataFrame(rows)

    if modules.empty:
        raise ValueError(
            "Co-expression module membership files were found, but "
            "no usable gene/module rows could be parsed."
        )

    modules = modules.drop_duplicates(
        [
            "structure_id",
            "gene_symbol",
        ]
    )

    return modules, membership_files


def load_interaction_communities(
    marker_analysis_root: Path,
) -> pd.DataFrame:
    topology_root = marker_analysis_root / "network_topology"

    if not topology_root.exists():
        raise FileNotFoundError(
            f"Marker network topology directory not found: " f"{topology_root}"
        )

    rows: List[Dict[str, object]] = []

    for path in sorted(topology_root.rglob("node_metrics.csv")):
        network_name = path.parent.name

        dataframe = pd.read_csv(path)

        gene_column = find_column(
            dataframe,
            [
                "gene_symbol",
                "symbol",
                "gene",
            ],
        )

        community_column = find_column(
            dataframe,
            [
                "community",
                "module",
            ],
        )

        score_column = find_column(
            dataframe,
            [
                "combined_topology_score",
                "weighted_degree",
                "degree",
            ],
            required=False,
        )

        degree_column = find_column(
            dataframe,
            [
                "degree",
            ],
            required=False,
        )

        for _, row in dataframe.iterrows():
            gene_symbol = normalize_gene_symbol(row[gene_column])

            if not gene_symbol:
                continue

            community_value = pd.to_numeric(
                pd.Series([row[community_column]]),
                errors="coerce",
            ).iloc[0]

            if pd.isna(community_value):
                continue

            community_id = int(community_value)

            if community_id <= 0:
                continue

            if degree_column:
                degree = pd.to_numeric(
                    pd.Series([row[degree_column]]),
                    errors="coerce",
                ).iloc[0]

                if pd.notna(degree) and float(degree) <= 0:
                    continue

            score = 0.0

            if score_column:
                parsed_score = pd.to_numeric(
                    pd.Series([row[score_column]]),
                    errors="coerce",
                ).iloc[0]

                if pd.notna(parsed_score):
                    score = float(parsed_score)

            rows.append(
                {
                    "structure_type": ("interaction_community"),
                    "network_name": (network_name),
                    "structure_id": (f"{network_name}::C" f"{community_id}"),
                    "module_id": (str(community_id)),
                    "gene_symbol": (gene_symbol),
                    "topology_score": score,
                    "source_file": str(path),
                }
            )

    communities = pd.DataFrame(rows)

    if communities.empty:
        raise ValueError(
            "No usable interaction-community memberships were parsed "
            f"from {topology_root}."
        )

    communities = communities.drop_duplicates(
        [
            "structure_id",
            "gene_symbol",
        ]
    )

    return communities


def load_multi_evidence_candidates(
    marker_analysis_root: Path,
) -> pd.DataFrame:
    integration_root = marker_analysis_root / "integrated_results"

    if not integration_root.exists():
        return pd.DataFrame(
            columns=[
                "gene_symbol",
                "n_evidence_layers",
            ]
        )

    candidate_paths = sorted(integration_root.glob("*.csv"))

    for path in candidate_paths:
        try:
            dataframe = pd.read_csv(path)
        except Exception:
            continue

        gene_column = find_column(
            dataframe,
            [
                "gene_symbol",
                "symbol",
            ],
            required=False,
        )

        if not gene_column:
            continue

        layer_column = find_column(
            dataframe,
            [
                "n_evidence_layers",
                "evidence_layers",
                "n_layers",
            ],
            required=False,
        )

        dataframe = dataframe.copy()

        dataframe["gene_symbol"] = dataframe[gene_column].map(normalize_gene_symbol)

        if layer_column:
            dataframe["n_evidence_layers"] = pd.to_numeric(
                dataframe[layer_column],
                errors="coerce",
            )
        else:
            evidence_columns = [
                column
                for column in (
                    "is_marker",
                    "is_interaction_hub",
                    "is_coexpression_hub",
                    "is_bridge_central",
                )
                if column in dataframe.columns
            ]

            if evidence_columns:
                dataframe["n_evidence_layers"] = (
                    dataframe[evidence_columns].fillna(False).astype(bool).sum(axis=1)
                )
            else:
                dataframe["n_evidence_layers"] = pd.NA

        selected = dataframe[dataframe["gene_symbol"] != ""].copy()

        if "n_evidence_layers" in selected.columns:
            multi_layer = selected[selected["n_evidence_layers"] >= 3]

            if not multi_layer.empty:
                return multi_layer.drop_duplicates("gene_symbol")

        return selected.drop_duplicates("gene_symbol")

    return pd.DataFrame(
        columns=[
            "gene_symbol",
            "n_evidence_layers",
        ]
    )
