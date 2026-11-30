from __future__ import annotations

from pathlib import Path

import pandas as pd

from marker_interaction_utils import (
    FDR_THRESHOLD,
    LOG2FC_THRESHOLD,
    GENE_SET_DIR,
    MIN_MARKERS_PER_SUBTYPE,
    TARGET_CLUSTERS,
    TOP_N_PER_SUBTYPE,
    normalize_gene_symbol,
    write_gene_list,
)


def _validate_marker_table(
    marker_table: pd.DataFrame,
    cluster: int,
) -> None:
    """
    Confirm that a marker table contains the columns required for
    marker-gene-set preparation.
    """
    required_columns = {
        "gene_symbol",
        "ensembl_id",
        "cluster",
        "fdr",
        "log2_fold_change",
        "marker_score",
        "rank",
    }

    missing_columns = required_columns.difference(marker_table.columns)

    if missing_columns:
        raise ValueError(
            f"Marker table for C{cluster} is missing required columns: "
            f"{sorted(missing_columns)}"
        )


def _select_cluster_markers(
    marker_table: pd.DataFrame,
    cluster: int,
    fdr_threshold: float,
    log2fc_threshold: float,
    top_n: int,
    minimum_n: int,
) -> pd.DataFrame:
    """
    Select marker genes for one subtype.

    The primary rule retains genes satisfying the FDR and log2-fold-change
    thresholds. If fewer than `minimum_n` genes satisfy those thresholds,
    the highest-ranked genes with positive log2-fold change are used as a
    fallback.
    """
    _validate_marker_table(
        marker_table=marker_table,
        cluster=cluster,
    )

    table = marker_table.copy()

    table["gene_symbol"] = table["gene_symbol"].map(normalize_gene_symbol)

    table = table[table["gene_symbol"] != ""].copy()

    table["fdr"] = pd.to_numeric(
        table["fdr"],
        errors="coerce",
    )

    table["log2_fold_change"] = pd.to_numeric(
        table["log2_fold_change"],
        errors="coerce",
    )

    table["marker_score"] = pd.to_numeric(
        table["marker_score"],
        errors="coerce",
    )

    table["rank"] = pd.to_numeric(
        table["rank"],
        errors="coerce",
    )

    table = table.dropna(
        subset=[
            "fdr",
            "log2_fold_change",
            "marker_score",
        ]
    )

    table = table.sort_values(
        [
            "fdr",
            "log2_fold_change",
            "marker_score",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    )

    strict = table[
        (table["fdr"] <= fdr_threshold)
        & (table["log2_fold_change"] >= log2fc_threshold)
    ].copy()

    if len(strict) >= minimum_n:
        selected = strict.head(top_n).copy()

        selected["selection_rule"] = (
            f"fdr<={fdr_threshold};" f"log2fc>={log2fc_threshold};" f"top_n={top_n}"
        )

        selected["passes_primary_thresholds"] = True

    else:
        fallback_n = max(
            top_n,
            minimum_n,
        )

        selected = table[table["log2_fold_change"] > 0].head(fallback_n).copy()

        selected["selection_rule"] = "fallback_positive_log2fc_rank"

        selected["passes_primary_thresholds"] = (selected["fdr"] <= fdr_threshold) & (
            selected["log2_fold_change"] >= log2fc_threshold
        )

    selected = selected.drop_duplicates(
        "gene_symbol",
        keep="first",
    ).reset_index(drop=True)

    selected["source_cluster"] = f"C{cluster}"

    selected["source_clusters"] = f"C{cluster}"

    selected["network_name"] = f"C{cluster}"

    selected["is_shared_marker"] = False

    return selected


def _combine_gene_sets(
    selected_tables: dict[int, pd.DataFrame],
    clusters: tuple[int, ...],
    network_name: str,
) -> pd.DataFrame:
    """
    Combine subtype marker tables into a family-level or pan-subtype set.

    For genes selected in multiple subtypes, the row with the strongest
    marker evidence is retained, while `source_clusters` records all
    subtype memberships.
    """
    frames: list[pd.DataFrame] = []

    for cluster in clusters:
        if cluster not in selected_tables:
            raise KeyError(
                f"Selected marker table for C{cluster} is missing "
                f"while constructing {network_name}."
            )

        table = selected_tables[cluster].copy()

        # Remove columns that will be reconstructed for the combined set.
        table = table.drop(
            columns=[
                "source_cluster",
                "source_clusters",
                "network_name",
                "is_shared_marker",
            ],
            errors="ignore",
        )

        table["source_cluster"] = f"C{cluster}"

        frames.append(table)

    if not frames:
        raise ValueError(f"No subtype marker tables were supplied for {network_name}.")

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    combined["gene_symbol"] = combined["gene_symbol"].map(normalize_gene_symbol)

    combined = combined[combined["gene_symbol"] != ""].copy()

    membership = (
        combined.groupby(
            "gene_symbol",
            sort=False,
        )["source_cluster"]
        .apply(lambda values: ";".join(sorted(set(values.astype(str)))))
        .reset_index(name="source_clusters")
    )

    # Keep the strongest marker row for every unique gene.
    best_rows = (
        combined.sort_values(
            [
                "fdr",
                "log2_fold_change",
                "marker_score",
            ],
            ascending=[
                True,
                False,
                False,
            ],
        )
        .drop_duplicates(
            "gene_symbol",
            keep="first",
        )
        .drop(
            columns=[
                "source_clusters",
                "network_name",
                "is_shared_marker",
            ],
            errors="ignore",
        )
    )

    result = best_rows.merge(
        membership,
        on="gene_symbol",
        how="left",
        validate="one_to_one",
    )

    result["network_name"] = network_name

    result["is_shared_marker"] = (
        result["source_clusters"]
        .fillna("")
        .str.contains(
            ";",
            regex=False,
        )
    )

    result = result.sort_values(
        [
            "fdr",
            "log2_fold_change",
            "marker_score",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    ).reset_index(drop=True)

    return result


def prepare_all_marker_gene_sets(
    marker_tables: dict[int, pd.DataFrame],
    output_dir: Path = GENE_SET_DIR,
    fdr_threshold: float = FDR_THRESHOLD,
    log2fc_threshold: float = LOG2FC_THRESHOLD,
    top_n_per_subtype: int = TOP_N_PER_SUBTYPE,
    minimum_markers: int = MIN_MARKERS_PER_SUBTYPE,
) -> dict[str, pd.DataFrame]:
    """
    Prepare subtype, family-level, and pan-subtype marker-gene sets.

    Outputs
    -------
    C1-C7 selected marker tables and gene lists
    C1/C3 family marker set
    C5/C6/C7 family marker set
    Pan-subtype marker set
    Combined marker metadata table
    Gene-set summary table
    """
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    missing_clusters = [
        cluster for cluster in TARGET_CLUSTERS if cluster not in marker_tables
    ]

    if missing_clusters:
        raise KeyError("Marker tables are missing for clusters: " f"{missing_clusters}")

    selected_tables: dict[
        int,
        pd.DataFrame,
    ] = {}

    gene_sets: dict[
        str,
        pd.DataFrame,
    ] = {}

    # ------------------------------------------------------------------
    # Individual subtype marker sets
    # ------------------------------------------------------------------

    for cluster in TARGET_CLUSTERS:
        selected = _select_cluster_markers(
            marker_table=marker_tables[cluster],
            cluster=cluster,
            fdr_threshold=fdr_threshold,
            log2fc_threshold=log2fc_threshold,
            top_n=top_n_per_subtype,
            minimum_n=minimum_markers,
        )

        if selected.empty:
            raise ValueError(f"No marker genes were selected for C{cluster}.")

        selected_tables[cluster] = selected

        network_name = f"C{cluster}"

        gene_sets[network_name] = selected

        selected.to_csv(
            output_dir / f"{network_name}_selected_markers.csv",
            index=False,
        )

        write_gene_list(
            selected["gene_symbol"],
            output_dir / f"{network_name}_genes.txt",
        )

        print(
            f"  {network_name}: " f"{selected['gene_symbol'].nunique()} selected genes"
        )

    # ------------------------------------------------------------------
    # Family-level and pan-subtype sets
    # ------------------------------------------------------------------

    family_definitions: dict[
        str,
        tuple[int, ...],
    ] = {
        "C1_C3_family": (
            1,
            3,
        ),
        "C5_C6_C7_family": (
            5,
            6,
            7,
        ),
        "pan_subtype": (TARGET_CLUSTERS),
    }

    for (
        network_name,
        clusters,
    ) in family_definitions.items():
        combined = _combine_gene_sets(
            selected_tables=selected_tables,
            clusters=tuple(clusters),
            network_name=network_name,
        )

        gene_sets[network_name] = combined

        combined.to_csv(
            output_dir / f"{network_name}_selected_markers.csv",
            index=False,
        )

        write_gene_list(
            combined["gene_symbol"],
            output_dir / f"{network_name}_genes.txt",
        )

        print(f"  {network_name}: " f"{combined['gene_symbol'].nunique()} unique genes")

    # ------------------------------------------------------------------
    # Combined marker metadata
    # ------------------------------------------------------------------

    metadata_frames: list[pd.DataFrame] = []

    for (
        network_name,
        table,
    ) in gene_sets.items():
        temp = table.copy()
        temp["marker_gene_set"] = network_name

        metadata_frames.append(temp)

    all_metadata = pd.concat(
        metadata_frames,
        ignore_index=True,
    )

    all_metadata = all_metadata.sort_values(
        [
            "marker_gene_set",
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
    )

    all_metadata.to_csv(
        output_dir / "marker_gene_metadata.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------

    summary_rows: list[dict[str, object]] = []

    for (
        network_name,
        table,
    ) in gene_sets.items():
        source_clusters: set[str] = set()

        if "source_clusters" in table.columns:
            for value in table["source_clusters"].dropna().astype(str):
                source_clusters.update(
                    cluster for cluster in value.split(";") if cluster
                )

        if "is_shared_marker" in table.columns:
            n_shared_markers = int(
                table["is_shared_marker"].fillna(False).astype(bool).sum()
            )
        else:
            n_shared_markers = 0

        if "passes_primary_thresholds" in table.columns:
            n_primary_threshold = int(
                table["passes_primary_thresholds"].fillna(False).astype(bool).sum()
            )
        else:
            n_primary_threshold = 0

        summary_rows.append(
            {
                "network_name": (network_name),
                "n_selected_genes": int(table["gene_symbol"].nunique()),
                "n_primary_threshold_genes": (n_primary_threshold),
                "n_shared_markers": (n_shared_markers),
                "source_clusters": (";".join(sorted(source_clusters))),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        output_dir / "marker_gene_set_summary.csv",
        index=False,
    )

    return gene_sets


def load_saved_gene_sets(
    output_dir: Path = GENE_SET_DIR,
) -> dict[str, pd.DataFrame]:
    """
    Load previously generated marker-gene-set tables.
    """
    network_names = [
        *[f"C{cluster}" for cluster in TARGET_CLUSTERS],
        "C1_C3_family",
        "C5_C6_C7_family",
        "pan_subtype",
    ]

    gene_sets: dict[
        str,
        pd.DataFrame,
    ] = {}

    for network_name in network_names:
        path = output_dir / f"{network_name}_selected_markers.csv"

        if not path.exists():
            raise FileNotFoundError(f"Saved marker-gene set not found: {path}")

        table = pd.read_csv(path)

        if "gene_symbol" not in table.columns:
            raise ValueError(f"{path} does not contain a gene_symbol column.")

        table["gene_symbol"] = table["gene_symbol"].map(normalize_gene_symbol)

        table = table[table["gene_symbol"] != ""].copy()

        gene_sets[network_name] = table

    return gene_sets
