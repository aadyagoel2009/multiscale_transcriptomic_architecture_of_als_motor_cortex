from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from network_analysis.preprocessing import (
    load_expression_and_pathways,
    prepare_expression_subset,
)
from network_analysis.correlation import compute_gene_correlation
from network_analysis.graph_building import adjacency_to_graph
from network_analysis.modules import (
    detect_modules,
    module_membership_table,
    module_size_table,
)
from network_analysis.hubs import compute_hub_scores, top_hubs_per_module
from network_analysis.enrichment import load_gmt, annotate_modules_with_gene_sets
from network_analysis.gene_id_mapping import (
    load_ensembl_to_symbol_map,
    map_modules_to_symbols,
    module_symbol_table,
)

LABELS_PATH = PROJECT_DIR / "results_motor_cortex" / "labels_k7.csv"
GMT_PATH = PROJECT_DIR / "ReactomePathways.gmt"
ENSEMBL_TO_SYMBOL_PATH = PROJECT_DIR / "ensembl_to_symbol.csv"

# From centroid-distance lower-family partition script.
# Selected setting: core_fraction=0.30, mixed_distance_threshold=0.10
PARTITION_PATH = (
    PROJECT_DIR
    / "results_motor_cortex"
    / "lower_family_centroid_partition"
    / "C5_C6_C7_corefrac_0.30_mixeddist_0.10_sample_group_metadata.csv"
)

OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "results_c5_c6_c7_bridge"

FAMILY_NAME = "C5_C6_C7"

GROUPS_TO_RUN = [
    "C5_C7_bridge",
    "C6_C7_bridge",
    "C5_core",
    "C6_core",
    "C7_core",
]

MIN_NONZERO_FRACTION = 0.20
MIN_VAR_QUANTILE = 0.90
MIN_GENES = 300
MAX_GENES = 750

CORR_METHOD = "pearson"

TOP_K_EDGES_PER_GENE = 5
MIN_CORR = 0.75
MIN_MODULE_SIZE = 10


def load_labels(labels_path: Path) -> pd.Series:
    df = pd.read_csv(labels_path)

    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        return pd.Series(
            df.iloc[:, 1].astype(int).values,
            index=df.iloc[:, 0].astype(str),
            name="cluster",
        )

    return pd.Series(
        df.iloc[:, 1].astype(int).values,
        index=df.iloc[:, 0].astype(str),
        name="cluster",
    )


def clean_ensembl_id(x: str) -> str:
    return str(x).strip().split(".")[0]


def safe_name(name: str) -> str:
    return (
        str(name)
        .replace("/", "_")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("__", "_")
    )


def build_knn_adjacency(
    corr: pd.DataFrame,
    top_k: int = 5,
    min_corr: float = 0.75,
) -> pd.DataFrame:
    """
    Build a sparse gene-gene adjacency matrix by keeping only the top_k
    strongest positive correlations per gene.

    The final adjacency is symmetrized, so an edge is kept if either gene
    selects the other among its top_k neighbors.
    """
    corr_values = corr.copy()

    np.fill_diagonal(corr_values.values, np.nan)

    corr_values = corr_values.where(corr_values >= min_corr)

    adjacency = pd.DataFrame(
        0,
        index=corr_values.index,
        columns=corr_values.columns,
        dtype=int,
    )

    for gene in corr_values.index:
        top_neighbors = corr_values.loc[gene].dropna().nlargest(top_k).index
        adjacency.loc[gene, top_neighbors] = 1

    adjacency = ((adjacency + adjacency.T) > 0).astype(int)

    np.fill_diagonal(adjacency.values, 0)

    return adjacency


def add_gene_symbols_to_hubs(
    hub_df: pd.DataFrame,
    ensembl_to_symbol: dict[str, str],
) -> pd.DataFrame:
    out = hub_df.copy()

    if out.empty:
        return out

    out["ensembl_id"] = out["gene"].apply(clean_ensembl_id)
    out["gene_symbol"] = out["ensembl_id"].map(ensembl_to_symbol)

    front_cols = ["gene_symbol", "ensembl_id"]
    remaining_cols = [c for c in out.columns if c not in front_cols and c != "gene"]

    return out[front_cols + remaining_cols]


def run_subset_network(
    expr: pd.DataFrame,
    sample_ids: list[str],
    subset_name: str,
    out_dir: Path,
    gene_sets: dict[str, set[str]],
    ensembl_to_symbol: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)

    subset_name_safe = safe_name(subset_name)

    print(f"\nRunning {subset_name} network...")
    print(f"{subset_name} sample count: {len(sample_ids)}")

    if len(sample_ids) < 10:
        print(f"Skipping {subset_name}: too few samples.")
        run_summary = pd.DataFrame(
            {
                "metric": ["subset_name", "n_samples", "status"],
                "value": [subset_name, len(sample_ids), "skipped_too_few_samples"],
            }
        )
        run_summary.to_csv(out_dir / f"{subset_name_safe}_summary.csv", index=False)
        return pd.DataFrame(), run_summary

    expr_sub = prepare_expression_subset(
        expr=expr,
        sample_ids=sample_ids,
        min_nonzero_fraction=MIN_NONZERO_FRACTION,
        min_var_quantile=MIN_VAR_QUANTILE,
        min_genes=MIN_GENES,
        max_genes=MAX_GENES,
    )
    expr_sub.to_csv(out_dir / f"{subset_name_safe}_expr_filtered.csv")

    print(f"{subset_name} expr_sub shape: {expr_sub.shape}")

    corr = compute_gene_correlation(expr_sub, method=CORR_METHOD)
    corr.to_csv(out_dir / f"{subset_name_safe}_correlation.csv")

    adjacency = build_knn_adjacency(
        corr,
        top_k=TOP_K_EDGES_PER_GENE,
        min_corr=MIN_CORR,
    )
    adjacency.to_csv(out_dir / f"{subset_name_safe}_adjacency.csv")

    G = adjacency_to_graph(adjacency)

    modules = detect_modules(G, min_module_size=MIN_MODULE_SIZE)

    module_membership = module_membership_table(modules)
    module_sizes = module_size_table(modules)

    module_membership.to_csv(
        out_dir / f"{subset_name_safe}_module_membership.csv",
        index=False,
    )
    module_sizes.to_csv(
        out_dir / f"{subset_name_safe}_module_sizes.csv",
        index=False,
    )

    module_symbol_df = module_symbol_table(modules, ensembl_to_symbol)
    module_symbol_df.to_csv(
        out_dir / f"{subset_name_safe}_module_membership_with_symbols.csv",
        index=False,
    )

    hub_df = compute_hub_scores(G, modules)
    hub_df.to_csv(out_dir / f"{subset_name_safe}_hub_scores.csv", index=False)

    top_hubs = top_hubs_per_module(hub_df, top_n=15)
    top_hubs.to_csv(out_dir / f"{subset_name_safe}_top_hubs.csv", index=False)

    top_hubs_symbols = add_gene_symbols_to_hubs(top_hubs, ensembl_to_symbol)
    top_hubs_symbols.to_csv(
        out_dir / f"{subset_name_safe}_top_hubs_with_symbols.csv",
        index=False,
    )

    modules_symbol = map_modules_to_symbols(
        modules,
        ensembl_to_symbol,
        deduplicate=True,
    )

    background_symbols = set()
    for g in expr_sub.index:
        g_clean = clean_ensembl_id(g)
        if g_clean in ensembl_to_symbol:
            background_symbols.add(ensembl_to_symbol[g_clean])

    annotations = annotate_modules_with_gene_sets(
        modules=modules_symbol,
        gene_sets=gene_sets,
        background_genes=background_symbols,
        min_overlap=3,
    )

    ann_dir = out_dir / f"{subset_name_safe}_annotations"
    ann_dir.mkdir(exist_ok=True)

    for module_id, ann_df in annotations.items():
        ann_df.to_csv(ann_dir / f"module_{module_id}.csv", index=False)

    run_summary = pd.DataFrame(
        {
            "metric": [
                "subset_name",
                "n_samples",
                "n_filtered_genes",
                "n_graph_nodes",
                "n_graph_edges",
                "n_modules",
                "top_k_edges_per_gene",
                "min_corr",
                "min_module_size",
            ],
            "value": [
                subset_name,
                len(sample_ids),
                expr_sub.shape[0],
                G.number_of_nodes(),
                G.number_of_edges(),
                len(modules),
                TOP_K_EDGES_PER_GENE,
                MIN_CORR,
                MIN_MODULE_SIZE,
            ],
        }
    )
    run_summary.to_csv(out_dir / f"{subset_name_safe}_summary.csv", index=False)

    print(f"{subset_name} complete.")
    print(run_summary.to_string(index=False))

    return hub_df, run_summary


def compare_bridge_to_endpoint(
    bridge_hubs: pd.DataFrame,
    endpoint_hubs: pd.DataFrame,
    bridge_name: str,
    endpoint_name: str,
    ensembl_to_symbol: dict[str, str],
) -> pd.DataFrame:
    if bridge_hubs.empty or endpoint_hubs.empty:
        return pd.DataFrame()

    merged = bridge_hubs.merge(
        endpoint_hubs,
        on="gene",
        how="outer",
        suffixes=(f"_{bridge_name}", f"_{endpoint_name}"),
    ).fillna(0)

    for col_base in ["weighted_degree", "degree", "betweenness"]:
        col_bridge = f"{col_base}_{bridge_name}"
        col_endpoint = f"{col_base}_{endpoint_name}"

        if col_bridge in merged.columns and col_endpoint in merged.columns:
            merged[f"{col_base}_diff"] = merged[col_bridge] - merged[col_endpoint]

    merged["ensembl_id"] = merged["gene"].apply(clean_ensembl_id)
    merged["gene_symbol"] = merged["ensembl_id"].map(ensembl_to_symbol)

    front_cols = ["gene_symbol", "ensembl_id", "gene"]
    remaining_cols = [c for c in merged.columns if c not in front_cols]

    merged = merged[front_cols + remaining_cols]

    sort_col = "weighted_degree_diff"
    if sort_col in merged.columns:
        merged = merged.sort_values(sort_col, ascending=False)

    return merged.reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading labels...")
    cluster_labels = load_labels(LABELS_PATH)

    print("Loading centroid-distance lower-family partition...")
    partition_df = pd.read_csv(PARTITION_PATH)

    if "sample_id" not in partition_df.columns:
        raise ValueError("Expected partition file to contain sample_id column.")

    if "lower_group" not in partition_df.columns:
        raise ValueError("Expected partition file to contain lower_group column.")

    print("\nAvailable lower groups:")
    print(partition_df["lower_group"].value_counts().to_string())

    print("\nLoading expression...")
    expr_data = load_expression_and_pathways()
    expr = expr_data.expr

    common_samples = [s for s in cluster_labels.index if s in expr.columns]
    print(f"Number of label samples: {len(cluster_labels)}")
    print(f"Number of expression samples: {expr.shape[1]}")
    print(f"Number of common samples: {len(common_samples)}")

    cluster_labels = cluster_labels.loc[common_samples]
    expr = expr.loc[:, common_samples]

    partition_df = partition_df[partition_df["sample_id"].isin(expr.columns)].copy()

    if "cluster" not in partition_df.columns:
        partition_df["cluster"] = partition_df["sample_id"].map(cluster_labels)

    partition_df.to_csv(OUT_DIR / "lower_family_partition_metadata.csv", index=False)

    group_summary = (
        partition_df.groupby("lower_group")
        .agg(
            n=("sample_id", "count"),
            assigned_cluster_counts=(
                "cluster",
                lambda x: dict(pd.Series(x).value_counts().sort_index()),
            ),
        )
        .reset_index()
        .sort_values("lower_group")
    )
    group_summary.to_csv(OUT_DIR / "lower_family_group_summary.csv", index=False)

    print("\nLower-family group summary:")
    print(group_summary.to_string(index=False))

    print("\nLoading gene sets and symbol mapping...")
    gene_sets = load_gmt(GMT_PATH)
    ensembl_to_symbol = load_ensembl_to_symbol_map(ENSEMBL_TO_SYMBOL_PATH)

    hub_results: dict[str, pd.DataFrame] = {}
    summary_results = []

    for group_name in GROUPS_TO_RUN:
        group_samples = (
            partition_df.loc[
                partition_df["lower_group"] == group_name,
                "sample_id",
            ]
            .astype(str)
            .tolist()
        )

        if len(group_samples) == 0:
            print(f"\nSkipping {group_name}: group not present.")
            continue

        hubs, summary = run_subset_network(
            expr=expr,
            sample_ids=group_samples,
            subset_name=group_name,
            out_dir=OUT_DIR / safe_name(group_name),
            gene_sets=gene_sets,
            ensembl_to_symbol=ensembl_to_symbol,
        )

        hub_results[group_name] = hubs
        summary_results.append(summary.assign(subset=group_name))

    print("\nComparing bridges against endpoints...")

    comparisons_to_make = [
        ("C5_C7_bridge", "C5_core"),
        ("C5_C7_bridge", "C7_core"),
        ("C6_C7_bridge", "C6_core"),
        ("C6_C7_bridge", "C7_core"),
        ("C5_C7_bridge", "C6_C7_bridge"),
        ("C5_core", "C7_core"),
        ("C6_core", "C7_core"),
        ("C5_core", "C6_core"),
    ]

    comparison_dir = OUT_DIR / "hub_comparisons"
    comparison_dir.mkdir(exist_ok=True)

    for bridge_name, endpoint_name in comparisons_to_make:
        if bridge_name not in hub_results or endpoint_name not in hub_results:
            print(
                f"Skipping comparison {bridge_name} vs {endpoint_name}: missing hubs."
            )
            continue

        comparison = compare_bridge_to_endpoint(
            bridge_hubs=hub_results[bridge_name],
            endpoint_hubs=hub_results[endpoint_name],
            bridge_name=safe_name(bridge_name),
            endpoint_name=safe_name(endpoint_name),
            ensembl_to_symbol=ensembl_to_symbol,
        )

        if comparison.empty:
            print(
                f"Skipping comparison {bridge_name} vs {endpoint_name}: empty comparison."
            )
            continue

        comparison.to_csv(
            comparison_dir
            / f"{safe_name(bridge_name)}_vs_{safe_name(endpoint_name)}_hub_comparison_with_symbols.csv",
            index=False,
        )

    if summary_results:
        combined_summary = pd.concat(summary_results, ignore_index=True)
        combined_summary.to_csv(OUT_DIR / "combined_run_summary.csv", index=False)

    print("\nLower-family bridge analysis complete.")

    for group_name, hubs in hub_results.items():
        n_samples = int((partition_df["lower_group"] == group_name).sum())
        print(f"{group_name}: {n_samples} samples, hubs table rows: {len(hubs)}")


if __name__ == "__main__":
    main()
