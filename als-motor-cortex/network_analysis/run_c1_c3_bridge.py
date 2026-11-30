from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from network_analysis.partitioning import (
    define_two_cluster_family_partition,
    summarize_partition,
)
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
GMM_PATH = (
    PROJECT_DIR
    / "results_motor_cortex"
    / "gmm_soft_clustering_check"
    / "gmm_sample_memberships.csv"
)
GMT_PATH = PROJECT_DIR / "ReactomePathways.gmt"
ENSEMBL_TO_SYMBOL_PATH = PROJECT_DIR / "ensembl_to_symbol.csv"

OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "results_c1_c3_bridge"

CLUSTER_A = 1
CLUSTER_B = 3
FAMILY_NAME = "C1_C3"

CORE_QUANTILE = 0.70
BRIDGE_QUANTILE = 0.25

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

    # Remove self-correlations
    np.fill_diagonal(corr_values.values, np.nan)

    # Keep only positive correlations above min_corr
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

    # Symmetrize adjacency
    adjacency = ((adjacency + adjacency.T) > 0).astype(int)

    # Remove diagonal
    np.fill_diagonal(adjacency.values, 0)

    return adjacency


def add_gene_symbols_to_hubs(
    hub_df: pd.DataFrame,
    ensembl_to_symbol: dict[str, str],
) -> pd.DataFrame:
    out = hub_df.copy()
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

    print(f"\nRunning {subset_name} network...")
    print(f"{subset_name} sample count: {len(sample_ids)}")

    expr_sub = prepare_expression_subset(
        expr=expr,
        sample_ids=sample_ids,
        min_nonzero_fraction=MIN_NONZERO_FRACTION,
        min_var_quantile=MIN_VAR_QUANTILE,
        min_genes=MIN_GENES,
        max_genes=MAX_GENES,
    )
    expr_sub.to_csv(out_dir / f"{subset_name}_expr_filtered.csv")

    print(f"{subset_name} expr_sub shape: {expr_sub.shape}")

    corr = compute_gene_correlation(expr_sub, method=CORR_METHOD)
    corr.to_csv(out_dir / f"{subset_name}_correlation.csv")

    adjacency = build_knn_adjacency(
        corr,
        top_k=TOP_K_EDGES_PER_GENE,
        min_corr=MIN_CORR,
    )
    adjacency.to_csv(out_dir / f"{subset_name}_adjacency.csv")

    G = adjacency_to_graph(adjacency)

    modules = detect_modules(G, min_module_size=MIN_MODULE_SIZE)
    module_membership = module_membership_table(modules)
    module_sizes = module_size_table(modules)

    module_membership.to_csv(
        out_dir / f"{subset_name}_module_membership.csv", index=False
    )
    module_sizes.to_csv(out_dir / f"{subset_name}_module_sizes.csv", index=False)

    module_symbol_df = module_symbol_table(modules, ensembl_to_symbol)
    module_symbol_df.to_csv(
        out_dir / f"{subset_name}_module_membership_with_symbols.csv", index=False
    )

    hub_df = compute_hub_scores(G, modules)
    hub_df.to_csv(out_dir / f"{subset_name}_hub_scores.csv", index=False)

    top_hubs = top_hubs_per_module(hub_df, top_n=15)
    top_hubs.to_csv(out_dir / f"{subset_name}_top_hubs.csv", index=False)

    top_hubs_symbols = add_gene_symbols_to_hubs(top_hubs, ensembl_to_symbol)
    top_hubs_symbols.to_csv(
        out_dir / f"{subset_name}_top_hubs_with_symbols.csv", index=False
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

    ann_dir = out_dir / f"{subset_name}_annotations"
    ann_dir.mkdir(exist_ok=True)
    for module_id, ann_df in annotations.items():
        ann_df.to_csv(ann_dir / f"module_{module_id}.csv", index=False)

    run_summary = pd.DataFrame(
        {
            "metric": [
                "n_samples",
                "n_filtered_genes",
                "n_graph_nodes",
                "n_graph_edges",
                "n_modules",
            ],
            "value": [
                len(sample_ids),
                expr_sub.shape[0],
                G.number_of_nodes(),
                G.number_of_edges(),
                len(modules),
            ],
        }
    )
    run_summary.to_csv(out_dir / f"{subset_name}_summary.csv", index=False)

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

    print("Loading labels and overlap metadata...")
    cluster_labels = load_labels(LABELS_PATH)
    overlap_df = pd.read_csv(GMM_PATH)

    print("Loading expression...")
    expr_data = load_expression_and_pathways()
    expr = expr_data.expr

    common_samples = [s for s in cluster_labels.index if s in expr.columns]
    print(f"Number of label samples: {len(cluster_labels)}")
    print(f"Number of expression samples: {expr.shape[1]}")
    print(f"Number of common samples: {len(common_samples)}")

    cluster_labels = cluster_labels.loc[common_samples]
    expr = expr.loc[:, common_samples]

    print("Defining C1/C3 partition...")
    part = define_two_cluster_family_partition(
        cluster_labels=cluster_labels,
        overlap_df=overlap_df,
        cluster_a=CLUSTER_A,
        cluster_b=CLUSTER_B,
        family_name=FAMILY_NAME,
        threshold_mode="quantile",
        core_quantile=CORE_QUANTILE,
        bridge_quantile=BRIDGE_QUANTILE,
        use_cross_cluster_fraction=False,
    )

    partition_summary = summarize_partition(part, cluster_labels, overlap_df)
    partition_summary.to_csv(OUT_DIR / "partition_summary.csv", index=False)

    print("\nPartition summary:")
    print(partition_summary.to_string(index=False))

    gene_sets = load_gmt(GMT_PATH)
    ensembl_to_symbol = load_ensembl_to_symbol_map(ENSEMBL_TO_SYMBOL_PATH)

    bridge_hubs, bridge_summary = run_subset_network(
        expr=expr,
        sample_ids=part.bridge,
        subset_name="C1_C3_bridge",
        out_dir=OUT_DIR / "bridge",
        gene_sets=gene_sets,
        ensembl_to_symbol=ensembl_to_symbol,
    )

    c1_hubs, c1_summary = run_subset_network(
        expr=expr,
        sample_ids=part.core_a,
        subset_name="C1_core_reference",
        out_dir=OUT_DIR / "C1_reference",
        gene_sets=gene_sets,
        ensembl_to_symbol=ensembl_to_symbol,
    )

    c3_hubs, c3_summary = run_subset_network(
        expr=expr,
        sample_ids=part.core_b,
        subset_name="C3_core_reference",
        out_dir=OUT_DIR / "C3_reference",
        gene_sets=gene_sets,
        ensembl_to_symbol=ensembl_to_symbol,
    )

    print("\nComparing bridge against endpoints...")

    bridge_vs_c1 = compare_bridge_to_endpoint(
        bridge_hubs=bridge_hubs,
        endpoint_hubs=c1_hubs,
        bridge_name="bridge",
        endpoint_name="C1",
        ensembl_to_symbol=ensembl_to_symbol,
    )
    bridge_vs_c1.to_csv(
        OUT_DIR / "bridge_vs_C1_hub_comparison_with_symbols.csv",
        index=False,
    )

    bridge_vs_c3 = compare_bridge_to_endpoint(
        bridge_hubs=bridge_hubs,
        endpoint_hubs=c3_hubs,
        bridge_name="bridge",
        endpoint_name="C3",
        ensembl_to_symbol=ensembl_to_symbol,
    )
    bridge_vs_c3.to_csv(
        OUT_DIR / "bridge_vs_C3_hub_comparison_with_symbols.csv",
        index=False,
    )

    combined_summary = pd.concat(
        [
            bridge_summary.assign(subset="bridge"),
            c1_summary.assign(subset="C1_core_reference"),
            c3_summary.assign(subset="C3_core_reference"),
        ],
        ignore_index=True,
    )
    combined_summary.to_csv(OUT_DIR / "combined_run_summary.csv", index=False)

    print("\nBridge analysis complete.")
    print(f"Bridge samples: {len(part.bridge)}")
    print(f"C1-core reference samples: {len(part.core_a)}")
    print(f"C3-core reference samples: {len(part.core_b)}")


if __name__ == "__main__":
    main()
