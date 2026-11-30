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

OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "results_c1_c3_backbone"

ENSEMBL_TO_SYMBOL_PATH = PROJECT_DIR / "ensembl_to_symbol.csv"

CLUSTER_A = 1
CLUSTER_B = 3
FAMILY_NAME = "C1_C3"

CORE_QUANTILE = 0.70
BRIDGE_QUANTILE = 0.25

MIN_NONZERO_FRACTION = 0.20
MIN_VAR_QUANTILE = 0.90
MIN_GENES = 500

CORR_METHOD = "pearson"
EDGE_THRESHOLD = 0.90
MIN_MODULE_SIZE = 20
MAX_GENES = 1000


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


def build_knn_adjacency(
    corr: pd.DataFrame,
    top_k: int = 7,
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

    family_meta = overlap_df[overlap_df["sample_id"].isin(part.family_samples)].copy()
    family_meta["cluster"] = family_meta["sample_id"].map(cluster_labels)
    family_meta.to_csv(OUT_DIR / "family_samples_metadata.csv", index=False)

    print("Preparing family expression subset...")
    expr_family = prepare_expression_subset(
        expr=expr,
        sample_ids=part.family_samples,
        min_nonzero_fraction=MIN_NONZERO_FRACTION,
        min_var_quantile=MIN_VAR_QUANTILE,
        min_genes=MIN_GENES,
        max_genes=MAX_GENES,
    )
    expr_family.to_csv(OUT_DIR / "expr_family_filtered.csv")

    print("Computing correlation and graph...")
    print("expr_family shape:", expr_family.shape)
    print("expr_family dtype summary:")
    print(expr_family.dtypes.value_counts())
    corr = compute_gene_correlation(expr_family, method=CORR_METHOD)
    corr.to_csv(OUT_DIR / "gene_correlation_matrix.csv")

    adjacency = build_knn_adjacency(
        corr,
        top_k=5,
        min_corr=0.75,
    )
    adjacency.to_csv(OUT_DIR / "adjacency_matrix.csv")

    G = adjacency_to_graph(adjacency)

    print("Detecting modules...")
    modules = detect_modules(G, min_module_size=MIN_MODULE_SIZE)
    module_membership = module_membership_table(modules)
    module_sizes = module_size_table(modules)

    module_membership.to_csv(OUT_DIR / "module_membership.csv", index=False)
    module_sizes.to_csv(OUT_DIR / "module_sizes.csv", index=False)

    print("Computing hub genes...")
    hub_df = compute_hub_scores(G, modules)
    hub_df.to_csv(OUT_DIR / "hub_scores.csv", index=False)

    top_hubs = top_hubs_per_module(hub_df, top_n=15)
    top_hubs.to_csv(OUT_DIR / "top_hubs_per_module.csv", index=False)

    print("Annotating modules...")
    gene_sets = load_gmt(GMT_PATH)

    ensembl_to_symbol = load_ensembl_to_symbol_map(ENSEMBL_TO_SYMBOL_PATH)

    # Save a gene-level mapping table for transparency
    module_symbol_df = module_symbol_table(modules, ensembl_to_symbol)
    module_symbol_df.to_csv(OUT_DIR / "module_membership_with_symbols.csv", index=False)

    # NEW: Save symbol-mapped top hubs
    top_hubs_symbols = top_hubs.copy()

    def clean_ensembl_id(x):
        return str(x).strip().split(".")[0]

    top_hubs_symbols["ensembl_id"] = top_hubs_symbols["gene"].apply(clean_ensembl_id)
    top_hubs_symbols["gene_symbol"] = top_hubs_symbols["ensembl_id"].map(
        ensembl_to_symbol
    )

    cols = ["gene_symbol", "ensembl_id", "module", "weighted_degree", "degree"]
    top_hubs_symbols = top_hubs_symbols[cols]

    top_hubs_symbols.to_csv(
        OUT_DIR / "top_hubs_per_module_with_symbols.csv", index=False
    )

    # Convert module genes to symbols for annotation
    modules_symbol = map_modules_to_symbols(
        modules,
        ensembl_to_symbol,
        deduplicate=True,
    )

    # Convert background genes to symbols too
    background_symbols = set()
    for g in expr_family.index:
        g = str(g).strip().split(".")[0]
        if g in ensembl_to_symbol:
            background_symbols.add(ensembl_to_symbol[g])

    annotations = annotate_modules_with_gene_sets(
        modules=modules_symbol,
        gene_sets=gene_sets,
        background_genes=background_symbols,
        min_overlap=3,
    )
    ann_dir = OUT_DIR / "module_annotations"
    ann_dir.mkdir(exist_ok=True)
    for module_id, ann_df in annotations.items():
        ann_df.to_csv(ann_dir / f"module_{module_id}_annotation.csv", index=False)

    summary = pd.DataFrame(
        {
            "metric": [
                "n_family_samples",
                "n_filtered_genes",
                "n_graph_nodes",
                "n_graph_edges",
                "n_modules",
            ],
            "value": [
                len(part.family_samples),
                expr_family.shape[0],
                G.number_of_nodes(),
                G.number_of_edges(),
                len(modules),
            ],
        }
    )
    summary.to_csv(OUT_DIR / "run_summary.csv", index=False)

    print("\nBackbone analysis complete.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
