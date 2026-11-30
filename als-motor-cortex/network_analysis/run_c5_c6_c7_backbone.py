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

# This should come from the centroid-distance partition script.
# We selected core_fraction=0.30 and mixed_distance_threshold=0.10.
PARTITION_PATH = (
    PROJECT_DIR
    / "results_motor_cortex"
    / "lower_family_centroid_partition"
    / "C5_C6_C7_corefrac_0.30_mixeddist_0.10_sample_group_metadata.csv"
)

OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "results_c5_c6_c7_backbone"

FAMILY_NAME = "C5_C6_C7"
LOWER_CLUSTERS = [5, 6, 7]

MIN_NONZERO_FRACTION = 0.20
MIN_VAR_QUANTILE = 0.90
MIN_GENES = 500
MAX_GENES = 1000

CORR_METHOD = "pearson"

TOP_K_EDGES_PER_GENE = 4
MIN_CORR = 0.75
MIN_MODULE_SIZE = 20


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
    top_hubs: pd.DataFrame,
    ensembl_to_symbol: dict[str, str],
) -> pd.DataFrame:
    out = top_hubs.copy()

    out["ensembl_id"] = out["gene"].apply(clean_ensembl_id)
    out["gene_symbol"] = out["ensembl_id"].map(ensembl_to_symbol)

    cols = ["gene_symbol", "ensembl_id", "module", "weighted_degree", "degree"]
    keep_cols = [c for c in cols if c in out.columns]

    return out[keep_cols]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading labels...")
    cluster_labels = load_labels(LABELS_PATH)

    print("Loading lower-family centroid partition metadata...")
    partition_df = pd.read_csv(PARTITION_PATH)

    if "sample_id" not in partition_df.columns:
        raise ValueError("Expected partition file to contain sample_id column.")

    if "lower_group" not in partition_df.columns:
        raise ValueError("Expected partition file to contain lower_group column.")

    family_samples = partition_df["sample_id"].astype(str).tolist()

    print(f"Family name: {FAMILY_NAME}")
    print(f"Number of lower-family samples: {len(family_samples)}")

    print("\nLower-family group counts:")
    print(partition_df["lower_group"].value_counts().to_string())

    print("\nAssigned cluster counts:")
    if "cluster" in partition_df.columns:
        print(partition_df["cluster"].value_counts().sort_index().to_string())

    print("\nLoading expression...")
    expr_data = load_expression_and_pathways()
    expr = expr_data.expr

    common_samples = [s for s in family_samples if s in expr.columns]

    print(f"Number of expression samples: {expr.shape[1]}")
    print(f"Number of family samples in expression matrix: {len(common_samples)}")

    if len(common_samples) == 0:
        raise ValueError("No family samples were found in the expression matrix.")

    cluster_labels = cluster_labels.loc[
        [s for s in cluster_labels.index if s in expr.columns]
    ]

    family_meta = partition_df[partition_df["sample_id"].isin(common_samples)].copy()

    if "cluster" not in family_meta.columns:
        family_meta["cluster"] = family_meta["sample_id"].map(cluster_labels)

    family_meta.to_csv(OUT_DIR / "family_samples_metadata.csv", index=False)

    group_summary = (
        family_meta.groupby("lower_group")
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
    group_summary.to_csv(OUT_DIR / "family_group_summary.csv", index=False)

    print("\nPreparing lower-family expression subset...")
    expr_family = prepare_expression_subset(
        expr=expr,
        sample_ids=common_samples,
        min_nonzero_fraction=MIN_NONZERO_FRACTION,
        min_var_quantile=MIN_VAR_QUANTILE,
        min_genes=MIN_GENES,
        max_genes=MAX_GENES,
    )
    expr_family.to_csv(OUT_DIR / "expr_family_filtered.csv")

    print("Computing correlation and sparse KNN graph...")
    print("expr_family shape:", expr_family.shape)
    print("expr_family dtype summary:")
    print(expr_family.dtypes.value_counts())

    corr = compute_gene_correlation(expr_family, method=CORR_METHOD)
    corr.to_csv(OUT_DIR / "gene_correlation_matrix.csv")

    adjacency = build_knn_adjacency(
        corr,
        top_k=TOP_K_EDGES_PER_GENE,
        min_corr=MIN_CORR,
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

    print("Loading gene sets and gene symbol mapping...")
    gene_sets = load_gmt(GMT_PATH)
    ensembl_to_symbol = load_ensembl_to_symbol_map(ENSEMBL_TO_SYMBOL_PATH)

    module_symbol_df = module_symbol_table(modules, ensembl_to_symbol)
    module_symbol_df.to_csv(
        OUT_DIR / "module_membership_with_symbols.csv",
        index=False,
    )

    top_hubs_symbols = add_gene_symbols_to_hubs(
        top_hubs=top_hubs,
        ensembl_to_symbol=ensembl_to_symbol,
    )
    top_hubs_symbols.to_csv(
        OUT_DIR / "top_hubs_per_module_with_symbols.csv",
        index=False,
    )

    print("Annotating modules...")
    modules_symbol = map_modules_to_symbols(
        modules,
        ensembl_to_symbol,
        deduplicate=True,
    )

    background_symbols = set()
    for g in expr_family.index:
        g_clean = clean_ensembl_id(g)
        if g_clean in ensembl_to_symbol:
            background_symbols.add(ensembl_to_symbol[g_clean])

    annotations = annotate_modules_with_gene_sets(
        modules=modules_symbol,
        gene_sets=gene_sets,
        background_genes=background_symbols,
        min_overlap=3,
    )

    ann_dir = OUT_DIR / "module_annotations"
    ann_dir.mkdir(exist_ok=True)

    for module_id, ann_df in annotations.items():
        ann_df.to_csv(
            ann_dir / f"module_{module_id}_annotation.csv",
            index=False,
        )

    summary = pd.DataFrame(
        {
            "metric": [
                "family_name",
                "n_family_samples",
                "n_filtered_genes",
                "n_graph_nodes",
                "n_graph_edges",
                "n_modules",
                "top_k_edges_per_gene",
                "min_corr",
                "min_module_size",
            ],
            "value": [
                FAMILY_NAME,
                len(common_samples),
                expr_family.shape[0],
                G.number_of_nodes(),
                G.number_of_edges(),
                len(modules),
                TOP_K_EDGES_PER_GENE,
                MIN_CORR,
                MIN_MODULE_SIZE,
            ],
        }
    )

    summary.to_csv(OUT_DIR / "run_summary.csv", index=False)

    print("\nLower-family backbone analysis complete.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
