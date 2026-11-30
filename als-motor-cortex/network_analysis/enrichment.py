from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_gmt(gmt_path: Path) -> dict[str, set[str]]:
    """
    Load GMT file into a dict:
    pathway -> set(genes)
    """
    gene_sets = {}
    with open(gmt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            pathway = parts[0]
            genes = set(parts[2:])
            gene_sets[pathway] = genes
    return gene_sets


def simple_overlap_enrichment(
    module_genes: set[str],
    gene_sets: dict[str, set[str]],
    background_genes: set[str],
    min_overlap: int = 3,
) -> pd.DataFrame:
    """
    Simple overlap summary.
    This is not yet full Fisher/hypergeometric testing; it is a fast first-pass
    module annotation utility.
    """
    rows = []
    for pathway, gs in gene_sets.items():
        overlap = module_genes & gs & background_genes
        if len(overlap) >= min_overlap:
            rows.append(
                {
                    "pathway": pathway,
                    "n_overlap": len(overlap),
                    "overlap_genes": ",".join(sorted(overlap)),
                    "pathway_size_in_background": len(gs & background_genes),
                    "module_size": len(module_genes),
                }
            )

    if len(rows) == 0:
        return pd.DataFrame(
            columns=[
                "pathway",
                "n_overlap",
                "overlap_genes",
                "pathway_size_in_background",
                "module_size",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values("n_overlap", ascending=False)
        .reset_index(drop=True)
    )


def annotate_modules_with_gene_sets(
    modules: dict[int, list[str]],
    gene_sets: dict[str, set[str]],
    background_genes: set[str],
    min_overlap: int = 3,
) -> dict[int, pd.DataFrame]:
    annotations = {}
    for module_id, genes in modules.items():
        annotations[module_id] = simple_overlap_enrichment(
            module_genes=set(genes),
            gene_sets=gene_sets,
            background_genes=background_genes,
            min_overlap=min_overlap,
        )
    return annotations
