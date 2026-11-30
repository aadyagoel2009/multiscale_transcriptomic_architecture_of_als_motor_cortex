from __future__ import annotations

from pathlib import Path
import pandas as pd
import re


def load_ensembl_to_symbol_map(csv_path: Path) -> dict[str, str]:
    """
    Load Ensembl -> gene symbol mapping from a CSV.

    Expected columns should include something like:
    - ensembl_gene_id / ensembl_id / gene_id
    - gene_symbol / symbol / gene_name

    Version suffixes like ENSG00000123456.12 are stripped.
    """
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    possible_ensembl_cols = [
        c
        for c in df.columns
        if c.lower() in {"ensembl_gene_id", "ensembl_id", "gene_id", "ensembl"}
    ]
    possible_symbol_cols = [
        c
        for c in df.columns
        if c.lower() in {"gene_symbol", "symbol", "gene_name", "hgnc_symbol"}
    ]

    if not possible_ensembl_cols:
        raise ValueError(
            f"Could not find an Ensembl ID column in {csv_path}. "
            f"Columns found: {list(df.columns)}"
        )
    if not possible_symbol_cols:
        raise ValueError(
            f"Could not find a gene symbol column in {csv_path}. "
            f"Columns found: {list(df.columns)}"
        )

    ensembl_col = possible_ensembl_cols[0]
    symbol_col = possible_symbol_cols[0]

    mapping = {}

    for _, row in df[[ensembl_col, symbol_col]].dropna().iterrows():
        ensembl = str(row[ensembl_col]).strip()
        symbol = str(row[symbol_col]).strip()

        # strip Ensembl version suffix if present
        ensembl = re.sub(r"\.\d+$", "", ensembl)

        if ensembl and symbol and symbol.lower() != "nan":
            mapping[ensembl] = symbol

    return mapping


def map_genes_to_symbols(
    genes: list[str],
    ensembl_to_symbol: dict[str, str],
    keep_unmapped: bool = False,
) -> list[str]:
    """
    Map a list of Ensembl IDs to gene symbols.
    """
    mapped = []
    for g in genes:
        base = re.sub(r"\.\d+$", "", str(g).strip())
        if base in ensembl_to_symbol:
            mapped.append(ensembl_to_symbol[base])
        elif keep_unmapped:
            mapped.append(base)
    return mapped


def map_modules_to_symbols(
    modules: dict[int, list[str]],
    ensembl_to_symbol: dict[str, str],
    deduplicate: bool = True,
) -> dict[int, list[str]]:
    """
    Convert module gene lists from Ensembl IDs to gene symbols.
    """
    out = {}
    for module_id, genes in modules.items():
        mapped = map_genes_to_symbols(genes, ensembl_to_symbol, keep_unmapped=False)

        if deduplicate:
            seen = set()
            deduped = []
            for g in mapped:
                if g not in seen:
                    deduped.append(g)
                    seen.add(g)
            mapped = deduped

        out[module_id] = mapped
    return out


def module_symbol_table(
    modules: dict[int, list[str]],
    ensembl_to_symbol: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for module_id, genes in modules.items():
        for g in genes:
            base = re.sub(r"\.\d+$", "", str(g).strip())
            rows.append(
                {
                    "module": module_id,
                    "ensembl_gene_id": base,
                    "gene_symbol": ensembl_to_symbol.get(base, pd.NA),
                }
            )
    return pd.DataFrame(rows)
