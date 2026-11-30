from __future__ import annotations
import csv
import gzip
import re
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
GTF = PROJECT_DIR / "gencode.v49.primary_assembly.annotation.gtf"
MAP_CSV = PROJECT_DIR / "ensembl_to_symbol.csv"

_gene_id_re = re.compile(r'gene_id "([^"]+)"')
_gene_name_re = re.compile(r'gene_name "([^"]+)"')


def _open_text(path):
    return (
        gzip.open(path, "rt")
        if path.suffix == ".gz"
        else open(path, "r", encoding="utf-8")
    )


def build_mapping_csv_if_missing(gtf_path=GTF, out_csv=MAP_CSV):
    """
    Creates ensembl_to_symbol.csv from the GENCODE GTF if it doesn't exist.
    Strips Ensembl version suffix: ENSG... .2 -> ENSG...
    """
    if out_csv.exists():
        return out_csv

    if not gtf_path.exists():
        raise FileNotFoundError(f"GENCODE GTF not found at: {gtf_path}\n")

    seen = set()
    n_written = 0

    with _open_text(gtf_path) as fin, out_csv.open("w", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(["ensembl", "symbol"])

        for line in fin:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            if parts[2] != "gene":
                continue

            attrs = parts[8]
            m_id = _gene_id_re.search(attrs)
            m_name = _gene_name_re.search(attrs)
            if not (m_id and m_name):
                continue

            ensembl = m_id.group(1).split(".")[0]
            symbol = m_name.group(1)

            if ensembl in seen:
                continue
            seen.add(ensembl)
            w.writerow([ensembl, symbol])
            n_written += 1

    print(f"[ensembl_to_symbol.py] wrote {n_written} mappings to {out_csv}")
    return out_csv


def _strip_ver(x):
    return str(x).split(".")[0]


def convert_counts_ensembl_to_symbol(counts_matrix, map_csv=MAP_CSV):
    """
    Converts sample x ENSG counts_matrix into sample x SYMBOL matrix.
    Collapses duplicates by sum.
    """
    if not map_csv.exists():
        build_mapping_csv_if_missing(out_csv=map_csv)

    mapping = pd.read_csv(map_csv)
    if "ensembl" not in mapping.columns or "symbol" not in mapping.columns:
        raise ValueError("Mapping CSV must have columns: ensembl, symbol")

    mapping = mapping[["ensembl", "symbol"]].dropna()
    mapping["ensembl"] = mapping["ensembl"].astype(str).map(_strip_ver)
    mapping["symbol"] = mapping["symbol"].astype(str)

    mapp_dict = dict(zip(mapping["ensembl"], mapping["symbol"]))

    cols = [_strip_ver(c) for c in counts_matrix.columns.astype(str)]
    mapped = pd.Index([mapp_dict.get(c) for c in cols])
    keep = mapped.notna()

    out = counts_matrix.loc[:, keep].copy()
    out.columns = mapped[keep].astype(str)

    out = out.T.groupby(level=0).sum().T
    return out
