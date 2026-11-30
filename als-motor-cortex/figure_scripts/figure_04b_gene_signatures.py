from __future__ import annotations

import os
import gzip
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from load_data import build_data_multiindex_matrix


DATA_DIR = (
    Path(
        os.environ.get(
            "ALS_BULK_DATA",
            Path(__file__).resolve().parents[1] / "data" / "Postmortem_Tissue_Core",
        )
    )
    .expanduser()
    .resolve()
)
RESULTS_ROOT = PROJECT_ROOT / "results_motor_cortex"

LABELS_PATH = RESULTS_ROOT / "labels_k7.csv"

OUT_DIR = RESULTS_ROOT / "published_subtype_overlap"
SIGNATURE_FILE = PROJECT_ROOT / "published_subtype_gene_signatures_used.csv"

MIN_MATCHED_GENES_PER_SIGNATURE = 5


# Figure text formatting
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 13
TICK_LABEL_FONT_SIZE = 11
COLORBAR_LABEL_FONT_SIZE = 12
COLORBAR_TICK_FONT_SIZE = 10
HEATMAP_VALUE_FONT_SIZE = 10

FONT_WEIGHT = "bold"


TISSUE_FILES = [
    "BA4_Motor_Cortex_counts.csv",
    "Cortex_Motor_BA4_counts.csv",
    "Cortex_Motor_Unspecified_counts.csv",
    "Lateral_Motor_Cortex_counts.csv",
    "Medial_Motor_Cortex_counts.csv",
    "Motor_Cortex_counts.csv",
    "Motor_Cortex_Lateral_counts.csv",
    "Motor_Cortex_Medial_counts.csv",
    "Primary_Motor_Cortex_L_counts.csv",
    "Primary_Motor_Cortex_M_counts.csv",
]


PREFERRED_SUBTYPE_ORDER = ["ALS-Ox", "ALS-Glia", "ALS-TD", "ALS-Neu", "ALS-TE"]


@dataclass
class PublishedGeneSignatureComparisonResult:
    sample_level: pd.DataFrame
    cluster_mean_scores: pd.DataFrame
    cluster_median_scores: pd.DataFrame
    cluster_best_match: pd.DataFrame
    signature_overlap_summary: pd.DataFrame
    kruskal_tests: pd.DataFrame
    cluster_vs_rest_tests: pd.DataFrame
    signatures_used: pd.DataFrame


def normalize_gene_symbol(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def strip_ensembl_version(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().split(".")[0]


def looks_like_ensembl(value: object) -> bool:
    s = str(value).strip().upper()
    return s.startswith("ENSG") or s.startswith("ENST") or s.startswith("ENSP")


def looks_like_gene_symbol(value: object) -> bool:
    s = normalize_gene_symbol(value)

    if s == "":
        return False

    if looks_like_ensembl(s):
        return False

    if len(s) > 25:
        return False

    if s.startswith("SRR") or s.startswith("ERR") or s.startswith("SAMN"):
        return False

    return bool(re.match(r"^[A-Z][A-Z0-9\-.]*$", s))


def extract_symbol_from_value(value: object) -> str:
    raw = str(value).strip()

    if raw == "":
        return ""

    pieces = re.split(r"[|,;:\s]+", raw)

    candidates = []

    for piece in pieces:
        piece = piece.strip().strip("'").strip('"')
        piece = piece.replace("(", "").replace(")", "")
        piece = normalize_gene_symbol(piece)

        if looks_like_gene_symbol(piece):
            candidates.append(piece)

    if candidates:
        return candidates[-1]

    clean = normalize_gene_symbol(raw)

    if looks_like_gene_symbol(clean):
        return clean

    return ""


def order_subtype_columns(columns: list[str]) -> list[str]:
    ordered = [x for x in PREFERRED_SUBTYPE_ORDER if x in columns]
    remaining = [x for x in columns if x not in ordered]
    return ordered + remaining


def bh_fdr(pvalues) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    out = np.full(pvalues.shape, np.nan, dtype=float)

    valid = np.isfinite(pvalues)

    if valid.sum() == 0:
        return out

    p = pvalues[valid]
    m = len(p)

    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)

    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    adjusted = np.empty_like(p)
    adjusted[order] = adjusted_sorted

    out[valid] = adjusted

    return out


def load_published_gene_signatures(signature_file: Path) -> pd.DataFrame:
    """Load the archived signatures used for the gene-level comparison."""
    signatures = pd.read_csv(signature_file)
    required = {"published_subtype", "gene_symbol", "direction", "signature_source"}
    missing = required.difference(signatures.columns)
    if missing:
        raise ValueError(f"Missing columns in {signature_file}: {sorted(missing)}")
    if set(signatures["published_subtype"]) != set(PREFERRED_SUBTYPE_ORDER):
        raise ValueError(f"Expected all five ALS signatures in {signature_file}")
    if not signatures["direction"].isin({"up", "down"}).all():
        raise ValueError(f"Expected signed gene directions in {signature_file}")
    return signatures


def load_cluster_labels(labels_path: Path) -> pd.DataFrame:
    df = pd.read_csv(labels_path)

    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        out = pd.DataFrame(
            {
                "sample_id": df.iloc[:, 0].astype(str),
                "cluster": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
            }
        )

        out = out.dropna(subset=["cluster"]).copy()
        out["cluster"] = out["cluster"].astype(int)

        return out

    sample_candidates = [c for c in df.columns if "sample" in str(c).lower()]
    cluster_candidates = [c for c in df.columns if "cluster" in str(c).lower()]

    if len(sample_candidates) >= 1 and len(cluster_candidates) >= 1:
        out = pd.DataFrame(
            {
                "sample_id": df[sample_candidates[0]].astype(str),
                "cluster": pd.to_numeric(df[cluster_candidates[0]], errors="coerce"),
            }
        )

        out = out.dropna(subset=["cluster"]).copy()
        out["cluster"] = out["cluster"].astype(int)

        return out

    raise ValueError(
        f"Could not parse cluster labels from {labels_path}. "
        f"Columns found: {list(df.columns)}"
    )


def flatten_columns_or_index(values) -> list[str]:
    if isinstance(values, pd.MultiIndex):
        return values.get_level_values(-1).astype(str).tolist()

    return values.astype(str).tolist()


def orient_counts_matrix(
    counts_matrix: pd.DataFrame,
    cluster_labels: pd.DataFrame,
) -> pd.DataFrame:
    sample_ids = set(cluster_labels["sample_id"].astype(str))

    counts_matrix = counts_matrix.copy()

    flat_columns = flatten_columns_or_index(counts_matrix.columns)
    flat_index = flatten_columns_or_index(counts_matrix.index)

    column_overlap = len(sample_ids.intersection(set(flat_columns)))
    index_overlap = len(sample_ids.intersection(set(flat_index)))

    if column_overlap == 0 and index_overlap == 0:
        raise ValueError(
            "Could not match sample IDs to either rows or columns of counts_matrix."
        )

    if column_overlap >= index_overlap:
        oriented = counts_matrix.copy()
        oriented.columns = flat_columns
    else:
        oriented = counts_matrix.T.copy()
        oriented.columns = flat_index

    return oriented


def log2_cpm_normalize(counts_gene_by_sample: pd.DataFrame) -> pd.DataFrame:
    counts = counts_gene_by_sample.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    counts[counts < 0] = 0.0

    library_sizes = counts.sum(axis=0)
    bad_samples = library_sizes[library_sizes <= 0].index.tolist()

    if bad_samples:
        raise ValueError(f"Samples with zero library size: {bad_samples[:10]}")

    cpm = counts.div(library_sizes, axis=1) * 1_000_000.0
    log_cpm = np.log2(cpm + 1.0)

    return log_cpm


def infer_gene_symbols_from_index(index) -> pd.Series:
    if isinstance(index, pd.MultiIndex):
        best_level = 0
        best_score = -1

        for level_number in range(index.nlevels):
            values = index.get_level_values(level_number).astype(str).tolist()
            subset = values[: min(len(values), 5000)]

            score = sum(
                looks_like_gene_symbol(extract_symbol_from_value(v)) for v in subset
            )

            if score > best_score:
                best_score = score
                best_level = level_number

        symbols = [
            extract_symbol_from_value(v)
            for v in index.get_level_values(best_level).astype(str).tolist()
        ]

        return pd.Series(symbols, index=index)

    symbols = [extract_symbol_from_value(v) for v in index.astype(str).tolist()]
    return pd.Series(symbols, index=index)


def flatten_long_df_for_mapping(long_df: pd.DataFrame) -> pd.DataFrame:
    df = long_df.copy()

    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    elif df.index.name is not None:
        df = df.reset_index()

    df.columns = [str(c) for c in df.columns]

    return df


def local_symbol_column_candidates(df: pd.DataFrame) -> list[str]:
    allowed_name_terms = [
        "symbol",
        "gene_symbol",
        "hgnc",
        "gene_name",
        "external_gene_name",
        "gene.name",
        "geneName",
    ]

    blocked_name_terms = [
        "patient",
        "sample",
        "file",
        "data_file",
        "count",
        "barcode",
        "case",
        "donor",
        "subject",
        "run",
    ]

    out = []

    for col in df.columns:
        lower = str(col).lower()

        if any(term in lower for term in blocked_name_terms):
            continue

        if any(term.lower() in lower for term in allowed_name_terms):
            vals = df[col].dropna().astype(str).drop_duplicates().head(5000)

            symbol_like_count = sum(
                looks_like_gene_symbol(extract_symbol_from_value(v)) for v in vals
            )

            if symbol_like_count >= 25:
                out.append(col)

    return out


def map_expression_using_long_df(
    expression_gene_by_sample: pd.DataFrame,
    long_df: pd.DataFrame,
) -> pd.DataFrame | None:
    df = flatten_long_df_for_mapping(long_df)

    expr = expression_gene_by_sample.copy()
    expr.index = expr.index.astype(str)

    expr_ids = [strip_ensembl_version(x) for x in expr.index]
    expr_id_set = set(expr_ids)

    id_cols = []

    for col in df.columns:
        vals = df[col].dropna().astype(str).drop_duplicates().head(20000)

        if vals.empty:
            continue

        cleaned_vals = vals.map(strip_ensembl_version)
        overlap = len(set(cleaned_vals).intersection(expr_id_set))

        if overlap > 0:
            id_cols.append(col)

    symbol_cols = local_symbol_column_candidates(df)

    print("Candidate gene ID columns from long_df:", id_cols)
    print("Candidate gene symbol columns from long_df:", symbol_cols)

    if not id_cols or not symbol_cols:
        return None

    best_mapped = None
    best_count = 0
    best_pair = None

    for id_col in id_cols:
        for symbol_col in symbol_cols:
            temp = df[[id_col, symbol_col]].dropna().copy()

            temp["clean_id"] = temp[id_col].map(strip_ensembl_version)
            temp["clean_symbol"] = temp[symbol_col].map(extract_symbol_from_value)

            temp = temp[temp["clean_id"] != ""]
            temp = temp[temp["clean_symbol"] != ""]

            if temp.empty:
                continue

            temp = temp.drop_duplicates(subset=["clean_id", "clean_symbol"])

            id_to_symbol = (
                temp.groupby("clean_id")["clean_symbol"]
                .agg(lambda x: x.value_counts().index[0])
                .to_dict()
            )

            mapped_symbols = [id_to_symbol.get(x, "") for x in expr_ids]
            mapped_count = sum(x != "" for x in mapped_symbols)

            if mapped_count > best_count:
                mapped = expr.copy()
                mapped.index = mapped_symbols
                mapped = mapped.loc[[x != "" for x in mapped.index]].copy()

                if not mapped.empty:
                    mapped = mapped.groupby(mapped.index).mean()

                best_mapped = mapped
                best_count = mapped_count
                best_pair = (id_col, symbol_col)

    if best_mapped is None or best_count == 0:
        return None

    print(
        f"Mapped {best_count} expression rows to gene symbols using long_df columns: "
        f"{best_pair[0]} -> {best_pair[1]}"
    )

    return best_mapped


def parse_gtf_gene_id_to_symbol(gtf_path: Path) -> dict[str, str]:
    opener = gzip.open if str(gtf_path).endswith(".gz") else open

    mapping = {}

    try:
        with opener(gtf_path, "rt", errors="ignore") as handle:
            for line in handle:
                if line.startswith("#"):
                    continue

                parts = line.rstrip("\n").split("\t")

                if len(parts) < 9:
                    continue

                feature_type = parts[2]
                attributes = parts[8]

                if feature_type != "gene":
                    continue

                gene_id_match = re.search(r'gene_id "([^"]+)"', attributes)
                gene_name_match = re.search(r'gene_name "([^"]+)"', attributes)

                if gene_id_match and gene_name_match:
                    gene_id = strip_ensembl_version(gene_id_match.group(1))
                    gene_name = normalize_gene_symbol(gene_name_match.group(1))

                    if gene_id and gene_name:
                        mapping[gene_id] = gene_name
    except Exception:
        return {}

    return mapping


def map_expression_using_mapping_dict(
    expression_gene_by_sample: pd.DataFrame,
    mapping: dict[str, str],
    source_name: str,
) -> pd.DataFrame | None:
    expr = expression_gene_by_sample.copy()
    expr.index = expr.index.astype(str)

    expr_ids = [strip_ensembl_version(x) for x in expr.index]
    mapped_symbols = [mapping.get(x, "") for x in expr_ids]

    mapped_count = sum(x != "" for x in mapped_symbols)

    if mapped_count == 0:
        return None

    mapped = expr.copy()
    mapped.index = mapped_symbols
    mapped = mapped.loc[[x != "" for x in mapped.index]].copy()

    if not mapped.empty:
        mapped = mapped.groupby(mapped.index).mean()

    print(f"Mapped {mapped_count} expression rows to symbols using {source_name}")

    return mapped


def find_mapping_files() -> list[Path]:
    patterns = [
        "*gene*symbol*.csv",
        "*gene*symbol*.tsv",
        "*gene*map*.csv",
        "*gene*map*.tsv",
        "*annotation*.csv",
        "*annotation*.tsv",
        "*biomart*.csv",
        "*biomart*.tsv",
        "*.gtf",
        "*.gtf.gz",
        "*.gff",
        "*.gff3",
        "*.gff3.gz",
    ]

    files = []

    for root in [PROJECT_ROOT, DATA_DIR]:
        if root.exists():
            for pattern in patterns:
                files.extend(root.rglob(pattern))

    return sorted(set(files))


def try_mapping_file(
    expression_gene_by_sample: pd.DataFrame,
    mapping_file: Path,
) -> pd.DataFrame | None:
    suffixes = "".join(mapping_file.suffixes).lower()

    if suffixes.endswith(".gtf") or suffixes.endswith(".gtf.gz"):
        mapping = parse_gtf_gene_id_to_symbol(mapping_file)

        if mapping:
            return map_expression_using_mapping_dict(
                expression_gene_by_sample,
                mapping,
                f"GTF file {mapping_file}",
            )

        return None

    try:
        if mapping_file.suffix.lower() == ".tsv":
            gene_map = pd.read_csv(mapping_file, sep="\t")
        else:
            gene_map = pd.read_csv(mapping_file)
    except Exception:
        return None

    if gene_map.empty or gene_map.shape[1] < 2:
        return None

    columns = list(gene_map.columns)

    id_candidates = [
        c
        for c in columns
        if (
            "ensembl" in str(c).lower() or str(c).lower() in {"gene_id", "geneid", "id"}
        )
    ]

    symbol_candidates = [
        c
        for c in columns
        if (
            "symbol" in str(c).lower()
            or "gene_name" in str(c).lower()
            or "hgnc" in str(c).lower()
            or str(c).lower() in {"external_gene_name", "name"}
        )
    ]

    if not id_candidates or not symbol_candidates:
        return None

    expr = expression_gene_by_sample.copy()
    expr.index = expr.index.astype(str)

    expr_clean_ids = [strip_ensembl_version(x) for x in expr.index]

    best_mapped = None
    best_count = 0
    best_pair = None

    for id_col in id_candidates:
        for symbol_col in symbol_candidates:
            temp = gene_map[[id_col, symbol_col]].dropna().copy()

            temp["clean_id"] = temp[id_col].map(strip_ensembl_version)
            temp["clean_symbol"] = temp[symbol_col].map(normalize_gene_symbol)

            temp = temp[temp["clean_id"] != ""]
            temp = temp[temp["clean_symbol"] != ""]

            id_to_symbol = dict(zip(temp["clean_id"], temp["clean_symbol"]))

            mapped_symbols = [id_to_symbol.get(x, "") for x in expr_clean_ids]
            mapped_count = sum(x != "" for x in mapped_symbols)

            if mapped_count > best_count:
                mapped = expr.copy()
                mapped.index = mapped_symbols
                mapped = mapped.loc[[x != "" for x in mapped.index]].copy()

                if not mapped.empty:
                    mapped = mapped.groupby(mapped.index).mean()

                best_mapped = mapped
                best_count = mapped_count
                best_pair = (id_col, symbol_col)

    if best_mapped is None or best_count == 0:
        return None

    print(
        f"Mapped {best_count} genes using mapping file: {mapping_file} "
        f"with columns {best_pair[0]} -> {best_pair[1]}"
    )

    return best_mapped


def map_ensembl_to_symbols_with_mygene(
    gene_ids: list[str],
    out_csv: Path,
) -> dict[str, str]:
    unique_ids = sorted(set(strip_ensembl_version(x) for x in gene_ids if x != ""))

    if not unique_ids:
        return {}

    if out_csv.exists():
        cached = pd.read_csv(out_csv)

        if {"query", "symbol"}.issubset(cached.columns):
            mapping = dict(
                zip(
                    cached["query"].map(strip_ensembl_version),
                    cached["symbol"].map(normalize_gene_symbol),
                )
            )
            mapping = {k: v for k, v in mapping.items() if k and v}

            if mapping:
                print(f"Loaded cached MyGene mapping from {out_csv}")
                return mapping

    print("Trying online MyGene.info Ensembl-to-symbol mapping...")

    rows = []
    batch_size = 1000

    for start in range(0, len(unique_ids), batch_size):
        batch = unique_ids[start : start + batch_size]

        data = urllib.parse.urlencode(
            {
                "q": ",".join(batch),
                "scopes": "ensembl.gene",
                "fields": "symbol",
                "species": "human",
                "as_dataframe": "false",
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            "https://mygene.info/v3/querymany",
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )

        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            print(f"MyGene mapping failed on batch starting {start}: {exc}")
            return {}

        for item in payload:
            query = strip_ensembl_version(item.get("query", ""))
            symbol = normalize_gene_symbol(item.get("symbol", ""))

            if query and symbol:
                rows.append({"query": query, "symbol": symbol})

        time.sleep(0.2)

    if not rows:
        return {}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop_duplicates().to_csv(out_csv, index=False)

    mapping = dict((row["query"], row["symbol"]) for row in rows)

    print(f"Saved MyGene mapping to {out_csv}")

    return mapping


def apply_gene_symbol_mapping(
    expression_gene_by_sample: pd.DataFrame,
    long_df: pd.DataFrame,
) -> pd.DataFrame:
    expr = expression_gene_by_sample.copy()

    inferred_symbols = infer_gene_symbols_from_index(expr.index)
    symbol_count = sum(s != "" for s in inferred_symbols)

    if symbol_count >= 100:
        mapped = expr.copy()
        mapped.index = inferred_symbols.values
        mapped = mapped.loc[[x != "" for x in mapped.index]].copy()
        mapped = mapped.groupby(mapped.index).mean()

        print(
            f"Using gene symbols inferred directly from expression index: "
            f"{symbol_count} genes"
        )

        return mapped

    mapped_from_long = map_expression_using_long_df(expr, long_df)

    if mapped_from_long is not None and mapped_from_long.shape[0] >= 100:
        return mapped_from_long

    for mapping_file in find_mapping_files():
        mapped = try_mapping_file(expr, mapping_file)

        if mapped is not None and mapped.shape[0] >= 100:
            return mapped

    expr_ids = [strip_ensembl_version(x) for x in expr.index.astype(str)]

    if sum(looks_like_ensembl(x) for x in expr_ids[: min(len(expr_ids), 5000)]) >= 100:
        mygene_cache = OUT_DIR / "gene_id_to_symbol_mygene_cache.csv"
        mygene_mapping = map_ensembl_to_symbols_with_mygene(expr_ids, mygene_cache)

        if mygene_mapping:
            mapped = map_expression_using_mapping_dict(
                expr,
                mygene_mapping,
                "MyGene.info",
            )

            if mapped is not None and mapped.shape[0] >= 100:
                return mapped

    diagnostics_dir = OUT_DIR / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    long_df_preview = flatten_long_df_for_mapping(long_df).head(200)

    pd.DataFrame(
        {
            "expression_index_example": [str(x) for x in expr.index[:200]],
            "inferred_symbol": [str(x) for x in inferred_symbols.iloc[:200]],
        }
    ).to_csv(
        diagnostics_dir / "expression_gene_id_mapping_diagnostics.csv",
        index=False,
    )

    long_df_preview.to_csv(
        diagnostics_dir / "long_df_preview_for_gene_mapping.csv",
        index=False,
    )

    raise ValueError(
        "Could not map expression rows to gene symbols.\n\n"
        f"Wrote diagnostic files here:\n"
        f"{diagnostics_dir / 'expression_gene_id_mapping_diagnostics.csv'}\n"
        f"{diagnostics_dir / 'long_df_preview_for_gene_mapping.csv'}\n\n"
        "The long_df does not contain a real gene-symbol column, and no local "
        "annotation/mapping file or online MyGene mapping worked."
    )


def zscore_genes_across_samples(
    expression_gene_by_sample: pd.DataFrame,
) -> pd.DataFrame:
    means = expression_gene_by_sample.mean(axis=1)
    stds = expression_gene_by_sample.std(axis=1, ddof=0).replace(0, np.nan)

    z = expression_gene_by_sample.sub(means, axis=0).div(stds, axis=0)
    z = z.fillna(0.0)

    return z


def compute_signature_scores(
    expression_gene_by_sample: pd.DataFrame,
    signatures: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    z_expr = zscore_genes_across_samples(expression_gene_by_sample)
    available_genes = set(z_expr.index.astype(str))

    subtype_scores = {}
    summary_rows = []

    subtype_order = order_subtype_columns(
        list(dict.fromkeys(signatures["published_subtype"].astype(str).tolist()))
    )

    for subtype in subtype_order:
        sub = signatures[signatures["published_subtype"].astype(str) == subtype].copy()

        up_genes = sorted(
            set(sub.loc[sub["direction"] == "up", "gene_symbol"]).intersection(
                available_genes
            )
        )

        down_genes = sorted(
            set(sub.loc[sub["direction"] == "down", "gene_symbol"]).intersection(
                available_genes
            )
        )

        all_signature_genes = sorted(set(sub["gene_symbol"]))
        found_genes = sorted(set(up_genes).union(down_genes))
        missing_genes = sorted(set(all_signature_genes).difference(available_genes))

        if len(found_genes) < MIN_MATCHED_GENES_PER_SIGNATURE:
            raise ValueError(
                f"{subtype} has only {len(found_genes)} matched genes in the "
                "expression matrix.\n\n"
                f"Expression index examples: {list(expression_gene_by_sample.index[:20])}\n\n"
                f"Matched genes: {found_genes}\n\n"
                f"Missing examples: {missing_genes[:30]}"
            )

        if up_genes:
            up_score = z_expr.loc[up_genes].mean(axis=0)
        else:
            up_score = pd.Series(0.0, index=z_expr.columns)

        if down_genes:
            down_score = z_expr.loc[down_genes].mean(axis=0)
            score = up_score - down_score
        else:
            score = up_score

        subtype_scores[subtype] = score

        summary_rows.append(
            {
                "published_subtype": subtype,
                "n_signature_genes_total": len(all_signature_genes),
                "n_up_genes_total": int((sub["direction"] == "up").sum()),
                "n_down_genes_total": int((sub["direction"] == "down").sum()),
                "n_matched_genes_total": len(found_genes),
                "n_matched_up_genes": len(up_genes),
                "n_matched_down_genes": len(down_genes),
                "matched_fraction": len(found_genes) / len(all_signature_genes),
                "matched_genes": ";".join(found_genes),
                "missing_genes": ";".join(missing_genes),
            }
        )

    score_df = pd.DataFrame(subtype_scores)
    score_df.index.name = "sample_id"
    score_df = score_df.reset_index()

    subtype_cols = subtype_order

    score_df["best_published_subtype_by_score"] = score_df[subtype_cols].idxmax(axis=1)

    score_df["best_published_score"] = score_df[subtype_cols].max(axis=1)

    sorted_scores = np.sort(score_df[subtype_cols].values, axis=1)

    score_df["second_best_published_score"] = sorted_scores[:, -2]
    score_df["published_score_margin"] = (
        score_df["best_published_score"] - score_df["second_best_published_score"]
    )

    overlap_summary = pd.DataFrame(summary_rows)

    return score_df, overlap_summary


def compute_cluster_summary(
    sample_level: pd.DataFrame,
    subtype_cols: list,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    subtype_cols = order_subtype_columns(subtype_cols)

    cluster_mean_scores = (
        sample_level.groupby("cluster")[subtype_cols].mean().sort_index()
    )

    cluster_median_scores = (
        sample_level.groupby("cluster")[subtype_cols].median().sort_index()
    )

    rows = []

    for cluster_id, row in cluster_mean_scores.iterrows():
        best_subtype = row.idxmax()
        second_scores = row.drop(labels=[best_subtype])

        rows.append(
            {
                "cluster": int(cluster_id),
                "best_published_subtype_by_mean_score": best_subtype,
                "best_mean_score": row[best_subtype],
                "second_best_published_subtype_by_mean_score": second_scores.idxmax(),
                "second_best_mean_score": second_scores.max(),
                "mean_score_margin": row[best_subtype] - second_scores.max(),
            }
        )

    cluster_best_match = pd.DataFrame(rows)

    return cluster_mean_scores, cluster_median_scores, cluster_best_match


def compute_statistical_tests(
    sample_level: pd.DataFrame,
    subtype_cols: list,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    subtype_cols = order_subtype_columns(subtype_cols)

    kruskal_rows = []
    cluster_vs_rest_rows = []

    clusters = sorted(sample_level["cluster"].unique())

    for subtype in subtype_cols:
        groups = [
            sample_level.loc[sample_level["cluster"] == cluster_id, subtype].dropna()
            for cluster_id in clusters
        ]

        if all(len(g) > 0 for g in groups):
            stat, p_value = kruskal(*groups)
        else:
            stat, p_value = np.nan, np.nan

        kruskal_rows.append(
            {
                "published_subtype": subtype,
                "kruskal_statistic": stat,
                "p_value": p_value,
            }
        )

        for cluster_id in clusters:
            in_cluster = sample_level.loc[
                sample_level["cluster"] == cluster_id, subtype
            ].dropna()

            out_cluster = sample_level.loc[
                sample_level["cluster"] != cluster_id, subtype
            ].dropna()

            if len(in_cluster) > 0 and len(out_cluster) > 0:
                u_stat, p_greater = mannwhitneyu(
                    in_cluster,
                    out_cluster,
                    alternative="greater",
                )
            else:
                u_stat, p_greater = np.nan, np.nan

            mean_in = in_cluster.mean()
            mean_out = out_cluster.mean()

            median_in = in_cluster.median()
            median_out = out_cluster.median()

            pooled_denominator = max(len(in_cluster) + len(out_cluster) - 2, 1)

            pooled_sd = np.sqrt(
                (
                    (len(in_cluster) - 1) * in_cluster.var(ddof=1)
                    + (len(out_cluster) - 1) * out_cluster.var(ddof=1)
                )
                / pooled_denominator
            )

            if pooled_sd > 0:
                cohen_d = (mean_in - mean_out) / pooled_sd
            else:
                cohen_d = np.nan

            cluster_vs_rest_rows.append(
                {
                    "cluster": int(cluster_id),
                    "published_subtype": subtype,
                    "n_cluster": len(in_cluster),
                    "n_rest": len(out_cluster),
                    "mean_cluster": mean_in,
                    "mean_rest": mean_out,
                    "mean_difference": mean_in - mean_out,
                    "median_cluster": median_in,
                    "median_rest": median_out,
                    "median_difference": median_in - median_out,
                    "cohen_d": cohen_d,
                    "mannwhitney_u": u_stat,
                    "p_value_greater": p_greater,
                }
            )

    kruskal_tests = pd.DataFrame(kruskal_rows)
    kruskal_tests["fdr"] = bh_fdr(kruskal_tests["p_value"].values)

    cluster_vs_rest_tests = pd.DataFrame(cluster_vs_rest_rows)
    cluster_vs_rest_tests["fdr"] = bh_fdr(
        cluster_vs_rest_tests["p_value_greater"].values
    )

    cluster_vs_rest_tests["subtype_order"] = cluster_vs_rest_tests[
        "published_subtype"
    ].map({name: i for i, name in enumerate(PREFERRED_SUBTYPE_ORDER)})

    cluster_vs_rest_tests = (
        cluster_vs_rest_tests.sort_values(
            ["fdr", "p_value_greater", "subtype_order", "cluster"]
        )
        .drop(columns=["subtype_order"])
        .reset_index(drop=True)
    )

    return kruskal_tests, cluster_vs_rest_tests


def style_colorbar(cbar, label: str) -> None:
    """Apply consistent bold formatting to a Matplotlib colorbar."""
    cbar.set_label(
        label,
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    cbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FONT_SIZE,
        width=1.2,
    )

    for tick_label in cbar.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)


def plot_mean_score_heatmap(
    cluster_mean_scores: pd.DataFrame,
    out_path: Path,
) -> None:
    plot_df = cluster_mean_scores.copy()
    plot_df = plot_df[order_subtype_columns(list(plot_df.columns))]

    vmax = np.nanmax(np.abs(plot_df.values))

    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    im = ax.imshow(
        plot_df.values,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_xticks(np.arange(plot_df.shape[1]))
    ax.set_xticklabels(
        plot_df.columns,
        rotation=45,
        ha="right",
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_yticks(np.arange(plot_df.shape[0]))
    ax.set_yticklabels(
        [f"C{int(c)}" for c in plot_df.index],
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_xlabel(
        "Published ALS subtype gene signature",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_ylabel(
        "Motor cortex cluster",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_title(
        "Published ALS subtype gene-signature scores across motor cortex clusters",
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )

    ax.tick_params(axis="both", which="major", width=1.2)

    for i in range(plot_df.shape[0]):
        for j in range(plot_df.shape[1]):
            value = plot_df.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=HEATMAP_VALUE_FONT_SIZE,
                fontweight=FONT_WEIGHT,
            )

    cbar = fig.colorbar(im, ax=ax)
    style_colorbar(cbar, "Mean sample-level signature score")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_signed_fdr_heatmap(
    cluster_vs_rest_tests: pd.DataFrame,
    out_path: Path,
) -> None:
    table = cluster_vs_rest_tests.copy()

    safe_fdr = table["fdr"].replace(0, np.nextafter(0, 1))

    table["signed_minus_log10_fdr"] = np.sign(table["mean_difference"]) * -np.log10(
        safe_fdr
    )

    plot_df = (
        table.pivot(
            index="cluster",
            columns="published_subtype",
            values="signed_minus_log10_fdr",
        )
        .sort_index()
        .fillna(0.0)
    )

    plot_df = plot_df[order_subtype_columns(list(plot_df.columns))]

    vmax = np.nanmax(np.abs(plot_df.values))

    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    im = ax.imshow(
        plot_df.values,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_xticks(np.arange(plot_df.shape[1]))
    ax.set_xticklabels(
        plot_df.columns,
        rotation=45,
        ha="right",
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_yticks(np.arange(plot_df.shape[0]))
    ax.set_yticklabels(
        [f"C{int(c)}" for c in plot_df.index],
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_xlabel(
        "Published ALS subtype gene signature",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_ylabel(
        "Motor cortex cluster",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_title(
        "Cluster-vs-rest enrichment of published ALS subtype signatures",
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )

    ax.tick_params(axis="both", which="major", width=1.2)

    for i in range(plot_df.shape[0]):
        for j in range(plot_df.shape[1]):
            value = plot_df.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=HEATMAP_VALUE_FONT_SIZE,
                fontweight=FONT_WEIGHT,
            )

    cbar = fig.colorbar(im, ax=ax)
    style_colorbar(cbar, "signed -log10(FDR)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def build_published_gene_signature_comparison() -> (
    PublishedGeneSignatureComparisonResult
):
    print("Loading cluster labels...")
    cluster_labels = load_cluster_labels(LABELS_PATH)

    print("Loading motor cortex count matrices...")
    long_df, counts_matrix, _ = build_data_multiindex_matrix(DATA_DIR, TISSUE_FILES)

    print("Orienting count matrix...")
    counts_gene_by_sample = orient_counts_matrix(counts_matrix, cluster_labels)

    print("Normalizing expression to log2(CPM + 1)...")
    log_expr = log2_cpm_normalize(counts_gene_by_sample)

    print("Applying gene-symbol mapping / cleanup...")
    gene_symbol_expr = apply_gene_symbol_mapping(log_expr, long_df)

    print("Loading published subtype gene signatures...")
    signatures = load_published_gene_signatures(SIGNATURE_FILE)

    print("Computing sample-level published subtype signature scores...")
    sample_scores, signature_overlap_summary = compute_signature_scores(
        gene_symbol_expr,
        signatures,
    )

    print("Merging scores with k=7 cluster labels...")
    sample_scores["sample_id"] = sample_scores["sample_id"].astype(str)
    cluster_labels["sample_id"] = cluster_labels["sample_id"].astype(str)

    sample_level = cluster_labels.merge(sample_scores, on="sample_id", how="inner")

    if sample_level.empty:
        raise ValueError(
            "No overlapping sample IDs between labels_k7.csv and expression matrix."
        )

    subtype_cols = order_subtype_columns(
        list(dict.fromkeys(signatures["published_subtype"].astype(str).tolist()))
    )

    print("Computing cluster-level summaries...")
    (
        cluster_mean_scores,
        cluster_median_scores,
        cluster_best_match,
    ) = compute_cluster_summary(sample_level, subtype_cols)

    print("Computing statistical tests...")
    kruskal_tests, cluster_vs_rest_tests = compute_statistical_tests(
        sample_level,
        subtype_cols,
    )

    return PublishedGeneSignatureComparisonResult(
        sample_level=sample_level,
        cluster_mean_scores=cluster_mean_scores,
        cluster_median_scores=cluster_median_scores,
        cluster_best_match=cluster_best_match,
        signature_overlap_summary=signature_overlap_summary,
        kruskal_tests=kruskal_tests,
        cluster_vs_rest_tests=cluster_vs_rest_tests,
        signatures_used=signatures,
    )


def save_outputs(
    result: PublishedGeneSignatureComparisonResult,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    result.signatures_used.to_csv(
        out_dir / "published_subtype_gene_signatures_used.csv",
        index=False,
    )

    result.sample_level.to_csv(
        out_dir / "sample_published_subtype_gene_signature_scores.csv",
        index=False,
    )

    result.cluster_mean_scores.to_csv(
        out_dir / "cluster_mean_published_subtype_gene_signature_scores.csv"
    )

    result.cluster_median_scores.to_csv(
        out_dir / "cluster_median_published_subtype_gene_signature_scores.csv"
    )

    result.cluster_best_match.to_csv(
        out_dir / "cluster_best_published_subtype_by_gene_signature_score.csv",
        index=False,
    )

    result.signature_overlap_summary.to_csv(
        out_dir / "published_gene_signature_overlap_summary.csv",
        index=False,
    )

    result.kruskal_tests.to_csv(
        out_dir / "published_subtype_gene_signature_kruskal_tests.csv",
        index=False,
    )

    result.cluster_vs_rest_tests.to_csv(
        out_dir / "published_subtype_gene_signature_cluster_vs_rest_tests.csv",
        index=False,
    )

    plot_mean_score_heatmap(
        result.cluster_mean_scores,
        out_dir / "figure_published_subtype_gene_signature_score_heatmap.png",
    )

    plot_signed_fdr_heatmap(
        result.cluster_vs_rest_tests,
        out_dir
        / "figure_published_subtype_gene_signature_cluster_vs_rest_fdr_heatmap.png",
    )


if __name__ == "__main__":
    result = build_published_gene_signature_comparison()
    save_outputs(result, OUT_DIR)

    print("\nSaved outputs to:")
    print(OUT_DIR)

    print("\nGene signature overlap summary:")
    print(result.signature_overlap_summary)

    print("\nCluster mean published subtype gene-signature scores:")
    print(result.cluster_mean_scores.round(3))

    print("\nCluster best published subtype by mean gene-signature score:")
    print(result.cluster_best_match.round(3))

    print("\nKruskal-Wallis tests:")
    print(result.kruskal_tests.round(4))

    print("\nTop cluster-vs-rest published subtype enrichments:")
    print(result.cluster_vs_rest_tests.head(20).round(4))
