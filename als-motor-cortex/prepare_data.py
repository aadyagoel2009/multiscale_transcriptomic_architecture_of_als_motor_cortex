from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import subprocess
import textwrap

import numpy as np
import pandas as pd
import os

from ensembl_to_symbol import convert_counts_ensembl_to_symbol


PROJECT_DIR = Path(__file__).resolve().parent
REACTOME_GMT = PROJECT_DIR / "ReactomePathways.gmt"


@dataclass
class PreparedData:
    counts_symbol: pd.DataFrame  # sample_id x SYMBOL (raw counts after ENSG->symbol)
    expr_logcpm: pd.DataFrame  # sample_id x SYMBOL (after filtering + logCPM)
    pathway_activity: pd.DataFrame  # pathway x sample_id (GSVA output)
    kept_genes: list[str]  # SYMBOL genes kept after filtering
    gene_id_type: str  # always "symbol" here


def matrix_requirements(counts):
    if not isinstance(counts, pd.DataFrame):
        raise TypeError("counts_matrix must be a pandas DataFrame")

    # Ensure all columns are numeric
    if counts.select_dtypes(include=[np.number]).shape[1] != counts.shape[1]:
        nonnum = counts.columns[
            counts.dtypes.apply(lambda x: not np.issubdtype(x, np.number))
        ].tolist()
        raise ValueError(f"counts_matrix has non-numeric columns: {nonnum}")


def filter_genes_by_cpm(counts, min_cpm=1.0, min_samples_frac=0.10):
    """
    Keep genes with CPM >= min_cpm in at least min_samples_frac of samples.
    want roughly 8000-15000 genes left post-filtering
    """
    matrix_requirements(counts)

    libsize = counts.sum(axis=1).replace(0, np.nan)
    cpm = counts.div(libsize, axis=0) * 1e6
    cpm = cpm.fillna(0.0)

    min_samples = int(np.ceil(min_samples_frac * counts.shape[0]))
    keep = (cpm >= min_cpm).sum(axis=0) >= min_samples
    return counts.loc[:, keep.to_numpy()]


def normalize_logcpm(counts, prior_count=1.0):
    """
    logCPM = log2(CPM + prior_count)
    Output is continuous and works well for GSVA.
    """
    matrix_requirements(counts)

    libsize = counts.sum(axis=1).replace(0, np.nan)
    cpm = counts.div(libsize, axis=0) * 1e6
    cpm = cpm.fillna(0.0)

    expr = np.log2(cpm + float(prior_count))
    return pd.DataFrame(expr, index=counts.index, columns=counts.columns)


# GSVA via R
def run_gsva_r(
    expr_log,
    gmt_path=REACTOME_GMT,
    method="gsva",
    kcdf="Gaussian",
    mx_diff=True,
    parallel_sz=1,
):
    """
    Runs GSVA in R (GSVA::gsva).
    Input: expr_log is sample_id x gene_symbol
    Output: pathway x sample_id
    """
    gmt_path = Path(gmt_path)
    if not gmt_path.exists():
        raise FileNotFoundError(f"Reactome GMT not found at: {gmt_path}")

    # GSVA expects genes x samples
    expr_r = expr_log.T

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        expr_path = td / "expr.tsv"
        out_path = td / "gsva_out.tsv"

        expr_r.to_csv(expr_path, sep="\t")

        r_code = textwrap.dedent(
            f"""
        suppressPackageStartupMessages(library(GSVA))
        suppressPackageStartupMessages(library(GSEABase))

        expr <- read.table("{expr_path.as_posix()}", header=TRUE, sep="\\t", check.names=FALSE)

        # pandas often writes rownames into the first column
        if ("Unnamed: 0" %in% colnames(expr)) {{
          rownames(expr) <- expr[["Unnamed: 0"]]
          expr[["Unnamed: 0"]] <- NULL
        }} else {{
          rn <- expr[[1]]
          rownames(expr) <- rn
          expr[[1]] <- NULL
        }}

        expr <- as.matrix(expr)
        gset <- getGmt("{gmt_path.as_posix()}")

        gsvaPar <- gsvaParam(
            exprData = expr,
            geneSets = gset,
            kcdf = "{kcdf}",
            maxDiff = {str(mx_diff).upper()}
        )

        res <- gsva(gsvaPar, verbose=FALSE)

        write.table(res, file="{out_path.as_posix()}", sep="\\t", quote=FALSE, col.names=NA)
        """
        )

        cmd = ["Rscript", "-e", r_code]
        try:
            env = os.environ.copy()
            subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
        except FileNotFoundError as e:
            raise RuntimeError(
                "Rscript not found. Install R, then install the R packages GSVA and GSEABase."
            ) from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                "GSVA R run failed.\n" f"STDERR:\n{e.stderr}\n\nSTDOUT:\n{e.stdout}"
            ) from e

        return pd.read_csv(out_path, sep="\t", index_col=0)


def prepare_data_for_clustering(
    counts_matrix_ensembl,
    *,
    do_filter=True,
    min_cpm=1.0,
    min_samples_frac=0.10,
    prior_count=1.0,
    gsva_method="gsva",
    gsva_kcdf="Gaussian",
    gsva_mx_diff=True,
    gsva_parallel_sz=1,
):
    """
    Pipeline:
      ENSG counts -> SYMBOL counts -> (optional) CPM filter -> logCPM -> GSVA (Reactome) -> pathway scores
    """
    matrix_requirements(counts_matrix_ensembl)

    # ENSG -> SYMBOL
    counts_symbol = convert_counts_ensembl_to_symbol(counts_matrix_ensembl)

    # ensure numeric after conversion
    counts_symbol = counts_symbol.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    matrix_requirements(counts_symbol)

    # Filter on SYMBOL counts
    counts_use = counts_symbol
    if do_filter:
        counts_use = filter_genes_by_cpm(
            counts_use, min_cpm=min_cpm, min_samples_frac=min_samples_frac
        )

    kept_genes = counts_use.columns.astype(str).tolist()

    # Normalize (logCPM)
    expr_log = normalize_logcpm(counts_use, prior_count=prior_count)

    # GSVA on ReactomePathways.gmt
    pathway_activity = run_gsva_r(
        expr_log,
        gmt_path=REACTOME_GMT,
        method=gsva_method,
        kcdf=gsva_kcdf,
        mx_diff=gsva_mx_diff,
        parallel_sz=gsva_parallel_sz,
    )

    return PreparedData(
        counts_symbol=counts_symbol,
        expr_logcpm=expr_log,
        pathway_activity=pathway_activity,
        kept_genes=kept_genes,
        gene_id_type="symbol",
    )
