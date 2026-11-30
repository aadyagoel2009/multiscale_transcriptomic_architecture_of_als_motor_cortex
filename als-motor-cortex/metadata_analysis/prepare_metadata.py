# Save/copy this file to:
# ./metadata_covariate_analysis_gsva_clinical_nonregion.py

from __future__ import annotations

import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency, kruskal

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from load_data import build_data_multiindex_matrix
from prepare_data import prepare_data_for_clustering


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

OUT_DIR = RESULTS_ROOT / "metadata_covariate_analysis_clinical_nonregion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_CLUSTERS = 7
REPS = 200
P_ITEM = 0.8
PCA_MAX_COMPONENTS = 50
BASE_SEED = 123
N_INIT = 10
MAX_ITER = 300

# Keep low for runtime. Increase later if needed.
N_PERMUTATIONS = 5

# This metadata validation script uses fast direct k-means rather than full
# consensus clustering for the covariate-adjusted sensitivity step.
# Your original labels_k7.csv remains the reference consensus clustering.
FAST_KMEANS_N_INIT = 25
MIN_SAMPLES_PER_COVARIATE = 30
MAX_CATEGORICAL_LEVELS = 25
MIN_RARE_CATEGORY_COUNT = 5

AUTO_SEARCH_METADATA_FILES = False

CLINICAL_METADATA_FILE = (
    DATA_DIR
    / "collections.postmortem_tissue_core.als_cases_with_multiple_datasets-export-2026-02-04T23:14:18.273476195Z.csv"
)
EXTRA_METADATA_PATHS = [CLINICAL_METADATA_FILE]

SELECTED_CLINICAL_COVARIATES = [
    "sex",
    "age_at_sample_collection",
    "age_at_death",
    "age_at_symptom_onset",
    "age_at_diagnosis",
    "disease_duration_in_months",
    "post_mortem_interval_in_hours",
    "ph",
    "education_in_years",
    "natural_handedness",
    "have_you_ever_been_a_smoker",
    "are_you_an_active_smoker",
    "alcohol_use",
    "current_alsfrs_r",
    "fvc_percent_predicted",
    "site",
    "site_sample_collected",
    "site_specimen_collected",
    "subject_group",
    "subject_group_subcategory",
    "ethnicity",
    "family_history_of_als_ftd",
    "mnd_with_ftd",
    "mnd_with_dementia",
    "site_of_motor_onset",
    "c9orf72_repeat_expansion",
    "atxn2_repeat_expansion",
    "genetic_mutation",
    "reported_genomic_mutations",
    "phenotype_near_time_of_death",
    "revised_el_escorial_criteria",
    "sequencing_type",
    "prep",
    "platform",
    "pct_african",
    "pct_south_asian",
    "pct_east_asian",
    "pct_european",
    "pct_americas",
    "c9_repeat_size",
    "atxn2_repeat_size",
]

MAX_ENCODED_METADATA_FEATURES = 100

# Do not test or residualize broad tissue / motor-region variables here,
# because those were already analyzed separately. Clinical and technical
# covariates from the external metadata file are still tested.
EXCLUDED_COVARIATES = {
    "tissue",
    "motor_region_label",
}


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


ID_LIKE_TERMS = [
    "sample",
    "patient",
    "subject",
    "donor",
    "case",
    "file",
    "data_file",
    "run",
    "barcode",
    "aliquot",
    "specimen",
    "gene",
    "ensembl",
    "count",
]


@dataclass
class MetadataCovariateResult:
    metadata: pd.DataFrame
    covariates_used: pd.DataFrame
    covariate_tests: pd.DataFrame
    prediction_summary: pd.DataFrame
    clustering_stability: pd.DataFrame


def clean_key(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def bh_fdr(pvalues) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    out = np.full(pvalues.shape, np.nan)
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


def safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def load_cluster_labels(labels_path: Path) -> pd.DataFrame:
    df = pd.read_csv(labels_path)

    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        out = pd.DataFrame(
            {
                "sample_id": df.iloc[:, 0].astype(str),
                "cluster": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
            }
        )
    else:
        sample_candidates = [c for c in df.columns if "sample" in str(c).lower()]
        cluster_candidates = [c for c in df.columns if "cluster" in str(c).lower()]

        if not sample_candidates or not cluster_candidates:
            raise ValueError(
                f"Could not parse labels file {labels_path}. "
                f"Columns found: {list(df.columns)}"
            )

        out = pd.DataFrame(
            {
                "sample_id": df[sample_candidates[0]].astype(str),
                "cluster": pd.to_numeric(df[cluster_candidates[0]], errors="coerce"),
            }
        )

    out = out.dropna(subset=["sample_id", "cluster"]).copy()
    out["sample_id"] = out["sample_id"].map(clean_key)
    out["cluster"] = out["cluster"].astype(int)

    return out


def infer_motor_region_label(tissue: object) -> str:
    t = str(tissue).lower()

    if "ba4" in t:
        return "ba4"
    if "lateral" in t:
        return "lateral"
    if "medial" in t:
        return "medial"
    if "primary" in t:
        return "primary"

    return "motor_unspecified"


def make_base_metadata(long_df: pd.DataFrame) -> pd.DataFrame:
    df = long_df.copy()

    if "sample_id" not in df.columns:
        df["sample_id"] = (
            df["patient_id"].astype(str) + "|" + df["data_file_id"].astype(str)
        )

    cols = []

    for col in ["sample_id", "patient_id", "data_file_id", "tissue"]:
        if col in df.columns:
            cols.append(col)

    metadata = df[cols].drop_duplicates().copy()
    metadata["sample_id"] = metadata["sample_id"].map(clean_key)

    if "patient_id" in metadata.columns:
        metadata["patient_id"] = metadata["patient_id"].map(clean_key)

    if "data_file_id" in metadata.columns:
        metadata["data_file_id"] = metadata["data_file_id"].map(clean_key)

    if "tissue" in metadata.columns:
        metadata["motor_region_label"] = metadata["tissue"].map(
            infer_motor_region_label
        )

    metadata = metadata.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)

    return metadata


def read_table_safely(path: Path) -> Optional[pd.DataFrame]:
    try:
        if path.suffix.lower() in {".tsv", ".txt"}:
            try:
                return pd.read_csv(path, sep="\t")
            except Exception:
                return pd.read_csv(path)
        return pd.read_csv(path)
    except Exception:
        return None


def should_skip_metadata_file(path: Path) -> bool:
    lower = str(path).lower()
    blocked_terms = [
        "counts",
        "label",
        "cluster",
        "result",
        "association",
        "prediction",
        "adjusted",
        "consensus",
        "gsva",
        "pathway",
        "signature",
        "overlap",
        "k_metrics",
    ]

    if OUT_DIR in path.parents:
        return True

    return any(term in lower for term in blocked_terms)


def find_possible_metadata_files() -> list[Path]:
    if not AUTO_SEARCH_METADATA_FILES:
        return [Path(p) for p in EXTRA_METADATA_PATHS if Path(p).exists()]

    name_terms = [
        "metadata",
        "meta",
        "clinical",
        "phenotype",
        "pheno",
        "patient",
        "subject",
        "covariate",
        "annotation",
    ]

    files = []

    for root in [DATA_DIR]:
        if not root.exists():
            continue

        for suffix in ["*.csv", "*.tsv", "*.txt"]:
            for path in root.rglob(suffix):
                lower_name = path.name.lower()

                if should_skip_metadata_file(path):
                    continue

                if any(term in lower_name for term in name_terms):
                    if path.stat().st_size < 500_000_000:
                        files.append(path)

    for extra in EXTRA_METADATA_PATHS:
        p = Path(extra)
        if p.exists() and not should_skip_metadata_file(p):
            files.append(p)

    return sorted(set(files))


def possible_key_columns(df: pd.DataFrame, target_values: set[str]) -> list[str]:
    out = []

    if len(target_values) == 0:
        return out

    for col in df.columns:
        vals = df[col].dropna().astype(str).map(clean_key)
        vals = vals[vals != ""]

        if vals.empty:
            continue

        sample_vals = set(vals.head(100000))
        overlap = len(sample_vals.intersection(target_values))

        if overlap > 0:
            out.append(col)

    return out


def normalize_tissue_for_matching(value: object) -> str:
    text = str(value).lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")

    if text in {"", "nan", "none"}:
        return ""

    if "ba4" in text or "motor" in text or "precentral" in text:
        return "motor_cortex"
    if "spinal" in text and "cervical" in text:
        return "cervical_spinal_cord"
    if "spinal" in text and "lumbar" in text:
        return "lumbar_spinal_cord"
    if "spinal" in text:
        return "spinal_cord"
    if "cerebell" in text:
        return "cerebellum"
    if "frontal" in text:
        return "frontal_cortex"
    if "temporal" in text:
        return "temporal_cortex"

    return text


def first_non_missing(series: pd.Series):
    s = series.dropna()
    s = s[s.astype(str).str.strip() != ""]

    if len(s) == 0:
        return np.nan

    return s.iloc[0]


def collapse_metadata_by_key(
    df: pd.DataFrame, key: str, value_cols: list[str]
) -> pd.DataFrame:
    keep = [key] + [c for c in value_cols if c in df.columns]
    temp = df[keep].copy()
    temp[key] = temp[key].map(clean_key)
    temp = temp[temp[key] != ""]

    if temp.empty:
        return pd.DataFrame(columns=keep)

    return temp.groupby(key, as_index=False).agg(first_non_missing)


def read_selected_clinical_metadata() -> pd.DataFrame:
    path = CLINICAL_METADATA_FILE

    if not path.exists():
        raise FileNotFoundError(
            f"Clinical metadata file not found: {path}\n"
            "Update CLINICAL_METADATA_FILE near the top of this script."
        )

    clinical = pd.read_csv(path, low_memory=False)
    clinical.columns = [str(c) for c in clinical.columns]
    clinical = clinical.replace(
        {"": np.nan, "NA": np.nan, "N/A": np.nan, "Unknown": np.nan, "unknown": np.nan}
    )

    available_covariates = [
        c for c in SELECTED_CLINICAL_COVARIATES if c in clinical.columns
    ]
    missing_covariates = [
        c for c in SELECTED_CLINICAL_COVARIATES if c not in clinical.columns
    ]

    pd.DataFrame({"available_clinical_covariate": available_covariates}).to_csv(
        OUT_DIR / "clinical_metadata_selected_covariates_available.csv",
        index=False,
    )
    pd.DataFrame({"missing_clinical_covariate": missing_covariates}).to_csv(
        OUT_DIR / "clinical_metadata_selected_covariates_missing.csv",
        index=False,
    )

    key_cols = [
        "data_file_id",
        "externalsampleid",
        "externalsubjectid",
        "local_id",
        "tissue",
    ]

    keep_cols = [c for c in key_cols + available_covariates if c in clinical.columns]
    clinical = clinical[keep_cols].copy()

    for col in clinical.columns:
        if clinical[col].dtype == object:
            clinical[col] = clinical[col].astype(str).str.strip()
            clinical[col] = clinical[col].replace(
                {"": np.nan, "nan": np.nan, "None": np.nan}
            )

    if "tissue" in clinical.columns:
        clinical["clinical_tissue_norm"] = clinical["tissue"].map(
            normalize_tissue_for_matching
        )

    return clinical


def merge_clinical_metadata(base_metadata: pd.DataFrame) -> pd.DataFrame:
    metadata = base_metadata.copy()
    clinical = read_selected_clinical_metadata()

    metadata["base_tissue_norm"] = metadata["tissue"].map(normalize_tissue_for_matching)

    selected_cols = [c for c in SELECTED_CLINICAL_COVARIATES if c in clinical.columns]
    renamed_cols = {c: f"clinical__{c}" for c in selected_cols}

    merge_log_rows = []

    if "data_file_id" in clinical.columns and "data_file_id" in metadata.columns:
        by_file = collapse_metadata_by_key(clinical, "data_file_id", selected_cols)
        by_file = by_file.rename(columns=renamed_cols)
        before = set(metadata.columns)
        metadata = metadata.merge(by_file, on="data_file_id", how="left")
        added = sorted(set(metadata.columns) - before)
        merge_log_rows.append(
            {
                "merge_strategy": "data_file_id_exact",
                "n_added_columns": len(added),
                "added_columns": ";".join(added),
                "n_rows_in_lookup": by_file.shape[0],
            }
        )

    if {"externalsubjectid", "clinical_tissue_norm"}.issubset(
        clinical.columns
    ) and "patient_id" in metadata.columns:
        by_subject_tissue = clinical[
            ["externalsubjectid", "clinical_tissue_norm"] + selected_cols
        ].copy()
        by_subject_tissue["externalsubjectid"] = by_subject_tissue[
            "externalsubjectid"
        ].map(clean_key)
        by_subject_tissue = by_subject_tissue[
            by_subject_tissue["externalsubjectid"] != ""
        ]
        by_subject_tissue = by_subject_tissue.groupby(
            ["externalsubjectid", "clinical_tissue_norm"], as_index=False
        ).agg(first_non_missing)
        by_subject_tissue = by_subject_tissue.rename(columns=renamed_cols)

        metadata = metadata.merge(
            by_subject_tissue,
            left_on=["patient_id", "base_tissue_norm"],
            right_on=["externalsubjectid", "clinical_tissue_norm"],
            how="left",
            suffixes=("", "__subject_tissue"),
        )

        for col in selected_cols:
            main = f"clinical__{col}"
            alt = f"clinical__{col}__subject_tissue"
            if main in metadata.columns and alt in metadata.columns:
                metadata[main] = metadata[main].combine_first(metadata[alt])
            elif alt in metadata.columns:
                metadata[main] = metadata[alt]

        drop_cols = [c for c in metadata.columns if c.endswith("__subject_tissue")]
        drop_cols += [
            c
            for c in ["externalsubjectid", "clinical_tissue_norm"]
            if c in metadata.columns
        ]
        metadata = metadata.drop(columns=drop_cols, errors="ignore")

        merge_log_rows.append(
            {
                "merge_strategy": "patient_id_to_externalsubjectid_plus_tissue",
                "n_added_columns": len(selected_cols),
                "added_columns": ";".join([f"clinical__{c}" for c in selected_cols]),
                "n_rows_in_lookup": by_subject_tissue.shape[0],
            }
        )

    if "externalsubjectid" in clinical.columns and "patient_id" in metadata.columns:
        by_subject = collapse_metadata_by_key(
            clinical, "externalsubjectid", selected_cols
        )
        by_subject = by_subject.rename(
            columns={"externalsubjectid": "patient_id", **renamed_cols}
        )

        metadata = metadata.merge(
            by_subject, on="patient_id", how="left", suffixes=("", "__subject")
        )

        for col in selected_cols:
            main = f"clinical__{col}"
            alt = f"clinical__{col}__subject"
            if main in metadata.columns and alt in metadata.columns:
                metadata[main] = metadata[main].combine_first(metadata[alt])
            elif alt in metadata.columns:
                metadata[main] = metadata[alt]

        metadata = metadata.drop(
            columns=[c for c in metadata.columns if c.endswith("__subject")],
            errors="ignore",
        )

        merge_log_rows.append(
            {
                "merge_strategy": "patient_id_to_externalsubjectid_subject_fallback",
                "n_added_columns": len(selected_cols),
                "added_columns": ";".join([f"clinical__{c}" for c in selected_cols]),
                "n_rows_in_lookup": by_subject.shape[0],
            }
        )

    if "local_id" in clinical.columns and "patient_id" in metadata.columns:
        by_local = collapse_metadata_by_key(clinical, "local_id", selected_cols)
        by_local = by_local.rename(columns={"local_id": "patient_id", **renamed_cols})

        metadata = metadata.merge(
            by_local, on="patient_id", how="left", suffixes=("", "__local")
        )

        for col in selected_cols:
            main = f"clinical__{col}"
            alt = f"clinical__{col}__local"
            if main in metadata.columns and alt in metadata.columns:
                metadata[main] = metadata[main].combine_first(metadata[alt])
            elif alt in metadata.columns:
                metadata[main] = metadata[alt]

        metadata = metadata.drop(
            columns=[c for c in metadata.columns if c.endswith("__local")],
            errors="ignore",
        )

        merge_log_rows.append(
            {
                "merge_strategy": "patient_id_to_local_id_subject_fallback",
                "n_added_columns": len(selected_cols),
                "added_columns": ";".join([f"clinical__{c}" for c in selected_cols]),
                "n_rows_in_lookup": by_local.shape[0],
            }
        )

    metadata = metadata.drop(columns=["base_tissue_norm"], errors="ignore")

    coverage_rows = []
    for col in [f"clinical__{c}" for c in selected_cols]:
        if col in metadata.columns:
            coverage_rows.append(
                {
                    "covariate": col,
                    "n_non_missing": int(metadata[col].notna().sum()),
                    "fraction_non_missing": float(metadata[col].notna().mean()),
                    "n_unique": int(metadata[col].dropna().astype(str).nunique()),
                }
            )

    pd.DataFrame(coverage_rows).to_csv(
        OUT_DIR / "clinical_metadata_coverage_after_merge.csv",
        index=False,
    )

    pd.DataFrame(merge_log_rows).to_csv(
        OUT_DIR / "metadata_file_merge_log.csv",
        index=False,
    )

    pd.DataFrame({"metadata_file": [str(CLINICAL_METADATA_FILE)]}).to_csv(
        OUT_DIR / "candidate_metadata_files_searched.csv",
        index=False,
    )

    return metadata


def merge_external_metadata(base_metadata: pd.DataFrame) -> pd.DataFrame:
    return merge_clinical_metadata(base_metadata)


def is_id_like_column(col: str) -> bool:
    lower = col.lower()

    if lower in {"sample_id", "patient_id", "cluster"}:
        return True

    if lower.endswith("_id") or lower.endswith("id"):
        return True

    if any(term in lower for term in ID_LIKE_TERMS):
        return True

    return False


def infer_covariate_types(metadata: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for col in metadata.columns:
        if col in {"sample_id", "patient_id", "cluster"}:
            continue

        if col in EXCLUDED_COVARIATES:
            continue

        if is_id_like_column(col):
            continue

        series = metadata[col]
        non_missing = series.dropna()

        if len(non_missing) < MIN_SAMPLES_PER_COVARIATE:
            continue

        n_unique = non_missing.astype(str).nunique()

        if n_unique < 2:
            continue

        unique_ratio = n_unique / max(len(non_missing), 1)

        if unique_ratio > 0.8:
            continue

        numeric = pd.to_numeric(series, errors="coerce")
        numeric_non_missing = numeric.dropna()

        if (
            len(numeric_non_missing) >= MIN_SAMPLES_PER_COVARIATE
            and numeric_non_missing.nunique() >= 5
        ):
            cov_type = "continuous"
        elif n_unique <= MAX_CATEGORICAL_LEVELS:
            cov_type = "categorical"
        else:
            continue

        rows.append(
            {
                "covariate": col,
                "covariate_type": cov_type,
                "n_non_missing": int(len(non_missing)),
                "n_unique": int(n_unique),
                "unique_ratio": float(unique_ratio),
            }
        )

    return pd.DataFrame(rows)


def collapse_rare_categories(series: pd.Series) -> pd.Series:
    s = series.copy().astype("object")
    s = s.where(~s.isna(), "Missing")
    s = s.astype(str)

    counts = s.value_counts(dropna=False)
    rare = set(counts[counts < MIN_RARE_CATEGORY_COUNT].index)

    out = s.copy()
    out[out.isin(rare)] = "Other"

    return out


def cramers_v(table: pd.DataFrame, chi2: float) -> float:
    n = table.values.sum()

    if n == 0:
        return np.nan

    r, k = table.shape
    denom = n * min(r - 1, k - 1)

    if denom <= 0:
        return np.nan

    return float(np.sqrt(chi2 / denom))


def test_categorical_covariate(metadata: pd.DataFrame, covariate: str) -> dict:
    """
    Main categorical test is non-missing-only.

    This avoids treating missing clinical metadata as a biological category.
    Missingness itself is tested separately by run_missingness_tests().
    """
    temp = metadata[["cluster", covariate]].copy()
    temp[covariate] = temp[covariate].replace(
        {"": np.nan, "nan": np.nan, "None": np.nan}
    )
    temp = temp.dropna(subset=["cluster", covariate])

    if len(temp) < MIN_SAMPLES_PER_COVARIATE:
        return {
            "covariate": covariate,
            "covariate_type": "categorical",
            "test": "chi_square_nonmissing_only",
            "statistic": np.nan,
            "p_value": np.nan,
            "effect_size": np.nan,
            "effect_size_name": "cramers_v",
            "n_used": len(temp),
            "details": "too_few_nonmissing_samples",
        }

    temp[covariate] = collapse_rare_categories(temp[covariate])
    table = pd.crosstab(temp["cluster"], temp[covariate])
    table.to_csv(
        OUT_DIR / f"crosstab_cluster_by_{safe_filename(covariate)}_nonmissing_only.csv"
    )

    if table.shape[0] < 2 or table.shape[1] < 2:
        return {
            "covariate": covariate,
            "covariate_type": "categorical",
            "test": "chi_square_nonmissing_only",
            "statistic": np.nan,
            "p_value": np.nan,
            "effect_size": np.nan,
            "effect_size_name": "cramers_v",
            "n_used": len(temp),
            "details": "not_enough_levels_after_dropping_missing",
        }

    try:
        chi2, p_value, dof, expected = chi2_contingency(table)
        effect = cramers_v(table, chi2)
    except Exception:
        chi2 = np.nan
        p_value = np.nan
        dof = np.nan
        effect = np.nan

    return {
        "covariate": covariate,
        "covariate_type": "categorical",
        "test": "chi_square_nonmissing_only",
        "statistic": chi2,
        "p_value": p_value,
        "effect_size": effect,
        "effect_size_name": "cramers_v",
        "n_used": len(temp),
        "details": f"dof={dof};levels={table.shape[1]};missing_not_counted_as_category",
    }


def test_continuous_covariate(metadata: pd.DataFrame, covariate: str) -> dict:
    temp = metadata[["cluster", covariate]].copy()
    temp[covariate] = pd.to_numeric(temp[covariate], errors="coerce")
    temp = temp.dropna(subset=["cluster", covariate])

    groups = []

    for cluster_id in sorted(temp["cluster"].unique()):
        values = temp.loc[temp["cluster"] == cluster_id, covariate].dropna()

        if len(values) > 0:
            groups.append(values)

    if len(groups) < 2:
        return {
            "covariate": covariate,
            "covariate_type": "continuous",
            "test": "kruskal_wallis",
            "statistic": np.nan,
            "p_value": np.nan,
            "effect_size": np.nan,
            "effect_size_name": "epsilon_squared",
            "n_used": len(temp),
            "details": "not_enough_groups",
        }

    h_stat, p_value = kruskal(*groups)
    n = len(temp)
    k = len(groups)
    epsilon_squared = (h_stat - k + 1) / max(n - k, 1)
    epsilon_squared = max(float(epsilon_squared), 0.0)

    return {
        "covariate": covariate,
        "covariate_type": "continuous",
        "test": "kruskal_wallis",
        "statistic": h_stat,
        "p_value": p_value,
        "effect_size": epsilon_squared,
        "effect_size_name": "epsilon_squared",
        "n_used": len(temp),
        "details": f"groups={k}",
    }


def run_missingness_tests(
    metadata: pd.DataFrame, covariate_info: pd.DataFrame
) -> pd.DataFrame:
    """
    Separately test whether metadata availability differs by cluster.
    These tests are not interpreted as biological covariate associations.
    """
    rows = []

    for covariate in covariate_info["covariate"].tolist():
        temp = metadata[["cluster", covariate]].copy()
        temp["is_missing"] = (
            temp[covariate].isna().map({True: "missing", False: "observed"})
        )
        table = pd.crosstab(temp["cluster"], temp["is_missing"])
        table.to_csv(
            OUT_DIR / f"crosstab_cluster_by_missingness_{safe_filename(covariate)}.csv"
        )

        if table.shape[0] < 2 or table.shape[1] < 2:
            rows.append(
                {
                    "covariate": covariate,
                    "test": "chi_square_missingness",
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "effect_size": np.nan,
                    "effect_size_name": "cramers_v",
                    "n_missing": int(temp[covariate].isna().sum()),
                    "n_observed": int(temp[covariate].notna().sum()),
                    "details": "not_enough_missingness_variation",
                }
            )
            continue

        try:
            chi2, p_value, dof, expected = chi2_contingency(table)
            effect = cramers_v(table, chi2)
        except Exception:
            chi2 = np.nan
            p_value = np.nan
            dof = np.nan
            effect = np.nan

        rows.append(
            {
                "covariate": covariate,
                "test": "chi_square_missingness",
                "statistic": chi2,
                "p_value": p_value,
                "effect_size": effect,
                "effect_size_name": "cramers_v",
                "n_missing": int(temp[covariate].isna().sum()),
                "n_observed": int(temp[covariate].notna().sum()),
                "details": f"dof={dof}",
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr"] = bh_fdr(out["p_value"].values)
        out = out.sort_values(["fdr", "p_value", "covariate"]).reset_index(drop=True)

    return out


def run_covariate_association_tests(
    metadata: pd.DataFrame, covariate_info: pd.DataFrame
) -> pd.DataFrame:
    rows = []

    for _, row in covariate_info.iterrows():
        covariate = row["covariate"]
        cov_type = row["covariate_type"]

        if cov_type == "categorical":
            rows.append(test_categorical_covariate(metadata, covariate))
        elif cov_type == "continuous":
            rows.append(test_continuous_covariate(metadata, covariate))

    tests = pd.DataFrame(rows)

    if not tests.empty:
        tests["fdr"] = bh_fdr(tests["p_value"].values)
        tests = tests.sort_values(["fdr", "p_value", "covariate"]).reset_index(
            drop=True
        )

    return tests


def build_metadata_design_matrix(
    metadata: pd.DataFrame, covariate_info: pd.DataFrame
) -> pd.DataFrame:
    parts = []

    for _, row in covariate_info.iterrows():
        col = row["covariate"]
        cov_type = row["covariate_type"]

        if cov_type == "continuous":
            values = pd.to_numeric(metadata[col], errors="coerce")
            values = values.fillna(values.median())

            if values.std(ddof=0) == 0:
                continue

            parts.append(pd.DataFrame({col: values}, index=metadata.index))

        elif cov_type == "categorical":
            values = collapse_rare_categories(metadata[col])
            dummies = pd.get_dummies(values, prefix=safe_filename(col), drop_first=True)

            if dummies.shape[1] > 0:
                dummies.index = metadata.index
                parts.append(dummies)

    if not parts:
        raise ValueError("No usable metadata covariates could be encoded.")

    X = pd.concat(parts, axis=1)

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.fillna(X.median(axis=0))
    X = X.loc[:, X.std(axis=0, ddof=0) > 0].copy()

    if X.shape[1] == 0:
        raise ValueError("No non-constant metadata design columns were available.")

    if X.shape[1] > MAX_ENCODED_METADATA_FEATURES:
        variances = X.var(axis=0, ddof=0).sort_values(ascending=False)
        keep_cols = variances.head(MAX_ENCODED_METADATA_FEATURES).index.tolist()
        dropped_cols = [c for c in X.columns if c not in keep_cols]
        pd.DataFrame({"dropped_encoded_metadata_feature": dropped_cols}).to_csv(
            OUT_DIR / "metadata_design_matrix_dropped_encoded_features.csv",
            index=False,
        )
        X = X[keep_cols].copy()

    return X


def metadata_only_prediction(
    metadata: pd.DataFrame, covariate_info: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_meta = build_metadata_design_matrix(metadata, covariate_info)
    y = metadata["cluster"].astype(int).values

    min_cluster_size = pd.Series(y).value_counts().min()

    if min_cluster_size < 2:
        raise ValueError("At least one cluster has fewer than two samples.")

    n_splits = int(min(5, min_cluster_size))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=BASE_SEED)
    observed_rows = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_meta, y), start=1):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_meta.iloc[train_idx])
        X_test = scaler.transform(X_meta.iloc[test_idx])

        model = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="auto",
        )

        model.fit(X_train, y[train_idx])
        pred = model.predict(X_test)

        observed_rows.append(
            {
                "fold": fold,
                "balanced_accuracy": balanced_accuracy_score(y[test_idx], pred),
            }
        )

    observed_df = pd.DataFrame(observed_rows)
    observed_df.to_csv(
        OUT_DIR / "metadata_only_cluster_prediction_cv_folds.csv", index=False
    )
    observed_mean = observed_df["balanced_accuracy"].mean()

    rng = np.random.default_rng(BASE_SEED)
    null_rows = []

    for perm in range(N_PERMUTATIONS):
        print(f"  metadata-only permutation {perm + 1}/{N_PERMUTATIONS}", flush=True)
        y_perm = rng.permutation(y)
        fold_scores = []

        for train_idx, test_idx in skf.split(X_meta, y_perm):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_meta.iloc[train_idx])
            X_test = scaler.transform(X_meta.iloc[test_idx])

            model = LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                solver="lbfgs",
                multi_class="auto",
            )

            model.fit(X_train, y_perm[train_idx])
            pred = model.predict(X_test)
            fold_scores.append(balanced_accuracy_score(y_perm[test_idx], pred))

        null_rows.append(
            {
                "permutation": perm + 1,
                "balanced_accuracy": float(np.mean(fold_scores)),
            }
        )

    null_df = pd.DataFrame(null_rows)
    empirical_p = (1 + (null_df["balanced_accuracy"] >= observed_mean).sum()) / (
        N_PERMUTATIONS + 1
    )

    summary = pd.DataFrame(
        [
            {
                "model": "metadata_only_multinomial_logistic_regression",
                "n_samples": metadata.shape[0],
                "n_clusters": len(np.unique(y)),
                "n_covariates": covariate_info.shape[0],
                "n_encoded_metadata_features": X_meta.shape[1],
                "n_cv_folds": n_splits,
                "observed_balanced_accuracy_mean": observed_mean,
                "observed_balanced_accuracy_sd": observed_df["balanced_accuracy"].std(
                    ddof=1
                ),
                "null_balanced_accuracy_mean": null_df["balanced_accuracy"].mean(),
                "null_balanced_accuracy_sd": null_df["balanced_accuracy"].std(ddof=1),
                "empirical_p_value_vs_permuted_labels": empirical_p,
            }
        ]
    )

    return summary, null_df


def standardize_pathways(X_path: pd.DataFrame) -> pd.DataFrame:
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X_path.values)

    return pd.DataFrame(X_scaled, index=X_path.index, columns=X_path.columns)


def pca_transform(
    X_scaled: pd.DataFrame, out_prefix: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_samples, n_features = X_scaled.shape
    n_components = min(PCA_MAX_COMPONENTS, n_samples - 1, n_features)

    if n_components < 2:
        pc_values = X_scaled.values
        explained = np.full(pc_values.shape[1], np.nan)
    else:
        pca = PCA(n_components=n_components, random_state=BASE_SEED)
        pc_values = pca.fit_transform(X_scaled.values)
        explained = pca.explained_variance_ratio_

    pc_cols = [f"PC{i + 1}" for i in range(pc_values.shape[1])]
    pc_df = pd.DataFrame(pc_values, index=X_scaled.index, columns=pc_cols)

    pca_summary = pd.DataFrame(
        {
            "PC": pc_cols,
            "explained_variance_ratio": explained[: len(pc_cols)],
        }
    )

    pca_summary.to_csv(
        OUT_DIR / f"{out_prefix}_pca_explained_variance.csv", index=False
    )

    return pc_df, pca_summary


def upper_triangle_values(C: np.ndarray, M: np.ndarray) -> np.ndarray:
    n = C.shape[0]
    iu = np.triu_indices(n, k=1)
    mask = M[iu] > 0

    return C[iu][mask]


def pac_score(cons_vals: np.ndarray, lower: float = 0.1, upper: float = 0.9) -> float:
    if cons_vals.size == 0:
        return float("nan")

    return float(np.mean((cons_vals > lower) & (cons_vals < upper)))


def cdf_auc(cons_vals: np.ndarray) -> float:
    if cons_vals.size == 0:
        return float("nan")

    x = np.sort(cons_vals)
    y = np.arange(1, x.size + 1) / x.size

    return float(np.trapz(y, x))


def consensus_kmeans(
    X: np.ndarray,
    sample_ids: list[str],
    k: int,
    reps: int,
    p_item: float,
    base_seed: int,
    n_init: int,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    rng = np.random.default_rng(base_seed)
    n = X.shape[0]

    if n < k:
        raise ValueError(f"n_samples={n} < k={k}")

    A = np.zeros((n, n), dtype=np.uint16)
    M = np.zeros((n, n), dtype=np.uint16)
    subsample_size = int(np.ceil(p_item * n))
    subsample_size = min(n, max(subsample_size, k + 1))

    for b in range(reps):
        S = rng.choice(n, size=subsample_size, replace=False)
        Xb = X[S]

        km = KMeans(
            n_clusters=k,
            n_init=n_init,
            max_iter=max_iter,
            random_state=base_seed + b,
        )

        lb = km.fit_predict(Xb)
        M[np.ix_(S, S)] += 1

        for c in range(k):
            idx_local = np.where(lb == c)[0]

            if idx_local.size <= 1:
                continue

            idx_global = S[idx_local]
            A[np.ix_(idx_global, idx_global)] += 1

    C = np.zeros_like(A, dtype=np.float32)
    mask = M > 0
    C[mask] = A[mask] / M[mask]
    np.fill_diagonal(C, 1.0)

    D = 1.0 - C
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)

    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method="average")
    final_labels = fcluster(Z, t=k, criterion="maxclust")
    labels = pd.Series(final_labels, index=sample_ids, name="cluster")

    return C, M, labels


def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    try:
        return float(silhouette_score(X, labels))
    except Exception:
        return np.nan


def cluster_from_pathway_matrix(
    X_path: pd.DataFrame,
    out_prefix: str,
) -> tuple[pd.Series, None, None, pd.DataFrame, pd.DataFrame]:
    """
    Fast k-means clustering used only for metadata sensitivity analysis.

    The original labels_k7.csv remains the reference consensus clustering.
    This fast step avoids rebuilding full consensus matrices and prevents the
    script from being killed on memory/time-limited nodes.
    """
    sample_ids = X_path.index.astype(str).tolist()

    X_scaled = standardize_pathways(X_path)
    X_scaled.to_csv(OUT_DIR / f"{out_prefix}_standardized_pathway_matrix.csv")

    pc_df, pca_summary = pca_transform(X_scaled, out_prefix=out_prefix)
    pc_df.to_csv(OUT_DIR / f"{out_prefix}_pca_coordinates.csv")

    print(f"  running fast k-means for {out_prefix}...", flush=True)
    km = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=FAST_KMEANS_N_INIT,
        max_iter=MAX_ITER,
        random_state=BASE_SEED,
    )
    labels_array = km.fit_predict(pc_df.values) + 1
    labels = pd.Series(labels_array, index=sample_ids, name="cluster")

    labels.rename("cluster").to_csv(
        OUT_DIR / f"{out_prefix}_labels_k7.csv", header=True
    )

    metrics = pd.DataFrame(
        [
            {
                "run": out_prefix,
                "method": "fast_kmeans_on_pca_gsva",
                "silhouette": safe_silhouette(pc_df.values, labels.values),
                "min_cluster_size": int(labels.value_counts().min()),
                "max_cluster_size": int(labels.value_counts().max()),
            }
        ]
    )

    return labels, None, None, pc_df, metrics


def residualize_pathway_matrix(
    X_path: pd.DataFrame,
    metadata: pd.DataFrame,
    covariate_info: pd.DataFrame,
) -> pd.DataFrame:
    sample_ids = X_path.index.astype(str).tolist()
    metadata_indexed = metadata.set_index("sample_id")
    aligned_metadata = metadata_indexed.loc[sample_ids].reset_index()

    X_meta = build_metadata_design_matrix(aligned_metadata, covariate_info)
    X_meta.to_csv(
        OUT_DIR / "metadata_design_matrix_used_for_nonregion_residualization.csv",
        index=False,
    )

    X_cov = X_meta.values.astype(float)
    X_cov = StandardScaler().fit_transform(X_cov)

    intercept = np.ones((X_cov.shape[0], 1), dtype=float)
    design = np.column_stack([intercept, X_cov])
    design_cols = ["intercept"] + X_meta.columns.astype(str).tolist()

    pd.DataFrame({"design_column": design_cols}).to_csv(
        OUT_DIR / "metadata_nonregion_residualization_design_columns.csv",
        index=False,
    )

    X_scaled = standardize_pathways(X_path)
    Y = X_scaled.values.astype(float)

    beta = np.linalg.lstsq(design, Y, rcond=None)[0]
    fitted = design @ beta
    residual = Y - fitted

    residual_df = pd.DataFrame(residual, index=X_path.index, columns=X_path.columns)
    residual_df = standardize_pathways(residual_df)
    residual_df.to_csv(
        OUT_DIR / "reactome_gsva_pathway_matrix_nonregion_metadata_residualized.csv"
    )

    return residual_df


def compare_clusterings(
    original: pd.Series,
    recomputed: pd.Series,
    adjusted: pd.Series,
) -> pd.DataFrame:
    common = set(original.index.astype(str))
    common = common.intersection(set(recomputed.index.astype(str)))
    common = common.intersection(set(adjusted.index.astype(str)))
    common = sorted(common)

    original_common = original.loc[common].astype(int)
    recomputed_common = recomputed.loc[common].astype(int)
    adjusted_common = adjusted.loc[common].astype(int)

    pd.crosstab(
        original_common.rename("original_labels_k7"),
        recomputed_common.rename("recomputed_unadjusted_labels_k7"),
    ).to_csv(OUT_DIR / "crosstab_original_vs_recomputed_unadjusted_k7.csv")

    pd.crosstab(
        original_common.rename("original_labels_k7"),
        adjusted_common.rename("nonregion_metadata_adjusted_labels_k7"),
    ).to_csv(OUT_DIR / "crosstab_original_vs_nonregion_metadata_adjusted_k7.csv")

    pd.crosstab(
        recomputed_common.rename("recomputed_unadjusted_labels_k7"),
        adjusted_common.rename("nonregion_metadata_adjusted_labels_k7"),
    ).to_csv(
        OUT_DIR / "crosstab_recomputed_unadjusted_vs_nonregion_metadata_adjusted_k7.csv"
    )

    summary = pd.DataFrame(
        [
            {
                "n_common_samples": len(common),
                "ari_original_vs_recomputed_unadjusted": adjusted_rand_score(
                    original_common, recomputed_common
                ),
                "nmi_original_vs_recomputed_unadjusted": normalized_mutual_info_score(
                    original_common, recomputed_common
                ),
                "ari_original_vs_metadata_adjusted": adjusted_rand_score(
                    original_common, adjusted_common
                ),
                "nmi_original_vs_metadata_adjusted": normalized_mutual_info_score(
                    original_common, adjusted_common
                ),
                "ari_recomputed_unadjusted_vs_metadata_adjusted": adjusted_rand_score(
                    recomputed_common, adjusted_common
                ),
                "nmi_recomputed_unadjusted_vs_metadata_adjusted": normalized_mutual_info_score(
                    recomputed_common, adjusted_common
                ),
            }
        ]
    )

    assignments = pd.DataFrame(
        {
            "sample_id": common,
            "original_k7_cluster": original_common.values,
            "recomputed_unadjusted_k7_cluster": recomputed_common.values,
            "metadata_adjusted_k7_cluster": adjusted_common.values,
        }
    )

    assignments.to_csv(
        OUT_DIR / "metadata_adjusted_nonregion_clustering_assignments.csv", index=False
    )

    return summary


def plot_covariate_fdr_barplot(tests: pd.DataFrame) -> None:
    if tests.empty or "fdr" not in tests.columns:
        return

    plot_df = tests.copy()
    plot_df = plot_df[np.isfinite(plot_df["fdr"])].copy()

    if plot_df.empty:
        return

    plot_df = plot_df.sort_values("fdr").head(25).copy()
    safe_fdr = plot_df["fdr"].replace(0, np.nextafter(0, 1))
    plot_df["minus_log10_fdr"] = -np.log10(safe_fdr)

    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(plot_df))))
    y = np.arange(len(plot_df))

    ax.barh(y, plot_df["minus_log10_fdr"])
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["covariate"])
    ax.invert_yaxis()
    ax.axvline(-np.log10(0.05), linestyle="--", linewidth=1)
    ax.set_xlabel(r"$-\log_{10}(\mathrm{FDR})$")
    ax.set_ylabel("Metadata covariate")
    ax.set_title("Association between metadata covariates and k=7 clusters")

    fig.tight_layout()
    fig.savefig(
        OUT_DIR
        / "figure_nonregion_metadata_covariate_cluster_association_fdr_barplot.png",
        dpi=300,
    )
    plt.close(fig)


def plot_prediction_null(summary: pd.DataFrame, null_df: pd.DataFrame) -> None:
    if summary.empty or null_df.empty:
        return

    observed = summary.loc[0, "observed_balanced_accuracy_mean"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(null_df["balanced_accuracy"], bins=30, alpha=0.8)
    ax.axvline(observed, linestyle="--", linewidth=2)
    ax.set_xlabel("Cross-validated balanced accuracy")
    ax.set_ylabel("Permutation count")
    ax.set_title("Metadata-only prediction of k=7 cluster labels")

    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "figure_metadata_only_prediction_nonregion_permutation_null.png",
        dpi=300,
    )
    plt.close(fig)


def plot_crosstab_heatmap(crosstab_path: Path, out_path: Path, title: str) -> None:
    if not crosstab_path.exists():
        return

    tab = pd.read_csv(crosstab_path, index_col=0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(tab.values, aspect="auto", interpolation="nearest")

    ax.set_xticks(np.arange(tab.shape[1]))
    ax.set_xticklabels(tab.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(tab.shape[0]))
    ax.set_yticklabels(tab.index)
    ax.set_xlabel("Metadata-adjusted cluster")
    ax.set_ylabel("Original cluster")
    ax.set_title(title)

    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            ax.text(j, i, str(tab.iloc[i, j]), ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, label="Number of samples")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pca_clusters(
    pc_df: pd.DataFrame,
    labels: pd.Series,
    out_path: Path,
    title: str,
) -> None:
    if pc_df.shape[1] < 2:
        return

    common = [s for s in pc_df.index.astype(str) if s in set(labels.index.astype(str))]
    pc_use = pc_df.loc[common]
    labels_use = labels.loc[common].astype(int)

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        pc_use["PC1"], pc_use["PC2"], c=labels_use.values, s=22, alpha=0.85
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)

    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Cluster")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_metadata_covariate_analysis() -> MetadataCovariateResult:
    warnings.filterwarnings("ignore")

    print("Loading original k=7 labels...")
    original_labels_df = load_cluster_labels(LABELS_PATH)
    original_labels = original_labels_df.set_index("sample_id")["cluster"]

    print("Loading motor cortex count data...")
    long_df, counts_matrix, _ = build_data_multiindex_matrix(DATA_DIR, TISSUE_FILES)

    print(
        "Preparing Reactome GSVA pathway matrix using the same clustering pipeline..."
    )
    prepared = prepare_data_for_clustering(counts_matrix)

    X_path = prepared.pathway_activity.T.copy()
    X_path.index = X_path.index.astype(str)
    X_path.columns = X_path.columns.astype(str)
    X_path.to_csv(OUT_DIR / "reactome_gsva_pathway_matrix_samples_x_pathways.csv")

    print(
        f"Pathway matrix shape: {X_path.shape[0]} samples x {X_path.shape[1]} pathways"
    )

    print("Building sample metadata...")
    base_metadata = make_base_metadata(long_df)

    print("Merging external metadata files if available...")
    metadata = merge_external_metadata(base_metadata)
    metadata = original_labels_df.merge(metadata, on="sample_id", how="left")
    metadata["sample_id"] = metadata["sample_id"].astype(str)

    common_samples = [
        s
        for s in X_path.index.astype(str).tolist()
        if s in set(metadata["sample_id"].astype(str))
        and s in set(original_labels.index.astype(str))
    ]

    if len(common_samples) < 20:
        raise ValueError(
            "Too few overlapping samples across labels, metadata, and GSVA matrix."
        )

    X_path = X_path.loc[common_samples].copy()
    metadata = metadata.set_index("sample_id").loc[common_samples].reset_index()
    original_labels = original_labels.loc[common_samples]
    metadata.to_csv(OUT_DIR / "metadata_joined_to_k7_clusters.csv", index=False)

    print("Inferring usable non-region metadata covariates...")
    covariate_info = infer_covariate_types(metadata)
    covariate_info.to_csv(
        OUT_DIR / "metadata_covariates_used_nonregion.csv", index=False
    )
    pd.DataFrame({"excluded_covariate": sorted(EXCLUDED_COVARIATES)}).to_csv(
        OUT_DIR / "metadata_covariates_excluded_from_this_run.csv", index=False
    )

    if covariate_info.empty:
        raise ValueError(
            "No usable metadata covariates were found. "
            "Inspect metadata_joined_to_k7_clusters.csv and add clinical metadata paths "
            "to EXTRA_METADATA_PATHS near the top of this script."
        )

    print(f"Using {covariate_info.shape[0]} non-region metadata covariates.")

    print(
        "Testing individual non-region metadata covariate associations with k=7 labels..."
    )
    covariate_tests = run_covariate_association_tests(metadata, covariate_info)
    covariate_tests.to_csv(
        OUT_DIR / "metadata_covariate_cluster_association_tests_nonmissing_only.csv",
        index=False,
    )

    print("Testing metadata missingness patterns by cluster...")
    missingness_tests = run_missingness_tests(metadata, covariate_info)
    missingness_tests.to_csv(
        OUT_DIR / "metadata_missingness_cluster_association_tests.csv", index=False
    )

    print("Testing whether metadata alone can predict cluster labels...")
    prediction_summary, prediction_null = metadata_only_prediction(
        metadata, covariate_info
    )
    prediction_summary.to_csv(
        OUT_DIR / "metadata_only_cluster_prediction_nonregion_summary.csv", index=False
    )
    prediction_null.to_csv(
        OUT_DIR / "metadata_only_cluster_prediction_nonregion_permutation_null.csv",
        index=False,
    )

    print(
        "Recomputing unadjusted fast k-means clustering from the GSVA pathway matrix..."
    )
    (
        recomputed_labels,
        _,
        _,
        pc_unadjusted,
        unadjusted_metrics,
    ) = cluster_from_pathway_matrix(
        X_path,
        out_prefix="recomputed_unadjusted_gsva",
    )

    print("Residualizing GSVA pathway matrix against metadata covariates...")
    X_path_residualized = residualize_pathway_matrix(X_path, metadata, covariate_info)

    print("Running metadata-adjusted fast k-means clustering...")
    adjusted_labels, _, _, pc_adjusted, adjusted_metrics = cluster_from_pathway_matrix(
        X_path_residualized,
        out_prefix="nonregion_metadata_adjusted_gsva",
    )

    print(
        "Comparing original, recomputed unadjusted, and metadata-adjusted clusters..."
    )
    clustering_stability = compare_clusterings(
        original=original_labels,
        recomputed=recomputed_labels,
        adjusted=adjusted_labels,
    )

    clustering_metrics = pd.concat(
        [unadjusted_metrics, adjusted_metrics], ignore_index=True
    )
    clustering_metrics.to_csv(
        OUT_DIR / "metadata_adjusted_nonregion_clustering_internal_metrics.csv",
        index=False,
    )
    clustering_stability.to_csv(
        OUT_DIR / "metadata_adjusted_nonregion_clustering_stability_summary.csv",
        index=False,
    )

    print("Creating figures...")
    plot_covariate_fdr_barplot(covariate_tests)
    plot_prediction_null(prediction_summary, prediction_null)

    plot_crosstab_heatmap(
        OUT_DIR / "crosstab_original_vs_nonregion_metadata_adjusted_k7.csv",
        OUT_DIR / "figure_original_vs_nonregion_metadata_adjusted_cluster_crosstab.png",
        "Original k=7 clusters vs non-region metadata-adjusted clusters",
    )

    plot_pca_clusters(
        pc_unadjusted,
        original_labels,
        OUT_DIR / "figure_unadjusted_gsva_pca_original_clusters.png",
        "Unadjusted GSVA PCA colored by original k=7 clusters",
    )

    plot_pca_clusters(
        pc_adjusted,
        adjusted_labels,
        OUT_DIR / "figure_nonregion_metadata_adjusted_gsva_pca_adjusted_clusters.png",
        "Non-region metadata-adjusted GSVA PCA colored by adjusted clusters",
    )

    return MetadataCovariateResult(
        metadata=metadata,
        covariates_used=covariate_info,
        covariate_tests=covariate_tests,
        prediction_summary=prediction_summary,
        clustering_stability=clustering_stability,
    )


if __name__ == "__main__":
    result = run_metadata_covariate_analysis()

    print("\nSaved outputs to:")
    print(OUT_DIR)

    print("\nMetadata covariates used:")
    print(result.covariates_used)

    print("\nTop metadata-cluster association tests:")
    print(result.covariate_tests.head(20))

    print("\nMetadata-only prediction summary:")
    print(result.prediction_summary)

    print("\nMetadata-adjusted clustering stability summary:")
    print(result.clustering_stability)
