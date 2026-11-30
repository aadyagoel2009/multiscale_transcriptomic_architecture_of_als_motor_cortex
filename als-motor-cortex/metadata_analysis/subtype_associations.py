"""
Clinical relevance of ALS motor-cortex molecular subtypes
=========================================================

Purpose
-------
This analysis asks the reverse metadata question:

    Do the k = 7 molecular subtypes differ in clinical parameters?

It complements the prior metadata/confounding analysis, which asked whether
clinical, demographic, or technical variables explained subtype assignment.

Key updates in this version
---------------------------
1. Cleans metadata categories more strictly:
      - normalizes Male/male/M and Female/female/F
      - treats Not Applicable, Unknown, NA, etc. as missing
      - harmonizes Yes/No-style variables
      - harmonizes common onset-site labels
2. Removes impossible clinical continuous values:
      - disease duration <= 0 is missing
      - age at symptom onset <= 0 is missing
      - age at death <= 0 is missing
      - age at diagnosis <= 0 is missing
3. Uses a permutation chi-square test for sparse categorical tables.
   The preferred p-value is permutation-based when expected counts are low.
4. Adds n labels to categorical stacked-bar x-axis labels.
5. Drops linearly dependent Cox-model columns before fitting, which avoids
   unstable estimates from collinear technical covariates.

Important interpretation note
-----------------------------
For postmortem samples, disease duration usually has no right-censoring because
all included individuals are deceased. Therefore, Kaplan-Meier and Cox analyses
should be interpreted as disease-duration/survival-distribution analyses rather
than prospective censored survival analyses.

Run
---
python \
    ./metadata_analysis/subtype_associations.py
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Paths

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results_motor_cortex"

METADATA_PATH = (
    RESULTS_DIR
    / "metadata_covariate_analysis_clinical_nonregion"
    / "metadata_joined_to_k7_clusters.csv"
)

OUT_DIR = RESULTS_DIR / "clinical_subtype_relevance_analysis_cleaned"


# Analysis settings

CLUSTER_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]

MIN_TOTAL_N = 20
MIN_GROUP_N = 5
MIN_CATEGORIES_WITH_N = 2
FDR_ALPHA = 0.05

# Categorical testing.
PERMUTATION_N = 10000
PERMUTATION_SEED = 123
USE_PERMUTATION_IF_MIN_EXPECTED_LT = 5.0

# Cox model settings.
MAX_COX_PARAMETERS = 20
MIN_COX_ROWS_PER_PARAMETER = 6


# Column detection

COLUMN_CANDIDATES = {
    "sample_id": [
        "sample_id",
        "sample",
        "SampleID",
        "sample_identifier",
    ],
    "cluster": [
        "cluster",
        "k7_cluster",
        "cluster_k7",
        "subtype",
        "subtype_k7",
    ],
    "disease_duration_months": [
        "clinical__disease_duration_in_months",
        "disease_duration_in_months",
        "disease_duration_months",
        "disease duration in months",
        "disease_duration",
        "clinical_disease_duration",
    ],
    "age_at_symptom_onset": [
        "clinical__age_at_symptom_onset",
        "age_at_symptom_onset",
        "age at symptom onset",
        "clinical__age_at_onset",
        "age_at_onset",
        "onset_age",
    ],
    "age_at_death": [
        "clinical__age_at_death",
        "age_at_death",
        "age at death",
        "death_age",
    ],
    "age_at_diagnosis": [
        "clinical__age_at_diagnosis",
        "age_at_diagnosis",
        "age at diagnosis",
        "diagnosis_age",
    ],
    "sex": [
        "clinical__sex",
        "demographics__sex",
        "subject__sex",
        "sex",
        "gender",
    ],
    "site_of_motor_onset": [
        "clinical__site_of_motor_onset",
        "site_of_motor_onset",
        "site of motor onset",
        "onset_site",
        "site_of_onset",
    ],
    "c9orf72_status": [
        "clinical__c9orf72_repeat_expansion",
        "c9orf72_repeat_expansion",
        "c9orf72",
        "C9orf72",
        "c9orf72_status",
    ],
    "family_history": [
        "clinical__family_history_of_als_ftd",
        "clinical__family_history_als_ftd",
        "family_history_of_als_ftd",
        "family_history_als_ftd",
        "family history als ftd",
        "family_history",
        "als_ftd_family_history",
    ],
    "reported_genomic_mutations": [
        "clinical__reported_genomic_mutations",
        "reported_genomic_mutations",
        "reported genomic mutations",
        "genomic_mutations",
        "mutation",
    ],
    "mnd_with_dementia": [
        "clinical__mnd_with_dementia",
        "mnd_with_dementia",
        "mnd with dementia",
        "dementia",
    ],
    "mnd_with_ftd": [
        "clinical__mnd_with_ftd",
        "mnd_with_ftd",
        "mnd with ftd",
        "ftd",
    ],
    "revised_el_escorial": [
        "clinical__revised_el_escorial_criteria",
        "clinical__revised_el_escorial",
        "revised_el_escorial_criteria",
        "revised_el_escorial",
        "revised el escorial",
        "el_escorial",
    ],
    "pmi": [
        "clinical__post_mortem_interval_in_hours",
        "technical__post_mortem_interval",
        "post_mortem_interval",
        "post-mortem interval",
        "postmortem_interval",
        "pmi",
        "PMI",
    ],
    "tissue_ph": [
        "clinical__ph",
        "technical__tissue_ph",
        "tissue_pH",
        "tissue_ph",
        "tissue pH",
        "ph",
    ],
    "sequencing_platform": [
        "clinical__platform",
        "technical__sequencing_platform",
        "sequencing_platform",
        "sequencing platform",
        "platform",
    ],
    "sequencing_preparation": [
        "clinical__prep",
        "technical__sequencing_preparation",
        "sequencing_preparation",
        "sequencing preparation",
        "library_preparation",
        "prep",
    ],
    "sequencing_type": [
        "clinical__sequencing_type",
        "technical__sequencing_type",
        "sequencing_type",
        "sequencing type",
        "seq_type",
    ],
    "source_site": [
        "clinical__site",
        "technical__source_site",
        "source_site",
        "source site",
        "site",
        "collection_site",
    ],
}


CONTINUOUS_VARIABLES = [
    "disease_duration_months",
    "age_at_symptom_onset",
    "age_at_death",
    "age_at_diagnosis",
    "pmi",
    "tissue_ph",
]

CLINICAL_CONTINUOUS_VARIABLES = [
    "disease_duration_months",
    "age_at_symptom_onset",
    "age_at_death",
    "age_at_diagnosis",
]

CATEGORICAL_VARIABLES = [
    "sex",
    "site_of_motor_onset",
    "c9orf72_status",
    "family_history",
    "reported_genomic_mutations",
    "mnd_with_dementia",
    "mnd_with_ftd",
    "revised_el_escorial",
]

TECHNICAL_COVARIATES = [
    "sequencing_platform",
    "sequencing_preparation",
    "sequencing_type",
    "pmi",
    "tissue_ph",
]


FRIENDLY_NAMES = {
    "disease_duration_months": "Disease duration",
    "age_at_symptom_onset": "Age at symptom onset",
    "age_at_death": "Age at death",
    "age_at_diagnosis": "Age at diagnosis",
    "sex": "Sex",
    "site_of_motor_onset": "Site of motor onset",
    "c9orf72_status": "C9orf72 repeat expansion",
    "family_history": "ALS/FTD family history",
    "reported_genomic_mutations": "Reported genomic mutations",
    "mnd_with_dementia": "MND with dementia",
    "mnd_with_ftd": "MND with FTD",
    "revised_el_escorial": "Revised El Escorial",
    "pmi": "Postmortem interval",
    "tissue_ph": "Tissue pH",
    "sequencing_platform": "Sequencing platform",
    "sequencing_preparation": "Sequencing preparation",
    "sequencing_type": "Sequencing type",
    "source_site": "Source/site",
}


MISSING_STRINGS = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "unknown",
    "unk",
    "not available",
    "not_available",
    "not applicable",
    "not_applicable",
    "not-applicable",
    "n.a.",
    "missing",
    "no data",
    "no_data",
    "not reported",
    "not_reported",
    "unavailable",
    "unspecified",
}


# Basic utility functions


def ensure_outdir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_name(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def find_column(df: pd.DataFrame, key: str) -> Optional[str]:
    candidates = COLUMN_CANDIDATES.get(key, [])

    exact = {str(c): c for c in df.columns}
    normalized = {normalize_name(c): c for c in df.columns}

    for cand in candidates:
        if cand in exact:
            return exact[cand]

    for cand in candidates:
        norm = normalize_name(cand)
        if norm in normalized:
            return normalized[norm]

    for cand in candidates:
        tokens = [t for t in normalize_name(cand).split("_") if t]
        if not tokens:
            continue
        for col in df.columns:
            col_norm = normalize_name(col)
            if all(tok in col_norm for tok in tokens):
                return col

    return None


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    return {key: find_column(df, key) for key in COLUMN_CANDIDATES}


def standardize_cluster(x) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s == "":
        return None
    if s.upper().startswith("C"):
        m = re.search(r"(\d+)", s)
        if m:
            return f"C{int(m.group(1))}"
    try:
        return f"C{int(float(s))}"
    except Exception:
        return s


def clean_raw_string(x) -> Optional[str]:
    if pd.isna(x):
        return None

    s = str(x).strip()
    if s == "":
        return None

    s = re.sub(r"\s+", " ", s)
    lower = s.lower().strip()

    if lower in MISSING_STRINGS:
        return None

    return s


def clean_yes_no(x) -> Optional[str]:
    s = clean_raw_string(x)
    if s is None:
        return None

    lower = s.lower().strip()

    yes_values = {
        "yes",
        "y",
        "true",
        "positive",
        "pos",
        "present",
        "carrier",
        "expanded",
        "expansion",
        "mutation present",
    }
    no_values = {
        "no",
        "n",
        "false",
        "negative",
        "neg",
        "absent",
        "not present",
        "non-carrier",
        "noncarrier",
        "wildtype",
        "wild-type",
        "wt",
        "none",
        "none reported",
        "no mutation",
        "no mutations",
    }

    if lower in yes_values:
        return "Yes"
    if lower in no_values:
        return "No"

    return s


def clean_sex(x) -> Optional[str]:
    s = clean_raw_string(x)
    if s is None:
        return None

    lower = s.lower().strip()
    if lower in {"male", "m"}:
        return "Male"
    if lower in {"female", "f"}:
        return "Female"

    # Keep rare valid sex annotations but standardize capitalization.
    if lower in {"other", "intersex"}:
        return s.title()

    return s.title()


def clean_onset_site(x) -> Optional[str]:
    s = clean_raw_string(x)
    if s is None:
        return None

    lower = s.lower().strip()
    lower = lower.replace("_", " ").replace("-", " ")
    lower = re.sub(r"\s+", " ", lower)

    if "bulbar" in lower:
        return "Bulbar"
    if "limb" in lower:
        return "Limb"
    if "axial" in lower:
        return "Axial"
    if "lower" in lower and "extrem" in lower:
        return "Lower extremity"
    if "upper" in lower and "extrem" in lower:
        return "Upper extremity"
    if lower in {"spinal", "spinal onset"}:
        return "Spinal"

    return s


def clean_reported_genomic_mutations(x) -> Optional[str]:
    s = clean_raw_string(x)
    if s is None:
        return None

    lower = s.lower().strip()

    no_like = {
        "no",
        "none",
        "negative",
        "no mutation",
        "no mutations",
        "none reported",
        "not detected",
        "wildtype",
        "wild-type",
        "wt",
    }
    if lower in no_like:
        return "No reported mutation"

    # Harmonize common gene names while preserving multi-gene strings.
    replacements = {
        "c9orf72": "C9orf72",
        "sod1": "SOD1",
        "tardbp": "TARDBP",
        "fus": "FUS",
        "tbk1": "TBK1",
        "vcp": "VCP",
        "opt n": "OPTN",
        "optn": "OPTN",
        "atxn2": "ATXN2",
    }

    out = s
    for old, new in replacements.items():
        out = re.sub(old, new, out, flags=re.IGNORECASE)

    return out


def clean_revised_el_escorial(x) -> Optional[str]:
    s = clean_raw_string(x)
    if s is None:
        return None

    lower = s.lower().strip()
    if "definite" in lower:
        return "Definite"
    if "probable" in lower:
        return "Probable"
    if "possible" in lower:
        return "Possible"
    if "suspected" in lower:
        return "Suspected"

    return s


def clean_category_value(x, variable: Optional[str] = None) -> Optional[str]:
    if variable == "sex":
        return clean_sex(x)
    if variable == "site_of_motor_onset":
        return clean_onset_site(x)
    if variable in {
        "c9orf72_status",
        "family_history",
        "mnd_with_dementia",
        "mnd_with_ftd",
    }:
        return clean_yes_no(x)
    if variable == "reported_genomic_mutations":
        return clean_reported_genomic_mutations(x)
    if variable == "revised_el_escorial":
        return clean_revised_el_escorial(x)

    return clean_raw_string(x)


def safe_numeric(series: pd.Series, variable: Optional[str] = None) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")

    # Remove impossible values for clinical continuous variables.
    if variable in {
        "disease_duration_months",
        "age_at_symptom_onset",
        "age_at_death",
        "age_at_diagnosis",
    }:
        x = x.mask(x <= 0)

    # Sanity filters to remove biologically impossible ages if present.
    if variable in {"age_at_symptom_onset", "age_at_death", "age_at_diagnosis"}:
        x = x.mask((x < 1) | (x > 120))

    # Disease duration in months: allow long courses but remove impossible huge values.
    if variable == "disease_duration_months":
        x = x.mask(x > 600)

    # PMI and pH basic sanity.
    if variable == "pmi":
        x = x.mask(x < 0)
    if variable == "tissue_ph":
        x = x.mask((x < 3) | (x > 10))

    return x


def collapse_rare_categories(series: pd.Series, min_n: int = 5) -> pd.Series:
    counts = series.value_counts(dropna=True)
    rare = set(counts[counts < min_n].index)
    return series.map(lambda x: "Other/rare" if pd.notna(x) and x in rare else x)


def benjamini_hochberg(
    df: pd.DataFrame, p_col: str, out_col: str = "fdr"
) -> pd.DataFrame:
    out = df.copy()
    out[out_col] = np.nan
    if p_col not in out.columns:
        return out
    mask = out[p_col].notna()
    if mask.sum() > 0:
        out.loc[mask, out_col] = multipletests(out.loc[mask, p_col], method="fdr_bh")[1]
    return out


def cramers_v_from_table(table: pd.DataFrame) -> float:
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan

    chi2, _, _, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    if n <= 0:
        return np.nan

    r, k = table.shape
    denom = n * (min(k - 1, r - 1))
    if denom <= 0:
        return np.nan

    return math.sqrt(chi2 / denom)


def epsilon_squared_kruskal(h_stat: float, n: int, k: int) -> float:
    if n <= k:
        return np.nan
    return max(0.0, (h_stat - k + 1) / (n - k))


def median_iqr(values: pd.Series) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return ""
    q1 = values.quantile(0.25)
    med = values.quantile(0.50)
    q3 = values.quantile(0.75)
    return f"{med:.2f} ({q1:.2f}-{q3:.2f})"


def make_cluster_palette():
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    return {cluster: cycle[i % len(cycle)] for i, cluster in enumerate(CLUSTER_ORDER)}


# Categorical tests


def chi_square_statistic_from_table(table: np.ndarray) -> float:
    table = np.asarray(table, dtype=float)
    if table.ndim != 2 or table.size == 0:
        return np.nan

    n = table.sum()
    if n <= 0:
        return np.nan

    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / n

    valid = expected > 0
    if not np.any(valid):
        return np.nan

    return float(
        ((table - expected) ** 2 / np.where(valid, expected, np.nan))[valid].sum()
    )


def permutation_chi_square_pvalue(
    table: pd.DataFrame, n_perm: int = PERMUTATION_N, seed: int = PERMUTATION_SEED
) -> float:
    """Permutation p-value for association between row labels and category labels.

    Preserves cluster sizes and category counts by shuffling categories relative to
    cluster labels. This is useful for sparse tables where asymptotic chi-square
    p-values can be unstable.
    """
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan

    observed = chi_square_statistic_from_table(table.to_numpy())
    if pd.isna(observed):
        return np.nan

    row_labels = []
    cat_labels = []

    for i, row_name in enumerate(table.index):
        for j, col_name in enumerate(table.columns):
            count = int(table.iloc[i, j])
            row_labels.extend([i] * count)
            cat_labels.extend([j] * count)

    row_labels = np.asarray(row_labels)
    cat_labels = np.asarray(cat_labels)

    if len(row_labels) < MIN_TOTAL_N:
        return np.nan

    rng = np.random.default_rng(seed)
    greater_equal = 0

    for _ in range(n_perm):
        shuffled = rng.permutation(cat_labels)
        perm_table = np.zeros_like(table.to_numpy(), dtype=int)
        np.add.at(perm_table, (row_labels, shuffled), 1)
        perm_stat = chi_square_statistic_from_table(perm_table)
        if perm_stat >= observed - 1e-12:
            greater_equal += 1

    return float((greater_equal + 1) / (n_perm + 1))


# Data loading and cleaning


def load_metadata() -> Tuple[pd.DataFrame, Dict[str, Optional[str]], pd.DataFrame]:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    raw = pd.read_csv(METADATA_PATH)
    columns = detect_columns(raw)

    if columns["cluster"] is None:
        raise RuntimeError("Could not detect cluster column.")

    meta = raw.copy()
    meta["cluster_str"] = meta[columns["cluster"]].map(standardize_cluster)
    meta = meta[meta["cluster_str"].isin(CLUSTER_ORDER)].copy()

    cleaning_rows = []

    for key, col in columns.items():
        if col is None or key == "cluster":
            continue

        before_nonmissing = int(meta[col].notna().sum())

        if key in CONTINUOUS_VARIABLES:
            cleaned = safe_numeric(meta[col], variable=key)
        elif key in CATEGORICAL_VARIABLES or key in TECHNICAL_COVARIATES:
            cleaned = meta[col].map(lambda x: clean_category_value(x, variable=key))
        else:
            cleaned = meta[col]

        meta[key] = cleaned
        after_nonmissing = int(meta[key].notna().sum())

        cleaning_rows.append(
            {
                "standard_variable": key,
                "detected_column": col,
                "nonmissing_before_cleaning": before_nonmissing,
                "nonmissing_after_cleaning": after_nonmissing,
                "n_set_to_missing_by_cleaning": before_nonmissing - after_nonmissing,
            }
        )

    cleaning_report = pd.DataFrame(cleaning_rows)

    return meta, columns, cleaning_report


def write_column_detection_report(
    columns: Dict[str, Optional[str]], cleaning_report: pd.DataFrame
) -> None:
    rows = []
    for key, col in columns.items():
        rows.append(
            {
                "standard_variable": key,
                "detected_column": col if col is not None else "",
                "friendly_name": FRIENDLY_NAMES.get(key, key),
            }
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "detected_metadata_columns.csv", index=False)
    cleaning_report.to_csv(OUT_DIR / "metadata_cleaning_report.csv", index=False)


def make_missingness_summary(meta: pd.DataFrame) -> pd.DataFrame:
    variables = [
        v
        for v in (
            CLINICAL_CONTINUOUS_VARIABLES + CATEGORICAL_VARIABLES + TECHNICAL_COVARIATES
        )
        if v in meta.columns
    ]

    rows = []
    for var in variables:
        for cluster in CLUSTER_ORDER:
            sub = meta[meta["cluster_str"] == cluster]
            rows.append(
                {
                    "variable": var,
                    "friendly_name": FRIENDLY_NAMES.get(var, var),
                    "cluster": cluster,
                    "n_total_cluster": len(sub),
                    "n_nonmissing_after_cleaning": int(sub[var].notna().sum()),
                    "missing_fraction_after_cleaning": float(sub[var].isna().mean())
                    if len(sub)
                    else np.nan,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "clinical_metadata_missingness_by_subtype.csv", index=False)
    return out


# Association tests


def continuous_summaries_and_tests(
    meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    test_rows = []

    for var in [v for v in CLINICAL_CONTINUOUS_VARIABLES if v in meta.columns]:
        groups = []
        group_labels = []

        for cluster in CLUSTER_ORDER:
            vals = pd.to_numeric(
                meta.loc[meta["cluster_str"] == cluster, var], errors="coerce"
            ).dropna()
            summary_rows.append(
                {
                    "variable": var,
                    "friendly_name": FRIENDLY_NAMES.get(var, var),
                    "cluster": cluster,
                    "n": int(vals.size),
                    "mean": float(vals.mean()) if vals.size else np.nan,
                    "sd": float(vals.std(ddof=1)) if vals.size > 1 else np.nan,
                    "median": float(vals.median()) if vals.size else np.nan,
                    "q1": float(vals.quantile(0.25)) if vals.size else np.nan,
                    "q3": float(vals.quantile(0.75)) if vals.size else np.nan,
                    "median_iqr": median_iqr(vals),
                }
            )

            if vals.size >= MIN_GROUP_N:
                groups.append(vals.to_numpy())
                group_labels.append(cluster)

        total_n = int(sum(len(g) for g in groups))

        if len(groups) >= MIN_CATEGORIES_WITH_N and total_n >= MIN_TOTAL_N:
            h_stat, p_value = stats.kruskal(*groups)
            effect = epsilon_squared_kruskal(h_stat, total_n, len(groups))
        else:
            h_stat, p_value, effect = np.nan, np.nan, np.nan

        test_rows.append(
            {
                "variable": var,
                "friendly_name": FRIENDLY_NAMES.get(var, var),
                "variable_type": "continuous",
                "test": "Kruskal-Wallis",
                "groups_tested": ";".join(group_labels),
                "n_total_tested": total_n,
                "statistic": h_stat,
                "p_value": p_value,
                "p_value_source": "asymptotic_kruskal",
                "effect_size": effect,
                "effect_size_name": "epsilon_squared",
            }
        )

    summary = pd.DataFrame(summary_rows)
    tests = pd.DataFrame(test_rows)
    tests = benjamini_hochberg(tests, "p_value", "fdr")

    summary.to_csv(OUT_DIR / "continuous_clinical_summary_by_subtype.csv", index=False)
    tests.to_csv(OUT_DIR / "continuous_clinical_association_tests.csv", index=False)

    return summary, tests


def categorical_summaries_and_tests(
    meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    test_rows = []

    for var in [v for v in CATEGORICAL_VARIABLES if v in meta.columns]:
        collapsed = collapse_rare_categories(meta[var], min_n=MIN_GROUP_N)
        temp = pd.DataFrame(
            {
                "cluster_str": meta["cluster_str"],
                "value": collapsed,
            }
        ).dropna()

        for cluster in CLUSTER_ORDER:
            sub = temp[temp["cluster_str"] == cluster]
            total = len(sub)
            counts = sub["value"].value_counts()
            for category, count in counts.items():
                summary_rows.append(
                    {
                        "variable": var,
                        "friendly_name": FRIENDLY_NAMES.get(var, var),
                        "cluster": cluster,
                        "category": category,
                        "n": int(count),
                        "cluster_nonmissing_n_after_cleaning": int(total),
                        "fraction_within_cluster": float(count / total)
                        if total > 0
                        else np.nan,
                    }
                )

        table = pd.crosstab(temp["cluster_str"], temp["value"])
        table = table.reindex(CLUSTER_ORDER).dropna(how="all")
        table = table.loc[:, table.sum(axis=0) > 0]

        table.to_csv(OUT_DIR / f"crosstab_{var}_by_subtype.csv")

        if (
            table.shape[0] >= MIN_CATEGORIES_WITH_N
            and table.shape[1] >= MIN_CATEGORIES_WITH_N
            and table.to_numpy().sum() >= MIN_TOTAL_N
        ):
            chi2, chi_p_value, dof, expected = stats.chi2_contingency(table)
            min_expected = float(np.min(expected)) if expected.size else np.nan
            effect = cramers_v_from_table(table)

            if min_expected < USE_PERMUTATION_IF_MIN_EXPECTED_LT:
                perm_p_value = permutation_chi_square_pvalue(
                    table, n_perm=PERMUTATION_N, seed=PERMUTATION_SEED
                )
                preferred_p = perm_p_value
                p_source = f"permutation_chi_square_{PERMUTATION_N}_permutations"
            else:
                perm_p_value = np.nan
                preferred_p = chi_p_value
                p_source = "asymptotic_chi_square"
        else:
            chi2, chi_p_value, dof, effect, min_expected = (
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            )
            perm_p_value, preferred_p, p_source = np.nan, np.nan, "not_tested"

        test_rows.append(
            {
                "variable": var,
                "friendly_name": FRIENDLY_NAMES.get(var, var),
                "variable_type": "categorical",
                "test": "chi-square with permutation fallback",
                "n_total_tested": int(table.to_numpy().sum()) if not table.empty else 0,
                "n_categories": int(table.shape[1]) if not table.empty else 0,
                "statistic": chi2,
                "degrees_of_freedom": dof,
                "chi_square_p_value": chi_p_value,
                "permutation_p_value": perm_p_value,
                "p_value": preferred_p,
                "p_value_source": p_source,
                "effect_size": effect,
                "effect_size_name": "cramers_v",
                "minimum_expected_count": min_expected,
            }
        )

    summary = pd.DataFrame(summary_rows)
    tests = pd.DataFrame(test_rows)
    tests = benjamini_hochberg(tests, "p_value", "fdr")

    summary.to_csv(OUT_DIR / "categorical_clinical_summary_by_subtype.csv", index=False)
    tests.to_csv(OUT_DIR / "categorical_clinical_association_tests.csv", index=False)

    return summary, tests


# Kaplan-Meier and log-rank


def km_curve(times: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"time": times, "event": events}).dropna()
    df = df[df["time"] > 0].sort_values("time")

    if df.empty:
        return pd.DataFrame(columns=["time", "survival", "n_at_risk", "n_events"])

    event_times = np.sort(df.loc[df["event"] == 1, "time"].unique())

    survival = 1.0
    rows = [{"time": 0.0, "survival": 1.0, "n_at_risk": len(df), "n_events": 0}]

    for t in event_times:
        at_risk = int((df["time"] >= t).sum())
        n_events = int(((df["time"] == t) & (df["event"] == 1)).sum())

        if at_risk > 0:
            survival *= 1.0 - n_events / at_risk

        rows.append(
            {
                "time": float(t),
                "survival": float(survival),
                "n_at_risk": at_risk,
                "n_events": n_events,
            }
        )

    return pd.DataFrame(rows)


def logrank_test_multi(
    times: pd.Series, groups: pd.Series, events: Optional[pd.Series] = None
) -> Dict[str, float]:
    data = pd.DataFrame({"time": times, "group": groups})
    if events is None:
        data["event"] = 1
    else:
        data["event"] = events

    data = data.dropna()
    data = data[data["time"] > 0].copy()
    data["event"] = data["event"].astype(int)

    group_order = [g for g in CLUSTER_ORDER if g in set(data["group"])]
    if len(group_order) < 2:
        return {"statistic": np.nan, "p_value": np.nan, "df": np.nan, "n": len(data)}

    event_times = np.sort(data.loc[data["event"] == 1, "time"].unique())
    k = len(group_order)

    O_minus_E = np.zeros(k)
    V = np.zeros((k, k))

    for t in event_times:
        at_risk = np.array(
            [((data["group"] == g) & (data["time"] >= t)).sum() for g in group_order],
            dtype=float,
        )

        observed = np.array(
            [
                (
                    (data["group"] == g) & (data["time"] == t) & (data["event"] == 1)
                ).sum()
                for g in group_order
            ],
            dtype=float,
        )

        n_risk = at_risk.sum()
        d = observed.sum()

        if n_risk <= 1 or d == 0:
            continue

        expected = at_risk * d / n_risk
        O_minus_E += observed - expected

        factor = d * (n_risk - d) / (n_risk * n_risk * (n_risk - 1.0))
        V += factor * (
            np.diag(at_risk * (n_risk - at_risk))
            - np.outer(at_risk, at_risk)
            + np.diag(at_risk * at_risk)
        )

    vec = O_minus_E[:-1]
    mat = V[:-1, :-1]

    try:
        stat = float(vec.T @ np.linalg.pinv(mat) @ vec)
        df = k - 1
        p = float(stats.chi2.sf(stat, df))
    except Exception:
        stat, df, p = np.nan, k - 1, np.nan

    return {"statistic": stat, "p_value": p, "df": df, "n": len(data)}


def logrank_test_pairwise(
    times: pd.Series, group_binary: pd.Series, events: Optional[pd.Series] = None
) -> Dict[str, float]:
    data = pd.DataFrame({"time": times, "group": group_binary})
    if events is None:
        data["event"] = 1
    else:
        data["event"] = events

    data = data.dropna()
    data = data[data["time"] > 0].copy()

    levels = list(data["group"].dropna().unique())
    if len(levels) != 2:
        return {"statistic": np.nan, "p_value": np.nan, "n": len(data)}

    result = logrank_test_multi(data["time"], data["group"], data["event"])
    return {
        "statistic": result["statistic"],
        "p_value": result["p_value"],
        "n": result["n"],
    }


def survival_duration_analysis(
    meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "disease_duration_months" not in meta.columns:
        empty = pd.DataFrame()
        return empty, empty, empty

    data = meta[["cluster_str", "disease_duration_months"]].copy()
    data["disease_duration_months"] = safe_numeric(
        data["disease_duration_months"], variable="disease_duration_months"
    )
    data = data.dropna()
    data = data[data["disease_duration_months"] > 0].copy()
    data["event"] = 1

    summary_rows = []
    for cluster in CLUSTER_ORDER:
        vals = data.loc[
            data["cluster_str"] == cluster, "disease_duration_months"
        ].dropna()
        summary_rows.append(
            {
                "cluster": cluster,
                "n": int(vals.size),
                "median_months": float(vals.median()) if vals.size else np.nan,
                "q1_months": float(vals.quantile(0.25)) if vals.size else np.nan,
                "q3_months": float(vals.quantile(0.75)) if vals.size else np.nan,
                "mean_months": float(vals.mean()) if vals.size else np.nan,
                "sd_months": float(vals.std(ddof=1)) if vals.size > 1 else np.nan,
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUT_DIR / "disease_duration_survival_summary_by_subtype.csv", index=False
    )

    omnibus = logrank_test_multi(
        times=data["disease_duration_months"],
        groups=data["cluster_str"],
        events=data["event"],
    )
    omnibus_df = pd.DataFrame(
        [
            {
                "test": "omnibus_logrank",
                "statistic": omnibus["statistic"],
                "degrees_of_freedom": omnibus["df"],
                "p_value": omnibus["p_value"],
                "n_total": omnibus["n"],
                "interpretation_note": "All samples treated as events; postmortem disease duration analyzed as survival-time distribution.",
            }
        ]
    )
    omnibus_df.to_csv(OUT_DIR / "disease_duration_omnibus_logrank.csv", index=False)

    pair_rows = []
    for i, a in enumerate(CLUSTER_ORDER):
        for b in CLUSTER_ORDER[i + 1 :]:
            sub = data[data["cluster_str"].isin([a, b])].copy()
            if (sub["cluster_str"] == a).sum() < MIN_GROUP_N or (
                sub["cluster_str"] == b
            ).sum() < MIN_GROUP_N:
                stat, pval, n = np.nan, np.nan, len(sub)
            else:
                res = logrank_test_pairwise(
                    times=sub["disease_duration_months"],
                    group_binary=sub["cluster_str"],
                    events=sub["event"],
                )
                stat, pval, n = res["statistic"], res["p_value"], res["n"]

            pair_rows.append(
                {
                    "cluster_a": a,
                    "cluster_b": b,
                    "n_a": int((sub["cluster_str"] == a).sum()),
                    "n_b": int((sub["cluster_str"] == b).sum()),
                    "logrank_statistic": stat,
                    "p_value": pval,
                    "n_total": n,
                }
            )

    pairwise = pd.DataFrame(pair_rows)
    pairwise = benjamini_hochberg(pairwise, "p_value", "fdr")
    pairwise.to_csv(OUT_DIR / "disease_duration_pairwise_logrank.csv", index=False)

    return summary, omnibus_df, pairwise


# Cox regression


def drop_linearly_dependent_columns(
    X: pd.DataFrame, tol: float = 1e-10
) -> Tuple[pd.DataFrame, List[str]]:
    """Greedily keep columns only when they increase numerical matrix rank."""
    if X.empty:
        return X, []

    kept = []
    dropped = []
    current = np.empty((X.shape[0], 0))
    current_rank = 0

    for col in X.columns:
        candidate = np.column_stack([current, X[col].to_numpy(dtype=float)])
        rank = np.linalg.matrix_rank(candidate, tol=tol)

        if rank > current_rank:
            kept.append(col)
            current = candidate
            current_rank = rank
        else:
            dropped.append(col)

    return X[kept], dropped


def prepare_cox_design(
    meta: pd.DataFrame,
    covariates: List[str],
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str], str]:
    cols = ["cluster_str", "disease_duration_months"] + [
        c for c in covariates if c in meta.columns
    ]
    data = meta[cols].copy()
    data["disease_duration_months"] = safe_numeric(
        data["disease_duration_months"], variable="disease_duration_months"
    )
    data = data.dropna(subset=["cluster_str", "disease_duration_months"])
    data = data[data["disease_duration_months"] > 0].copy()
    data["event"] = 1

    cluster_cat = pd.Categorical(
        data["cluster_str"], categories=CLUSTER_ORDER, ordered=False
    )
    cluster_dummies = pd.get_dummies(cluster_cat, prefix="cluster", drop_first=True)
    cluster_dummies.index = data.index

    design_parts = [cluster_dummies]
    included_covariates = ["cluster indicators with C1 reference"]

    for cov in covariates:
        if cov not in data.columns:
            continue

        if cov in CONTINUOUS_VARIABLES:
            x = safe_numeric(data[cov], variable=cov)
            if x.notna().sum() < MIN_TOTAL_N:
                continue
            if x.std(skipna=True) == 0 or pd.isna(x.std(skipna=True)):
                continue
            z = (x - x.mean(skipna=True)) / x.std(skipna=True)
            design_parts.append(pd.DataFrame({cov: z}, index=data.index))
            included_covariates.append(cov)
        else:
            cat = collapse_rare_categories(data[cov], min_n=MIN_GROUP_N)
            if cat.notna().sum() < MIN_TOTAL_N or cat.nunique(dropna=True) < 2:
                continue
            dummies = pd.get_dummies(cat, prefix=cov, drop_first=True)
            dummies.index = data.index
            design_parts.append(dummies)
            included_covariates.append(cov)

    X = pd.concat(design_parts, axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    complete = X.notna().all(axis=1) & data["disease_duration_months"].notna()

    X = X.loc[complete].astype(float)
    time = data.loc[complete, "disease_duration_months"].astype(float)
    event = data.loc[complete, "event"].astype(int)

    keep_cols = [c for c in X.columns if X[c].std(ddof=0) > 0]
    zero_var_dropped = [c for c in X.columns if c not in keep_cols]
    X = X[keep_cols]

    X, linear_dropped = drop_linearly_dependent_columns(X)

    notes = []
    if zero_var_dropped:
        notes.append("Dropped zero-variance columns: " + ";".join(zero_var_dropped))
    if linear_dropped:
        notes.append("Dropped linearly dependent columns: " + ";".join(linear_dropped))

    if X.shape[1] > MAX_COX_PARAMETERS:
        notes.append(
            f"Trimmed Cox model from {X.shape[1]} to {MAX_COX_PARAMETERS} parameters."
        )
        cluster_cols = [c for c in X.columns if c.startswith("cluster_")]
        non_cluster_cols = [c for c in X.columns if not c.startswith("cluster_")]
        keep = (
            cluster_cols
            + non_cluster_cols[: max(0, MAX_COX_PARAMETERS - len(cluster_cols))]
        )
        X = X[keep]

    if len(time) < max(MIN_TOTAL_N, MIN_COX_ROWS_PER_PARAMETER * max(1, X.shape[1])):
        notes.append(
            f"Complete-case sample may be small for Cox model: n={len(time)}, p={X.shape[1]}."
        )

    return X, time, event, included_covariates, " ".join(notes)


def run_cox_model(
    meta: pd.DataFrame, model_name: str, covariates: List[str]
) -> pd.DataFrame:
    if "disease_duration_months" not in meta.columns:
        return pd.DataFrame(
            [
                {
                    "model": model_name,
                    "status": "skipped",
                    "note": "Disease duration column not available.",
                }
            ]
        )

    try:
        from statsmodels.duration.hazard_regression import PHReg
    except Exception as exc:
        return pd.DataFrame(
            [
                {
                    "model": model_name,
                    "status": "skipped",
                    "note": f"statsmodels PHReg unavailable: {exc}",
                }
            ]
        )

    X, time, event, included, note = prepare_cox_design(meta, covariates)

    if X.empty or X.shape[1] == 0:
        return pd.DataFrame(
            [
                {
                    "model": model_name,
                    "status": "skipped",
                    "note": "No usable covariates after complete-case filtering.",
                }
            ]
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = PHReg(time, X, status=event)
            fit = model.fit(disp=False)
    except Exception as exc:
        return pd.DataFrame(
            [
                {
                    "model": model_name,
                    "status": "failed",
                    "note": f"Cox model failed: {exc}",
                    "n_complete": len(time),
                    "n_parameters": X.shape[1],
                }
            ]
        )

    params = pd.Series(fit.params, index=X.columns)
    pvals = pd.Series(fit.pvalues, index=X.columns)

    try:
        ci = pd.DataFrame(
            fit.conf_int(), index=X.columns, columns=["coef_ci_low", "coef_ci_high"]
        )
    except Exception:
        ci = pd.DataFrame(
            index=X.columns, data={"coef_ci_low": np.nan, "coef_ci_high": np.nan}
        )

    rows = []
    for cov in X.columns:
        beta = params[cov]
        rows.append(
            {
                "model": model_name,
                "status": "fit",
                "term": cov,
                "coef": beta,
                "hazard_ratio": math.exp(beta) if pd.notna(beta) else np.nan,
                "ci_low": math.exp(ci.loc[cov, "coef_ci_low"])
                if pd.notna(ci.loc[cov, "coef_ci_low"])
                else np.nan,
                "ci_high": math.exp(ci.loc[cov, "coef_ci_high"])
                if pd.notna(ci.loc[cov, "coef_ci_high"])
                else np.nan,
                "p_value": pvals[cov],
                "n_complete": len(time),
                "n_parameters": X.shape[1],
                "included_covariates": ";".join(included),
                "note": note,
            }
        )

    out = pd.DataFrame(rows)
    out = benjamini_hochberg(out, "p_value", "fdr")
    return out


def cox_models(meta: pd.DataFrame) -> pd.DataFrame:
    models = []

    models.append(
        run_cox_model(
            meta=meta,
            model_name="cox_unadjusted_subtype",
            covariates=[],
        )
    )

    models.append(
        run_cox_model(
            meta=meta,
            model_name="cox_adjusted_age_onset_sex",
            covariates=[
                "age_at_symptom_onset",
                "sex",
            ],
        )
    )

    models.append(
        run_cox_model(
            meta=meta,
            model_name="cox_adjusted_clinical_technical",
            covariates=[
                "age_at_symptom_onset",
                "sex",
                "pmi",
                "tissue_ph",
                "sequencing_platform",
                "sequencing_preparation",
                "sequencing_type",
            ],
        )
    )

    out = pd.concat(models, ignore_index=True)
    out.to_csv(OUT_DIR / "cox_disease_duration_by_subtype_models.csv", index=False)
    return out


# Plotting


def plot_continuous_box(
    meta: pd.DataFrame, var: str, filename: str, ylabel: str
) -> None:
    if var not in meta.columns:
        return

    data = [
        pd.to_numeric(meta.loc[meta["cluster_str"] == cluster, var], errors="coerce")
        .dropna()
        .to_numpy()
        for cluster in CLUSTER_ORDER
    ]

    if sum(len(x) for x in data) == 0:
        return

    labels = [f"{cluster}\nn={len(vals)}" for cluster, vals in zip(CLUSTER_ORDER, data)]

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.boxplot(data, labels=labels, showfliers=False)

    rng = np.random.default_rng(42)
    for i, vals in enumerate(data, start=1):
        if len(vals) == 0:
            continue
        jitter = rng.normal(loc=i, scale=0.045, size=len(vals))
        ax.scatter(jitter, vals, s=14, alpha=0.55)

    ax.set_xlabel("Molecular subtype")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} across ALS motor-cortex subtypes", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=300)
    fig.savefig(OUT_DIR / filename.replace(".png", ".pdf"))
    plt.close(fig)


def plot_categorical_stacked(
    meta: pd.DataFrame, var: str, filename: str, title: str
) -> None:
    if var not in meta.columns:
        return

    temp = pd.DataFrame(
        {
            "cluster": meta["cluster_str"],
            "value": collapse_rare_categories(meta[var], min_n=MIN_GROUP_N),
        }
    ).dropna()

    if temp.empty or temp["value"].nunique() < 2:
        return

    table = pd.crosstab(temp["cluster"], temp["value"])
    table = table.reindex(CLUSTER_ORDER).fillna(0)
    proportions = table.div(table.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

    xlabels = [
        f"{cluster}\nn={int(table.loc[cluster].sum())}" for cluster in proportions.index
    ]

    fig, ax = plt.subplots(figsize=(9.4, 5.7))
    bottom = np.zeros(len(proportions))
    x = np.arange(len(proportions.index))

    for category in proportions.columns:
        vals = proportions[category].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=str(category))
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction within subtype")
    ax.set_xlabel("Molecular subtype")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / filename.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_km_curves(meta: pd.DataFrame) -> None:
    if "disease_duration_months" not in meta.columns:
        return

    palette = make_cluster_palette()
    fig, ax = plt.subplots(figsize=(8.7, 5.7))

    wrote_any = False
    all_curves = []

    for cluster in CLUSTER_ORDER:
        vals = pd.to_numeric(
            meta.loc[meta["cluster_str"] == cluster, "disease_duration_months"],
            errors="coerce",
        ).dropna()
        vals = vals[vals > 0]
        if len(vals) < MIN_GROUP_N:
            continue

        curve = km_curve(vals.to_numpy(), np.ones(len(vals)))
        curve["cluster"] = cluster
        all_curves.append(curve)

        ax.step(
            curve["time"],
            curve["survival"],
            where="post",
            label=f"{cluster} (n={len(vals)})",
            color=palette.get(cluster, None),
            linewidth=1.8,
        )
        wrote_any = True

    if not wrote_any:
        plt.close(fig)
        return

    pd.concat(all_curves, ignore_index=True).to_csv(
        OUT_DIR / "kaplan_meier_disease_duration_curves_by_subtype.csv",
        index=False,
    )

    ax.set_xlabel("Disease duration (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title(
        "Disease-duration survival curves by molecular subtype", fontweight="bold"
    )
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "figure_kaplan_meier_disease_duration_by_subtype.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "figure_kaplan_meier_disease_duration_by_subtype.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_association_fdr(all_tests: pd.DataFrame) -> None:
    if all_tests.empty or "global_fdr" not in all_tests.columns:
        return

    plot_df = all_tests.dropna(subset=["global_fdr"]).copy()
    if plot_df.empty:
        return

    plot_df["neg_log10_global_fdr"] = -np.log10(
        plot_df["global_fdr"].clip(lower=1e-300)
    )
    plot_df = plot_df.sort_values("neg_log10_global_fdr", ascending=True)

    fig, ax = plt.subplots(figsize=(8.8, max(4.8, 0.38 * len(plot_df))))
    ax.barh(plot_df["friendly_name"], plot_df["neg_log10_global_fdr"])
    ax.axvline(-np.log10(FDR_ALPHA), linestyle="--", linewidth=1.0)
    ax.set_xlabel("-log10(global FDR)")
    ax.set_ylabel("Clinical variable")
    ax.set_title(
        "Clinical-variable differences across molecular subtypes", fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "figure_clinical_association_fdr_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "figure_clinical_association_fdr_summary.pdf", bbox_inches="tight"
    )
    plt.close(fig)


def plot_cox_hr(
    cox: pd.DataFrame, model_name: str = "cox_adjusted_age_onset_sex"
) -> None:
    if cox.empty or "status" not in cox.columns:
        return

    plot_df = cox[
        (cox["model"] == model_name)
        & (cox["status"] == "fit")
        & (cox["term"].astype(str).str.startswith("cluster_"))
    ].copy()

    if plot_df.empty:
        return

    plot_df["subtype"] = plot_df["term"].str.replace("cluster_", "", regex=False)
    plot_df = plot_df.sort_values("hazard_ratio", ascending=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    y = np.arange(len(plot_df))

    ax.errorbar(
        plot_df["hazard_ratio"],
        y,
        xerr=[
            plot_df["hazard_ratio"] - plot_df["ci_low"],
            plot_df["ci_high"] - plot_df["hazard_ratio"],
        ],
        fmt="o",
        capsize=3,
    )
    ax.axvline(1.0, linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["subtype"])
    ax.set_xlabel("Hazard ratio vs C1")
    ax.set_ylabel("Subtype")
    ax.set_title("Cox model of disease duration by subtype", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / f"figure_{model_name}_subtype_hazard_ratios.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / f"figure_{model_name}_subtype_hazard_ratios.pdf", bbox_inches="tight"
    )
    plt.close(fig)


def make_all_figures(
    meta: pd.DataFrame, all_tests: pd.DataFrame, cox: pd.DataFrame
) -> None:
    plot_continuous_box(
        meta,
        "disease_duration_months",
        "figure_disease_duration_by_subtype.png",
        "Disease duration (months)",
    )

    plot_continuous_box(
        meta,
        "age_at_symptom_onset",
        "figure_age_at_symptom_onset_by_subtype.png",
        "Age at symptom onset",
    )

    plot_continuous_box(
        meta,
        "age_at_death",
        "figure_age_at_death_by_subtype.png",
        "Age at death",
    )

    plot_categorical_stacked(
        meta,
        "site_of_motor_onset",
        "figure_site_of_motor_onset_by_subtype.png",
        "Site of motor onset across molecular subtypes",
    )

    plot_categorical_stacked(
        meta,
        "c9orf72_status",
        "figure_c9orf72_status_by_subtype.png",
        "C9orf72 repeat expansion status across molecular subtypes",
    )

    plot_categorical_stacked(
        meta,
        "family_history",
        "figure_family_history_by_subtype.png",
        "ALS/FTD family history across molecular subtypes",
    )

    plot_categorical_stacked(
        meta,
        "sex",
        "figure_sex_by_subtype.png",
        "Sex across molecular subtypes",
    )

    plot_categorical_stacked(
        meta,
        "reported_genomic_mutations",
        "figure_reported_genomic_mutations_by_subtype.png",
        "Reported genomic mutations across molecular subtypes",
    )

    plot_km_curves(meta)
    plot_association_fdr(all_tests)

    plot_cox_hr(cox, "cox_unadjusted_subtype")
    plot_cox_hr(cox, "cox_adjusted_age_onset_sex")
    plot_cox_hr(cox, "cox_adjusted_clinical_technical")


# Summary text


def write_summary_text(
    meta: pd.DataFrame,
    columns: Dict[str, Optional[str]],
    continuous_tests: pd.DataFrame,
    categorical_tests: pd.DataFrame,
    survival_summary: pd.DataFrame,
    omnibus_logrank: pd.DataFrame,
    pairwise_logrank: pd.DataFrame,
    cox: pd.DataFrame,
) -> None:
    all_tests = pd.concat([continuous_tests, categorical_tests], ignore_index=True)
    all_tests = benjamini_hochberg(all_tests, "p_value", "global_fdr")
    sig_tests = all_tests[
        (all_tests["global_fdr"].notna()) & (all_tests["global_fdr"] < FDR_ALPHA)
    ].copy()
    sig_tests = sig_tests.sort_values("global_fdr")

    lines = []
    lines.append("CLINICAL RELEVANCE OF ALS MOTOR-CORTEX MOLECULAR SUBTYPES")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Purpose:")
    lines.append(
        "This analysis asks whether the k=7 molecular subtypes differ in clinical parameters."
    )
    lines.append(
        "It is the reverse of the metadata-confounding analysis: instead of asking whether"
    )
    lines.append(
        "metadata explains subtype assignment, it asks whether subtype membership has"
    )
    lines.append("clinical interpretability.")
    lines.append("")
    lines.append("Cleaning updates:")
    lines.append(
        "- Sex labels were standardized so Male/male/M and Female/female/F are not treated as separate categories."
    )
    lines.append(
        "- Not Applicable, Unknown, NA, and related values were treated as missing."
    )
    lines.append("- Clinical continuous values <= 0 were treated as missing.")
    lines.append(
        "- Sparse categorical tables used a permutation chi-square p-value as the preferred p-value."
    )
    lines.append(
        "- Cox-model columns that were linearly dependent were dropped before fitting."
    )
    lines.append("")
    lines.append(f"Input metadata: {METADATA_PATH}")
    lines.append(f"Total samples after cluster filtering: {len(meta)}")
    lines.append("")
    lines.append("Subtype counts:")
    for cluster in CLUSTER_ORDER:
        lines.append(f"- {cluster}: {(meta['cluster_str'] == cluster).sum()}")
    lines.append("")

    lines.append("Detected key columns:")
    for key in [
        "disease_duration_months",
        "age_at_symptom_onset",
        "age_at_death",
        "sex",
        "site_of_motor_onset",
        "c9orf72_status",
        "family_history",
        "reported_genomic_mutations",
        "sequencing_platform",
        "sequencing_preparation",
        "pmi",
        "tissue_ph",
    ]:
        lines.append(f"- {key}: {columns.get(key)}")
    lines.append("")

    lines.append("Clinical association tests after cleaning:")
    if sig_tests.empty:
        lines.append(
            "- No clinical variables were significant across subtypes after global FDR correction."
        )
    else:
        for _, row in sig_tests.iterrows():
            lines.append(
                f"- {row['friendly_name']}: {row['test']}, "
                f"p={row['p_value']:.3e}, global FDR={row['global_fdr']:.3e}, "
                f"{row['effect_size_name']}={row['effect_size']:.3f}, "
                f"p source={row.get('p_value_source', '')}"
            )
    lines.append("")

    if not survival_summary.empty:
        lines.append("Disease-duration summaries by subtype after cleaning:")
        for _, row in survival_summary.iterrows():
            if pd.isna(row["median_months"]):
                continue
            lines.append(
                f"- {row['cluster']}: n={int(row['n'])}, "
                f"median={row['median_months']:.1f} months "
                f"({row['q1_months']:.1f}-{row['q3_months']:.1f})"
            )
        lines.append("")

    if not omnibus_logrank.empty and "p_value" in omnibus_logrank.columns:
        row = omnibus_logrank.iloc[0]
        lines.append("Omnibus disease-duration log-rank analysis:")
        lines.append(
            f"- statistic={row.get('statistic', np.nan):.3f}, "
            f"df={row.get('degrees_of_freedom', np.nan)}, "
            f"p={row.get('p_value', np.nan):.3e}, "
            f"n={row.get('n_total', np.nan)}"
        )
        lines.append(
            "- Interpretation note: all postmortem samples were treated as events; therefore this"
        )
        lines.append(
            "  should be interpreted as a disease-duration distribution analysis rather than"
        )
        lines.append("  prospective censored survival analysis.")
        lines.append("")

    if not pairwise_logrank.empty:
        top_pairs = (
            pairwise_logrank.dropna(subset=["p_value"]).sort_values("p_value").head(10)
        )
        lines.append("Top pairwise disease-duration log-rank comparisons:")
        if top_pairs.empty:
            lines.append("- No valid pairwise comparisons.")
        else:
            for _, row in top_pairs.iterrows():
                lines.append(
                    f"- {row['cluster_a']} vs {row['cluster_b']}: "
                    f"p={row['p_value']:.3e}, FDR={row['fdr']:.3e}, "
                    f"n={int(row['n_a'])}/{int(row['n_b'])}"
                )
        lines.append("")

    fit_cox = (
        cox[(cox.get("status", pd.Series(dtype=str)) == "fit")]
        if not cox.empty
        else pd.DataFrame()
    )
    if not fit_cox.empty:
        lines.append("Cox model outputs:")
        for model_name in fit_cox["model"].unique():
            sub = fit_cox[
                (fit_cox["model"] == model_name)
                & (fit_cox["term"].astype(str).str.startswith("cluster_"))
            ].copy()
            if sub.empty:
                continue
            lines.append(f"- {model_name}:")
            top = sub.sort_values("p_value").head(7)
            for _, row in top.iterrows():
                lines.append(
                    f"  - {row['term']}: HR={row['hazard_ratio']:.3f} "
                    f"({row['ci_low']:.3f}-{row['ci_high']:.3f}), "
                    f"p={row['p_value']:.3e}, FDR={row['fdr']:.3e}"
                )
        lines.append("")
    else:
        lines.append("Cox model outputs:")
        lines.append(
            "- Cox models were not fit or failed. Check cox_disease_duration_by_subtype_models.csv."
        )
        lines.append("")

    lines.append("Main output files:")
    for name in [
        "detected_metadata_columns.csv",
        "metadata_cleaning_report.csv",
        "clinical_metadata_missingness_by_subtype.csv",
        "continuous_clinical_summary_by_subtype.csv",
        "categorical_clinical_summary_by_subtype.csv",
        "clinical_association_test_summary.csv",
        "disease_duration_survival_summary_by_subtype.csv",
        "disease_duration_omnibus_logrank.csv",
        "disease_duration_pairwise_logrank.csv",
        "cox_disease_duration_by_subtype_models.csv",
        "figure_disease_duration_by_subtype.png",
        "figure_kaplan_meier_disease_duration_by_subtype.png",
        "figure_clinical_association_fdr_summary.png",
        "figure_age_at_symptom_onset_by_subtype.png",
        "figure_age_at_death_by_subtype.png",
        "figure_site_of_motor_onset_by_subtype.png",
        "figure_c9orf72_status_by_subtype.png",
        "figure_family_history_by_subtype.png",
        "figure_sex_by_subtype.png",
        "figure_reported_genomic_mutations_by_subtype.png",
    ]:
        lines.append(f"- {name}")

    with open(OUT_DIR / "clinical_subtype_relevance_summary_for_paper.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


# Main


def main() -> None:
    ensure_outdir()

    print("=" * 78)
    print("CLINICAL RELEVANCE OF ALS MOTOR-CORTEX MOLECULAR SUBTYPES")
    print("=" * 78)
    print(f"Input metadata: {METADATA_PATH}")
    print(f"Output directory: {OUT_DIR}")

    meta, columns, cleaning_report = load_metadata()
    write_column_detection_report(columns, cleaning_report)

    print(f"Loaded metadata rows after cluster filtering: {meta.shape}")
    print("Subtype counts:")
    print(
        meta["cluster_str"]
        .value_counts()
        .reindex(CLUSTER_ORDER)
        .fillna(0)
        .astype(int)
        .to_string()
    )

    make_missingness_summary(meta)
    continuous_summary, continuous_tests = continuous_summaries_and_tests(meta)
    categorical_summary, categorical_tests = categorical_summaries_and_tests(meta)

    all_tests = pd.concat([continuous_tests, categorical_tests], ignore_index=True)
    all_tests = benjamini_hochberg(all_tests, "p_value", "global_fdr")
    all_tests.to_csv(OUT_DIR / "clinical_association_test_summary.csv", index=False)

    survival_summary, omnibus_logrank, pairwise_logrank = survival_duration_analysis(
        meta
    )
    cox = cox_models(meta)

    make_all_figures(meta, all_tests, cox)

    write_summary_text(
        meta=meta,
        columns=columns,
        continuous_tests=continuous_tests,
        categorical_tests=categorical_tests,
        survival_summary=survival_summary,
        omnibus_logrank=omnibus_logrank,
        pairwise_logrank=pairwise_logrank,
        cox=cox,
    )

    print("\nDone.")
    print(f"Output written to: {OUT_DIR}")
    print("Key files:")
    print(f"- {OUT_DIR / 'clinical_subtype_relevance_summary_for_paper.txt'}")
    print(f"- {OUT_DIR / 'metadata_cleaning_report.csv'}")
    print(f"- {OUT_DIR / 'clinical_association_test_summary.csv'}")
    print(f"- {OUT_DIR / 'disease_duration_survival_summary_by_subtype.csv'}")
    print(f"- {OUT_DIR / 'disease_duration_omnibus_logrank.csv'}")
    print(f"- {OUT_DIR / 'disease_duration_pairwise_logrank.csv'}")
    print(f"- {OUT_DIR / 'cox_disease_duration_by_subtype_models.csv'}")
    print(f"- {OUT_DIR / 'figure_disease_duration_by_subtype.png'}")
    print(f"- {OUT_DIR / 'figure_kaplan_meier_disease_duration_by_subtype.png'}")


if __name__ == "__main__":
    main()
