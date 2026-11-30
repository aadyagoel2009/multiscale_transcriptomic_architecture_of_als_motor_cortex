#!/usr/bin/env python3

"""
Donor-aware consensus sensitivity analysis for ALS motor-cortex subtype metadata.

Purpose:
1. Preserve sample-level subtype assignments.
2. Create donor-level consensus subtype and region calls.
3. Label unresolved mixed repeated-donor cases as DISCORDANT rather than forcing them.
4. Re-run key donor-level metadata association tests.
5. Write readable audit files showing how each donor and each sample was categorized.

Default input:
  ./results_motor_cortex/metadata_covariate_analysis_clinical_nonregion/metadata_joined_to_k7_clusters.csv

Default output:
  ./results_motor_cortex/donor_aware_consensus_sensitivity
"""

from pathlib import Path
import argparse
import json
import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_BASE = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    DEFAULT_BASE
    / "results_motor_cortex"
    / "metadata_covariate_analysis_clinical_nonregion"
    / "metadata_joined_to_k7_clusters.csv"
)
DEFAULT_OUTDIR = (
    DEFAULT_BASE / "results_motor_cortex" / "donor_aware_consensus_sensitivity"
)

DEFAULT_N_PERMUTATIONS = 10000
DEFAULT_RANDOM_SEED = 7
MIN_CONTINUOUS_GROUP_N = 3


# Add exact column names here only if auto-detection chooses the wrong column.
COLUMN_OVERRIDES: Dict[str, str] = {
    # "sample_id": "sample_id",
    # "donor_id": "patient_id",
    # "cluster": "cluster",
    # "family_history_als_ftd": "clinical__family_history_als_ftd",
    # "site_of_motor_onset": "clinical__site_of_motor_onset",
    # "reported_genomic_mutation": "clinical__reported_genomic_mutation",
    # "c9orf72": "clinical__c9orf72_repeat_expansion",
    # "disease_duration": "clinical__disease_duration_months",
}


CATEGORICAL_VARIABLES: Dict[str, List[str]] = {
    "sex": [
        "sex",
        "gender",
        "clinical__sex",
        "clinical__gender",
    ],
    "family_history_als_ftd": [
        "family_history_als_ftd",
        "als_ftd_family_history",
        "family_history",
        "family_history_als",
        "family_history_ftd",
        "clinical__family_history",
        "clinical__family_history_als",
        "clinical__family_history_ftd",
        "clinical__family_history_als_ftd",
        "clinical__als_ftd_family_history",
    ],
    "site_of_motor_onset": [
        "site_of_motor_onset",
        "motor_onset_site",
        "onset_site",
        "site_onset",
        "clinical__site_of_motor_onset",
        "clinical__motor_onset_site",
        "clinical__onset_site",
        "clinical__site_onset",
    ],
    "reported_genomic_mutation": [
        "reported_genomic_mutation",
        "reported_mutation",
        "mutation_status",
        "genomic_mutation_status",
        "clinical__reported_genomic_mutation",
        "clinical__reported_mutation",
        "clinical__mutation_status",
        "clinical__genomic_mutation_status",
    ],
    "c9orf72": [
        "c9orf72",
        "c9orf72_repeat_expansion",
        "c9orf72_status",
        "c9_status",
        "clinical__c9orf72",
        "clinical__c9orf72_repeat_expansion",
        "clinical__c9orf72_status",
        "clinical__c9_status",
    ],
    "mnd_with_dementia": [
        "mnd_with_dementia",
        "clinical__mnd_with_dementia",
    ],
    "mnd_with_ftd": [
        "mnd_with_ftd",
        "clinical__mnd_with_ftd",
    ],
    "revised_el_escorial": [
        "revised_el_escorial",
        "el_escorial",
        "clinical__revised_el_escorial",
        "clinical__el_escorial",
    ],
}


CONTINUOUS_VARIABLES: Dict[str, List[str]] = {
    "disease_duration": [
        "disease_duration",
        "disease_duration_months",
        "duration_months",
        "survival_months",
        "clinical__disease_duration",
        "clinical__disease_duration_months",
        "clinical__survival_months",
    ],
    "age_at_symptom_onset": [
        "age_at_symptom_onset",
        "age_at_onset",
        "clinical__age_at_symptom_onset",
        "clinical__age_at_onset",
    ],
    "age_at_death": [
        "age_at_death",
        "death_age",
        "age_death",
        "clinical__age_at_death",
        "clinical__death_age",
        "clinical__age_death",
    ],
}


MISSING_VALUES = {
    "",
    "na",
    "n_a",
    "n/a",
    "nan",
    "none",
    "null",
    "unknown",
    "unk",
    "not_reported",
    "not reported",
    "not_available",
    "not available",
    "not_applicable",
    "not applicable",
    "missing",
    "unspecified",
}


def norm_col(x) -> str:
    """Normalize names or values for matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def find_column(
    df: pd.DataFrame, logical_name: str, candidates: Iterable[str]
) -> Optional[str]:
    """Find a column by exact normalized match first, then conservative fuzzy matching."""
    if logical_name in COLUMN_OVERRIDES:
        col = COLUMN_OVERRIDES[logical_name]
        if col not in df.columns:
            raise ValueError(f"Override column for {logical_name} not found: {col}")
        return col

    norm_to_col = {norm_col(c): c for c in df.columns}

    for cand in candidates:
        nc = norm_col(cand)
        if nc in norm_to_col:
            return norm_to_col[nc]

    for cand in candidates:
        nc = norm_col(cand)
        for col in df.columns:
            if norm_col(col).endswith(nc):
                return col

    for cand in candidates:
        tokens = [t for t in norm_col(cand).split("_") if len(t) > 2]
        for col in df.columns:
            ncol = norm_col(col)
            if tokens and all(t in ncol for t in tokens):
                return col

    return None


def clean_value(x):
    """Convert common missing strings to NaN and keep everything else as stripped text."""
    if pd.isna(x):
        return np.nan

    s = str(x).strip()

    if norm_col(s) in MISSING_VALUES:
        return np.nan

    return s


def clean_cluster(x):
    """Convert cluster labels to C1-C7 when possible."""
    if pd.isna(x):
        return np.nan

    s = str(x).strip()

    match = re.search(r"C\s*([1-7])", s, flags=re.IGNORECASE)
    if match:
        return f"C{match.group(1)}"

    try:
        n = int(float(s))
        if 1 <= n <= 7:
            return f"C{n}"
    except Exception:
        pass

    return s


def subtype_to_region(cluster):
    """Map k=7 subtype label to broader landscape region."""
    cluster = clean_cluster(cluster)

    if pd.isna(cluster):
        return np.nan

    if cluster in {"C1", "C3"}:
        return "Upper_C1_C3"

    if cluster == "C2":
        return "C2"

    if cluster in {"C4", "C5", "C6", "C7"}:
        return "Lower_C4_C7"

    return np.nan


def consensus_or_discordant(values):
    """
    Consensus rule for donor-level subtype/region labels.

    - One sample: use that label.
    - Multiple samples all same: use that label.
    - Three samples with two agreeing: use majority label.
    - Two different labels: DISCORDANT.
    - Three different labels: DISCORDANT.
    """
    vals = [clean_value(v) for v in values]
    vals = [v for v in vals if not pd.isna(v)]

    if len(vals) == 0:
        return np.nan

    counts = pd.Series(vals).value_counts()

    if len(counts) == 1:
        return counts.index[0]

    top_count = int(counts.iloc[0])
    second_count = int(counts.iloc[1])

    if top_count > second_count and top_count > len(vals) / 2:
        return counts.index[0]

    return "DISCORDANT"


def categorical_consensus(values):
    """
    Donor-level rule for clinical/genetic metadata.

    Clinical/genetic metadata should usually be identical across repeated samples.
    If repeated entries disagree, use a clear majority. If tied, return missing.
    """
    vals = [clean_value(v) for v in values]
    vals = [v for v in vals if not pd.isna(v)]

    if len(vals) == 0:
        return np.nan

    counts = pd.Series(vals).value_counts()

    if len(counts) == 1:
        return counts.index[0]

    if int(counts.iloc[0]) > int(counts.iloc[1]):
        return counts.index[0]

    return np.nan


def extract_numeric(x):
    """Extract a numeric value from a field if possible."""
    if pd.isna(x):
        return np.nan

    try:
        return float(x)
    except Exception:
        pass

    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(x))
    if match:
        try:
            return float(match.group(0))
        except Exception:
            return np.nan

    return np.nan


def continuous_median(values):
    """Use donor-level median for continuous variables across repeated samples."""
    nums = [extract_numeric(v) for v in values]
    nums = [v for v in nums if not pd.isna(v)]

    if len(nums) == 0:
        return np.nan

    return float(np.median(nums))


def safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(text)).strip("_")


def value_counts_json(series: pd.Series) -> str:
    """JSON-safe value counts; avoids numpy int64 serialization errors."""
    counts = series.value_counts(dropna=False)
    return json.dumps({str(k): int(v) for k, v in counts.items()}, sort_keys=True)


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR correction."""
    p_values = np.asarray(list(p_values), dtype=float)
    adjusted_out = np.full(len(p_values), np.nan)

    valid_mask = ~np.isnan(p_values)
    valid_p = p_values[valid_mask]

    if len(valid_p) == 0:
        return adjusted_out

    order = np.argsort(valid_p)
    ranked_p = valid_p[order]
    m = len(ranked_p)

    adjusted = ranked_p * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)

    valid_indices = np.where(valid_mask)[0]
    adjusted_out[valid_indices[order]] = adjusted

    return adjusted_out


def chi_square_stat_from_arrays(group_values, variable_values) -> float:
    table = pd.crosstab(
        pd.Series(group_values, name="group"),
        pd.Series(variable_values, name="variable"),
    )
    chi2, _, _, _ = stats.chi2_contingency(table, correction=False)
    return float(chi2)


def permutation_chi_square_p(
    group_values,
    variable_values,
    n_perm: int,
    seed: int,
) -> Tuple[float, float]:
    """Permutation p value for categorical association."""
    rng = np.random.default_rng(seed)

    group_values = np.asarray(group_values)
    variable_values = np.asarray(variable_values)

    observed_stat = chi_square_stat_from_arrays(group_values, variable_values)
    count_ge = 0

    for _ in range(int(n_perm)):
        shuffled = rng.permutation(variable_values)
        perm_stat = chi_square_stat_from_arrays(group_values, shuffled)
        if perm_stat >= observed_stat:
            count_ge += 1

    p_perm = (count_ge + 1) / (int(n_perm) + 1)
    return float(p_perm), float(observed_stat)


def test_categorical(
    df: pd.DataFrame,
    group_col: str,
    var_col: str,
    var_name: str,
    analysis_name: str,
    outdir: Path,
    n_permutations: int,
    random_seed: int,
) -> Optional[dict]:
    """Run donor-level categorical association test."""
    sub = df[[group_col, var_col]].copy()
    sub[group_col] = sub[group_col].map(clean_value)
    sub[var_col] = sub[var_col].map(clean_value)
    sub = sub.dropna()

    if sub[group_col].nunique() < 2 or sub[var_col].nunique() < 2:
        return None

    table = pd.crosstab(sub[group_col], sub[var_col])

    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]

    if table.shape[0] < 2 or table.shape[1] < 2:
        return None

    chi2, p_asymptotic, dof, expected = stats.chi2_contingency(table, correction=False)
    sparse_expected = bool((expected < 5).any())

    if table.shape == (2, 2):
        _, p_fisher = stats.fisher_exact(table.to_numpy())
    else:
        p_fisher = np.nan

    if sparse_expected and table.shape != (2, 2):
        p_perm, stat = permutation_chi_square_p(
            sub[group_col].to_numpy(),
            sub[var_col].to_numpy(),
            n_perm=n_permutations,
            seed=random_seed,
        )
        p_used = p_perm
        test_name = "chi-square with permutation p value"
    elif table.shape == (2, 2) and sparse_expected:
        stat = float(chi2)
        p_perm = np.nan
        p_used = float(p_fisher)
        test_name = "Fisher exact"
    else:
        stat = float(chi2)
        p_perm = np.nan
        p_used = float(p_asymptotic)
        test_name = "chi-square"

    stem = safe_filename(f"{analysis_name}_{var_name}")
    table.to_csv(outdir / f"crosstab_{stem}.csv")

    return {
        "analysis": analysis_name,
        "group": group_col,
        "variable": var_name,
        "variable_type": "categorical",
        "n": int(len(sub)),
        "n_groups": int(sub[group_col].nunique()),
        "n_variable_levels": int(sub[var_col].nunique()),
        "test": test_name,
        "statistic": float(stat),
        "df": int(dof),
        "p_asymptotic": float(p_asymptotic),
        "p_fisher": float(p_fisher) if not pd.isna(p_fisher) else np.nan,
        "p_permutation": float(p_perm) if not pd.isna(p_perm) else np.nan,
        "p_value_used": float(p_used),
        "sparse_expected_counts": sparse_expected,
        "group_counts": value_counts_json(sub[group_col]),
        "variable_counts": value_counts_json(sub[var_col]),
    }


def test_continuous(
    df: pd.DataFrame,
    group_col: str,
    var_col: str,
    var_name: str,
    analysis_name: str,
    outdir: Path,
) -> Optional[dict]:
    """Run donor-level continuous-variable association test."""
    sub = df[[group_col, var_col]].copy()
    sub[group_col] = sub[group_col].map(clean_value)
    sub[var_col] = sub[var_col].map(extract_numeric)
    sub = sub.dropna()

    if sub[group_col].nunique() < 2:
        return None

    group_counts = sub[group_col].value_counts()
    valid_groups = group_counts[group_counts >= MIN_CONTINUOUS_GROUP_N].index
    sub = sub[sub[group_col].isin(valid_groups)]

    if sub[group_col].nunique() < 2:
        return None

    grouped_values = [
        values[var_col].to_numpy() for _, values in sub.groupby(group_col)
    ]

    if any(len(values) < MIN_CONTINUOUS_GROUP_N for values in grouped_values):
        return None

    stat, p_value = stats.kruskal(*grouped_values)

    summary = (
        sub.groupby(group_col)[var_col]
        .agg(["count", "median", "mean", "std"])
        .reset_index()
    )

    stem = safe_filename(f"{analysis_name}_{var_name}")
    summary.to_csv(outdir / f"continuous_summary_{stem}.csv", index=False)

    return {
        "analysis": analysis_name,
        "group": group_col,
        "variable": var_name,
        "variable_type": "continuous",
        "n": int(len(sub)),
        "n_groups": int(sub[group_col].nunique()),
        "n_variable_levels": np.nan,
        "test": "Kruskal-Wallis",
        "statistic": float(stat),
        "df": np.nan,
        "p_asymptotic": float(p_value),
        "p_fisher": np.nan,
        "p_permutation": np.nan,
        "p_value_used": float(p_value),
        "sparse_expected_counts": np.nan,
        "group_counts": value_counts_json(sub[group_col]),
        "variable_counts": np.nan,
    }


def make_donor_tables(
    df: pd.DataFrame,
    sample_col: Optional[str],
    donor_col: str,
    cluster_col: str,
    categorical_cols: Dict[str, str],
    continuous_cols: Dict[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create donor-level, readable donor, and per-sample detail tables."""
    df = df.copy()

    df["cluster_clean"] = df[cluster_col].map(clean_cluster)
    df["region_clean"] = df["cluster_clean"].map(subtype_to_region)

    donor_rows = []
    readable_rows = []
    sample_detail_rows = []

    for donor, g in df.groupby(donor_col, dropna=False):
        g = g.copy()

        if sample_col is not None and sample_col in g.columns:
            g = g.sort_values(sample_col)
            sample_ids = g[sample_col].astype(str).tolist()
        else:
            g = g.reset_index(drop=False)
            sample_ids = g["index"].astype(str).tolist()

        sample_subtypes = [clean_value(v) for v in g["cluster_clean"].tolist()]
        sample_regions = [clean_value(v) for v in g["region_clean"].tolist()]

        sample_subtypes_str = ["NA" if pd.isna(v) else str(v) for v in sample_subtypes]
        sample_regions_str = ["NA" if pd.isna(v) else str(v) for v in sample_regions]

        donor_subtype = consensus_or_discordant(sample_subtypes)
        donor_region = consensus_or_discordant(sample_regions)

        donor_row = {
            "donor_id": donor,
            "n_samples": int(len(g)),
            "donor_subtype_consensus": donor_subtype,
            "donor_region_consensus": donor_region,
            "sample_ids": ";".join(sample_ids),
            "sample_level_subtypes": ";".join(sample_subtypes_str),
            "sample_level_regions": ";".join(sample_regions_str),
        }

        readable_row = {
            "donor_id": donor,
            "n_samples": int(len(g)),
            "donor_subtype_consensus": donor_subtype,
            "donor_region_consensus": donor_region,
            "sample_summary": "; ".join(
                [
                    f"{sid}: subtype={subtype}, region={region}"
                    for sid, subtype, region in zip(
                        sample_ids, sample_subtypes_str, sample_regions_str
                    )
                ]
            ),
        }

        for idx, (sid, subtype, region) in enumerate(
            zip(sample_ids, sample_subtypes_str, sample_regions_str),
            start=1,
        ):
            detail_row = {
                "donor_id": donor,
                "n_samples_for_donor": int(len(g)),
                "sample_number_within_donor": int(idx),
                "sample_id": sid,
                "sample_subtype": subtype,
                "sample_region": region,
                "donor_subtype_consensus": donor_subtype,
                "donor_region_consensus": donor_region,
                "is_subtype_discordant_donor": bool(donor_subtype == "DISCORDANT"),
                "is_region_discordant_donor": bool(donor_region == "DISCORDANT"),
            }

            for var, col in categorical_cols.items():
                detail_row[f"sample_{var}"] = clean_value(g.iloc[idx - 1][col])

            for var, col in continuous_cols.items():
                detail_row[f"sample_{var}"] = extract_numeric(g.iloc[idx - 1][col])

            sample_detail_rows.append(detail_row)

            readable_row[f"sample_{idx}_id"] = sid
            readable_row[f"sample_{idx}_subtype"] = subtype
            readable_row[f"sample_{idx}_region"] = region

        for var, col in categorical_cols.items():
            value = categorical_consensus(g[col])
            donor_row[var] = value
            readable_row[var] = value

        for var, col in continuous_cols.items():
            value = continuous_median(g[col])
            donor_row[var] = value
            readable_row[var] = value

        donor_rows.append(donor_row)
        readable_rows.append(readable_row)

    donor_df = pd.DataFrame(donor_rows)
    readable_df = pd.DataFrame(readable_rows)
    sample_detail_df = pd.DataFrame(sample_detail_rows)

    return donor_df, readable_df, sample_detail_df


def write_detected_columns(
    outdir: Path,
    sample_col: Optional[str],
    donor_col: str,
    cluster_col: str,
    categorical_cols: Dict[str, str],
    continuous_cols: Dict[str, str],
) -> pd.DataFrame:
    rows = [
        {
            "logical_name": "sample_id",
            "detected_column": sample_col,
            "type": "essential",
        },
        {"logical_name": "donor_id", "detected_column": donor_col, "type": "essential"},
        {
            "logical_name": "cluster",
            "detected_column": cluster_col,
            "type": "essential",
        },
    ]

    rows.extend(
        {"logical_name": k, "detected_column": v, "type": "categorical"}
        for k, v in categorical_cols.items()
    )

    rows.extend(
        {"logical_name": k, "detected_column": v, "type": "continuous"}
        for k, v in continuous_cols.items()
    )

    detected_columns = pd.DataFrame(rows)
    detected_columns.to_csv(outdir / "detected_columns_used.csv", index=False)
    return detected_columns


def run_analysis(
    input_path: Path,
    outdir: Path,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> None:
    """Main analysis runner."""
    input_path = Path(input_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    sample_col = find_column(
        df,
        "sample_id",
        ["sample_id", "sample", "sampleid"],
    )

    donor_col = find_column(
        df,
        "donor_id",
        ["patient_id", "donor_id", "individual_id", "participant_id", "subject_id"],
    )

    cluster_col = find_column(
        df,
        "cluster",
        ["cluster", "k7_cluster", "subtype", "cluster_label"],
    )

    if donor_col is None:
        raise ValueError(
            "Could not detect donor column. Add donor_id to COLUMN_OVERRIDES."
        )
    if cluster_col is None:
        raise ValueError(
            "Could not detect cluster column. Add cluster to COLUMN_OVERRIDES."
        )

    categorical_cols = {}
    continuous_cols = {}

    for var, candidates in CATEGORICAL_VARIABLES.items():
        col = find_column(df, var, candidates)
        if col is not None:
            categorical_cols[var] = col

    for var, candidates in CONTINUOUS_VARIABLES.items():
        col = find_column(df, var, candidates)
        if col is not None:
            continuous_cols[var] = col

    detected_columns = write_detected_columns(
        outdir=outdir,
        sample_col=sample_col,
        donor_col=donor_col,
        cluster_col=cluster_col,
        categorical_cols=categorical_cols,
        continuous_cols=continuous_cols,
    )

    print("\nUsing input file:")
    print(input_path)

    print("\nDetected columns:")
    print(detected_columns.to_string(index=False))

    donor_df, readable_df, sample_detail_df = make_donor_tables(
        df=df,
        sample_col=sample_col,
        donor_col=donor_col,
        cluster_col=cluster_col,
        categorical_cols=categorical_cols,
        continuous_cols=continuous_cols,
    )

    donor_df.to_csv(outdir / "donor_level_consensus_table.csv", index=False)
    readable_df.to_csv(outdir / "donor_categorization_readable.csv", index=False)
    sample_detail_df.to_csv(outdir / "donor_sample_assignment_detail.csv", index=False)

    repeated_df = donor_df[donor_df["n_samples"] > 1].copy()

    overview = pd.DataFrame(
        [
            {
                "n_samples_total": int(len(df)),
                "n_unique_donors": int(len(donor_df)),
                "n_donors_one_sample": int((donor_df["n_samples"] == 1).sum()),
                "n_donors_multiple_samples": int((donor_df["n_samples"] > 1).sum()),
                "n_samples_from_multiple_sample_donors": int(
                    repeated_df["n_samples"].sum()
                ),
                "n_subtype_discordant_donors_all": int(
                    (donor_df["donor_subtype_consensus"] == "DISCORDANT").sum()
                ),
                "n_region_discordant_donors_all": int(
                    (donor_df["donor_region_consensus"] == "DISCORDANT").sum()
                ),
                "n_subtype_discordant_donors_repeated_only": int(
                    (repeated_df["donor_subtype_consensus"] == "DISCORDANT").sum()
                ),
                "n_region_discordant_donors_repeated_only": int(
                    (repeated_df["donor_region_consensus"] == "DISCORDANT").sum()
                ),
            }
        ]
    )
    overview.to_csv(outdir / "donor_consensus_overview.csv", index=False)

    subtype_counts = (
        donor_df["donor_subtype_consensus"]
        .value_counts(dropna=False)
        .rename_axis("donor_subtype_consensus")
        .reset_index(name="n_donors")
    )
    subtype_counts.to_csv(outdir / "donor_subtype_consensus_counts.csv", index=False)

    region_counts = (
        donor_df["donor_region_consensus"]
        .value_counts(dropna=False)
        .rename_axis("donor_region_consensus")
        .reset_index(name="n_donors")
    )
    region_counts.to_csv(outdir / "donor_region_consensus_counts.csv", index=False)

    combined_counts = pd.concat(
        [
            subtype_counts.rename(columns={"donor_subtype_consensus": "label"}).assign(
                label_set="donor_subtype_consensus"
            ),
            region_counts.rename(columns={"donor_region_consensus": "label"}).assign(
                label_set="donor_region_consensus"
            ),
        ],
        ignore_index=True,
    )
    combined_counts = combined_counts[["label_set", "label", "n_donors"]]
    combined_counts.to_csv(
        outdir / "donor_consensus_assignment_counts.csv", index=False
    )

    analysis_groups = {
        "subtype_consensus_only": donor_df[
            donor_df["donor_subtype_consensus"].notna()
            & (donor_df["donor_subtype_consensus"] != "DISCORDANT")
        ].copy(),
        "subtype_with_discordant": donor_df[
            donor_df["donor_subtype_consensus"].notna()
        ].copy(),
        "region_consensus_only": donor_df[
            donor_df["donor_region_consensus"].notna()
            & (donor_df["donor_region_consensus"] != "DISCORDANT")
        ].copy(),
        "region_with_discordant": donor_df[
            donor_df["donor_region_consensus"].notna()
        ].copy(),
    }

    group_col_by_analysis = {
        "subtype_consensus_only": "donor_subtype_consensus",
        "subtype_with_discordant": "donor_subtype_consensus",
        "region_consensus_only": "donor_region_consensus",
        "region_with_discordant": "donor_region_consensus",
    }

    results = []

    for analysis_name, analysis_df in analysis_groups.items():
        group_col = group_col_by_analysis[analysis_name]

        for var in categorical_cols.keys():
            result = test_categorical(
                df=analysis_df,
                group_col=group_col,
                var_col=var,
                var_name=var,
                analysis_name=analysis_name,
                outdir=outdir,
                n_permutations=n_permutations,
                random_seed=random_seed,
            )
            if result is not None:
                results.append(result)

        for var in continuous_cols.keys():
            result = test_continuous(
                df=analysis_df,
                group_col=group_col,
                var_col=var,
                var_name=var,
                analysis_name=analysis_name,
                outdir=outdir,
            )
            if result is not None:
                results.append(result)

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df["p_fdr_bh_all_tests"] = benjamini_hochberg(
            results_df["p_value_used"].to_numpy()
        )
        results_df = results_df.sort_values(["analysis", "p_value_used"]).reset_index(
            drop=True
        )

    results_df.to_csv(outdir / "donor_level_association_results.csv", index=False)

    print("\nDone. Outputs written to:")
    print(outdir)

    print("\nMain files created:")
    print("1. detected_columns_used.csv")
    print("2. donor_level_consensus_table.csv")
    print("3. donor_categorization_readable.csv")
    print("4. donor_sample_assignment_detail.csv")
    print("5. donor_consensus_overview.csv")
    print("6. donor_consensus_assignment_counts.csv")
    print("7. donor_level_association_results.csv")
    print("8. crosstab_*.csv and continuous_summary_*.csv files")

    print("\nDonor consensus overview:")
    print(overview.to_string(index=False))

    print("\nDonor subtype consensus counts:")
    print(subtype_counts.to_string(index=False))

    print("\nDonor region consensus counts:")
    print(region_counts.to_string(index=False))

    if not results_df.empty:
        print("\nTop donor-level association results:")
        display_cols = [
            "analysis",
            "group",
            "variable",
            "variable_type",
            "n",
            "test",
            "p_value_used",
            "p_fdr_bh_all_tests",
        ]
        print(results_df[display_cols].head(40).to_string(index=False))
    else:
        print("\nNo association tests were run.")
        print(
            "Check detected_columns_used.csv. If needed, add exact column names to COLUMN_OVERRIDES."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run donor-aware consensus sensitivity analysis."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input metadata/cluster CSV. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Output directory. Default: {DEFAULT_OUTDIR}",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=DEFAULT_N_PERMUTATIONS,
        help="Number of permutations for sparse categorical tables. Default: 10000",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed for permutation tests. Default: 7",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_analysis(
        input_path=args.input,
        outdir=args.outdir,
        n_permutations=args.n_permutations,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
