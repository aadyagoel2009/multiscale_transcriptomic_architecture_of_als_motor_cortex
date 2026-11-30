#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu, kruskal
from statsmodels.stats.multitest import multipletests

try:
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test

    HAS_LIFELINES = True
except Exception:
    HAS_LIFELINES = False


# PATHS

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results_motor_cortex"

METADATA_FILE = (
    RESULTS_ROOT
    / "metadata_covariate_analysis_clinical_nonregion"
    / "metadata_joined_to_k7_clusters.csv"
)

OUTPUT_DIR = RESULTS_ROOT / "continuous_landscape_clinical_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PCA_CANDIDATES = [
    RESULTS_ROOT
    / "metadata_covariate_analysis_clinical"
    / "recomputed_unadjusted_gsva_pca_coordinates.csv",
    RESULTS_ROOT
    / "metadata_covariate_analysis_clinical_nonregion"
    / "recomputed_unadjusted_gsva_pca_coordinates.csv",
    RESULTS_ROOT
    / "technical_covariate_sensitivity"
    / "recomputed_unadjusted_gsva_pca_coordinates.csv",
    RESULTS_ROOT / "cluster_hierarchy_analysis" / "sample_pca_coordinates.csv",
    RESULTS_ROOT / "pca_cluster_plots" / "pca_coordinates.csv",
]

MIXING_CANDIDATES = [
    RESULTS_ROOT / "cluster_neighborhood_mixing" / "sample_neighbor_mixing.csv",
    RESULTS_ROOT / "cluster_neighborhood_mixing" / "pca_mixing_scores.csv",
]

N_PCS_TO_USE = 50
MIN_N_CONTINUOUS = 20
MIN_N_CATEGORICAL = 20
MIN_CATEGORY_N = 3
MIN_N_COX = 40
MIN_N_LOGRANK_GROUP = 10


# LABELS

CLUSTER_LABELS = {
    "C1": "C1 inflammatory/lipid",
    "C2": "C2 RNA/translation",
    "C3": "C3 damage/stress",
    "C4": "C4 glial/remodeling",
    "C5": "C5 transporter/lysosomal",
    "C6": "C6 mitochondrial/metabolic",
    "C7": "C7 neuronal/synaptic",
}

FEATURE_LABEL_OVERRIDES = {
    "pca_upper_lower_axis": "Upper-lower landscape axis",
    "pca_c2_axis": "C2 separation axis",
    "pca_distance_to_c7": "Distance to C7",
    "pca_c7_affinity": "C7 affinity",
    "pca_c6_to_c7_axis": "C6-to-C7 axis",
    "pca_c5_to_c7_axis": "C5-to-C7 axis",
    "pca_lower_branch_position": "Lower-branch C7 position",
    "mixing_neighbor_frac_cluster_1": "C1 neighbor fraction",
    "mixing_neighbor_frac_cluster_2": "C2 neighbor fraction",
    "mixing_neighbor_frac_cluster_3": "C3 neighbor fraction",
    "mixing_neighbor_frac_cluster_4": "C4 neighbor fraction",
    "mixing_neighbor_frac_cluster_5": "C5 neighbor fraction",
    "mixing_neighbor_frac_cluster_6": "C6 neighbor fraction",
    "mixing_neighbor_frac_cluster_7": "C7 neighbor fraction",
}

CLINICAL_LABELS = {
    "age_at_symptom_onset": "Age at symptom onset",
    "age_at_death": "Age at death",
    "disease_duration_months": "Disease duration",
    "family_history": "ALS/FTD family history",
    "site_of_motor_onset": "Site of motor onset",
    "reported_genomic_mutations": "Reported genomic mutations",
    "c9orf72_status": "C9orf72 repeat expansion",
    "sex": "Sex",
    "mnd_with_ftd": "MND with FTD",
    "mnd_with_dementia": "MND with dementia",
}

CONTINUOUS_CLINICAL = [
    "age_at_symptom_onset",
    "age_at_death",
    "disease_duration_months",
]

CATEGORICAL_CLINICAL = [
    "family_history",
    "site_of_motor_onset",
    "reported_genomic_mutations",
    "c9orf72_status",
    "sex",
    "mnd_with_ftd",
    "mnd_with_dementia",
]


# BASIC HELPERS


def clean_prefix(text: str) -> str:
    text = str(text)
    text = re.sub(r"^section33_", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^section_?3_?3_", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^sec33_", "", text, flags=re.IGNORECASE)
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_feature_label(feature: str) -> str:
    feature = re.sub(r"^section33_", "", str(feature), flags=re.IGNORECASE)
    feature = re.sub(r"^section_?3_?3_", "", feature, flags=re.IGNORECASE)
    feature = re.sub(r"^sec33_", "", feature, flags=re.IGNORECASE)

    if feature in FEATURE_LABEL_OVERRIDES:
        return FEATURE_LABEL_OVERRIDES[feature]

    match = re.match(r"landscape_PC(\d+)$", feature)
    if match:
        return "Landscape PC" + match.group(1)

    return clean_prefix(feature)


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def bh_fdr(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)

    mask = p.notna()
    if mask.sum() > 0:
        out.loc[mask] = multipletests(p.loc[mask].values, method="fdr_bh")[1]

    return out


def signed_neglog10(value: float, sign_value: float) -> float:
    if pd.isna(value):
        return np.nan

    value = max(float(value), 1e-300)
    score = -math.log10(value)

    if sign_value < 0:
        return -score

    return score


def make_sample_id(value) -> str:
    return str(value).strip()


def set_sample_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    sample_cols = [
        "sample_id",
        "SampleID",
        "sample",
        "sampleID",
        "Sample_ID",
        "sample_name",
        "Sample",
        "data_file_id",
    ]

    for col in sample_cols:
        if col in df.columns:
            df[col] = df[col].map(make_sample_id)
            df = df.set_index(col, drop=True)
            df.index.name = "sample_id"
            return df

    first_col = df.columns[0]
    first_values = df[first_col].astype(str)

    if first_values.str.contains(r"\|").mean() > 0.25:
        df[first_col] = df[first_col].map(make_sample_id)
        df = df.set_index(first_col, drop=True)
        df.index.name = "sample_id"
        return df

    df.index = df.index.map(make_sample_id)
    df.index.name = "sample_id"
    return df


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))

    return pd.read_csv(path)


def find_existing_file(candidates: List[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find " + label + ". Tried:\n" + "\n".join(str(x) for x in candidates)
    )


def find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_to_original = {c.lower(): c for c in df.columns}

    for cand in candidates:
        if cand in df.columns:
            return cand

        if cand.lower() in lower_to_original:
            return lower_to_original[cand.lower()]

    return None


def normalize_cluster(value) -> Optional[str]:
    if pd.isna(value):
        return None

    text = str(value).strip()

    match = re.search(r"C\s*([1-7])", text, flags=re.IGNORECASE)
    if match:
        return "C" + match.group(1)

    match = re.search(r"cluster\s*([1-7])", text, flags=re.IGNORECASE)
    if match:
        return "C" + match.group(1)

    if text in [str(i) for i in range(1, 8)]:
        return "C" + text

    try:
        number = int(float(text))
        if 1 <= number <= 7:
            return "C" + str(number)
    except Exception:
        pass

    return None


def clean_missing(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip()

    if text == "":
        return np.nan

    missing_values = {
        "na",
        "n/a",
        "nan",
        "none",
        "unknown",
        "not known",
        "not available",
        "not applicable",
        "missing",
        "null",
        "not reported",
        "not specified",
        "unspecified",
        "no data",
    }

    if text.lower() in missing_values:
        return np.nan

    return text


def clean_yes_no(value):
    value = clean_missing(value)
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()

    if text in {"yes", "y", "true", "positive", "present"}:
        return "Yes"

    if text in {"no", "n", "false", "negative", "absent"}:
        return "No"

    if "positive" in text:
        return "Yes"

    if "negative" in text:
        return "No"

    return np.nan


def clean_sex(value):
    value = clean_missing(value)
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()

    if text in {"male", "m"}:
        return "Male"

    if text in {"female", "f"}:
        return "Female"

    return np.nan


def clean_site_of_onset(value):
    value = clean_missing(value)
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()

    if "lower extremity" in text or "lower limb" in text:
        return "Lower extremity"

    if "bulbar" in text:
        return "Bulbar"

    if "axial" in text:
        return "Axial"

    if "limb" in text:
        return "Limb"

    if "spinal" in text:
        return "Limb"

    return "Other/rare"


def clean_c9_status(value):
    value = clean_missing(value)
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()

    if "positive" in text or text in {"yes", "y", "expanded", "expansion"}:
        return "Yes"

    if "negative" in text or text in {"no", "n", "not expanded"}:
        return "No"

    return np.nan


def clean_reported_mutation(value):
    value = clean_missing(value)
    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    low = text.lower()

    if "negative for c9orf72" in low:
        return "Negative for C9ORF72 Repeat Expansion"

    if "positive for c9orf72" in low:
        return "Positive for C9ORF72 Repeat Expansion"

    if "c9orf72" in low and "negative" not in low:
        return "Positive for C9ORF72 Repeat Expansion"

    return "Other/rare"


# LOAD AND CLEAN METADATA


def load_metadata() -> pd.DataFrame:
    meta = read_csv_required(METADATA_FILE)
    meta = set_sample_index(meta)

    cluster_col = find_column(
        meta,
        [
            "cluster",
            "cluster_id",
            "k7_cluster",
            "consensus_cluster",
            "subtype",
            "cluster_label",
            "final_cluster",
            "k7_label",
        ],
    )

    if cluster_col is None:
        raise ValueError(
            "Could not find cluster column in metadata file. "
            "Expected something like cluster, cluster_id, subtype, or k7_cluster."
        )

    cleaned = pd.DataFrame(index=meta.index)
    cleaned["cluster"] = meta[cluster_col].map(normalize_cluster)
    cleaned = cleaned[
        cleaned["cluster"].isin(["C1", "C2", "C3", "C4", "C5", "C6", "C7"])
    ].copy()

    column_map = {
        "disease_duration_months": [
            "clinical__disease_duration_in_months",
            "disease_duration_months",
            "disease_duration",
            "Disease duration",
        ],
        "age_at_symptom_onset": [
            "clinical__age_at_symptom_onset",
            "age_at_symptom_onset",
            "age_onset",
        ],
        "age_at_death": [
            "clinical__age_at_death",
            "age_at_death",
            "age_death",
        ],
        "sex": [
            "clinical__sex",
            "sex",
            "Sex",
        ],
        "site_of_motor_onset": [
            "clinical__site_of_motor_onset",
            "site_of_motor_onset",
            "site_of_onset",
        ],
        "c9orf72_status": [
            "clinical__c9orf72_repeat_expansion",
            "c9orf72_status",
            "C9orf72 repeat expansion",
        ],
        "family_history": [
            "clinical__family_history_of_als_ftd",
            "family_history",
            "ALS/FTD family history",
        ],
        "reported_genomic_mutations": [
            "clinical__reported_genomic_mutations",
            "reported_genomic_mutations",
            "reported_mutations",
        ],
        "mnd_with_dementia": [
            "clinical__mnd_with_dementia",
            "mnd_with_dementia",
            "MND with dementia",
        ],
        "mnd_with_ftd": [
            "clinical__mnd_with_ftd",
            "mnd_with_ftd",
            "MND with FTD",
        ],
    }

    for out_col, candidates in column_map.items():
        raw_col = find_column(meta, candidates)
        if raw_col is not None:
            cleaned[out_col] = meta.loc[cleaned.index, raw_col]
        else:
            cleaned[out_col] = np.nan

    for col in CONTINUOUS_CLINICAL:
        cleaned[col] = safe_numeric(cleaned[col])
        cleaned.loc[cleaned[col] <= 0, col] = np.nan

    cleaned["sex"] = cleaned["sex"].map(clean_sex)
    cleaned["site_of_motor_onset"] = cleaned["site_of_motor_onset"].map(
        clean_site_of_onset
    )
    cleaned["c9orf72_status"] = cleaned["c9orf72_status"].map(clean_c9_status)
    cleaned["family_history"] = cleaned["family_history"].map(clean_yes_no)
    cleaned["reported_genomic_mutations"] = cleaned["reported_genomic_mutations"].map(
        clean_reported_mutation
    )
    cleaned["mnd_with_dementia"] = cleaned["mnd_with_dementia"].map(clean_yes_no)
    cleaned["mnd_with_ftd"] = cleaned["mnd_with_ftd"].map(clean_yes_no)

    return cleaned


# LOAD SECTION 3.3 LANDSCAPE FEATURES


def load_pca_features(
    meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, str], Path]:
    pca_path = find_existing_file(PCA_CANDIDATES, "PCA coordinate file")
    pca = read_csv_required(pca_path)
    pca = set_sample_index(pca)

    pc_cols_raw = []
    for col in pca.columns:
        if re.match(r"^PC\d+$", str(col), flags=re.IGNORECASE):
            pc_cols_raw.append(col)

    if len(pc_cols_raw) == 0:
        raise ValueError(
            "No PCA columns like PC1, PC2, ... were found in " + str(pca_path)
        )

    def pc_number(col):
        return int(re.search(r"(\d+)", str(col)).group(1))

    pc_cols_raw = sorted(pc_cols_raw, key=pc_number)[:N_PCS_TO_USE]

    features = pd.DataFrame(index=pca.index)
    feature_labels = {}
    feature_classes = {}

    for raw_col in pc_cols_raw:
        number = pc_number(raw_col)
        out_col = "landscape_PC" + str(number)
        features[out_col] = safe_numeric(pca[raw_col])
        feature_labels[out_col] = clean_feature_label(out_col)
        feature_classes[out_col] = "PCA coordinate"

    common = features.index.intersection(meta.index)
    features = features.loc[common].copy()

    return features, feature_labels, feature_classes, pca_path


def add_axis_feature(
    features: pd.DataFrame,
    meta: pd.DataFrame,
    feature_name: str,
    group_a: List[str],
    group_b: List[str],
    pc_cols: List[str],
    label: str,
    feature_labels: Dict[str, str],
    feature_classes: Dict[str, str],
) -> None:
    common = features.index.intersection(meta.index)
    data = features.loc[common, pc_cols].copy()
    clusters = meta.loc[common, "cluster"]

    a_idx = clusters.isin(group_a)
    b_idx = clusters.isin(group_b)

    if a_idx.sum() < 2 or b_idx.sum() < 2:
        return

    a_centroid = data.loc[a_idx].mean(axis=0).values.astype(float)
    b_centroid = data.loc[b_idx].mean(axis=0).values.astype(float)

    vector = b_centroid - a_centroid
    norm = np.linalg.norm(vector)

    if norm == 0 or not np.isfinite(norm):
        return

    unit = vector / norm
    projected = (data.values - a_centroid).dot(unit)

    features.loc[common, feature_name] = projected
    feature_labels[feature_name] = label
    feature_classes[feature_name] = "PCA landscape axis"


def add_distance_feature(
    features: pd.DataFrame,
    meta: pd.DataFrame,
    feature_name: str,
    target_clusters: List[str],
    pc_cols: List[str],
    label: str,
    feature_class: str,
    feature_labels: Dict[str, str],
    feature_classes: Dict[str, str],
    negative_distance: bool = False,
) -> None:
    common = features.index.intersection(meta.index)
    data = features.loc[common, pc_cols].copy()
    clusters = meta.loc[common, "cluster"]

    target_idx = clusters.isin(target_clusters)

    if target_idx.sum() < 2:
        return

    centroid = data.loc[target_idx].mean(axis=0).values.astype(float)
    distance = np.linalg.norm(data.values - centroid, axis=1)

    if negative_distance:
        values = -distance
    else:
        values = distance

    features.loc[common, feature_name] = values
    feature_labels[feature_name] = label
    feature_classes[feature_name] = feature_class


def add_lower_branch_position(
    features: pd.DataFrame,
    meta: pd.DataFrame,
    pc_cols: List[str],
    feature_labels: Dict[str, str],
    feature_classes: Dict[str, str],
) -> None:
    common = features.index.intersection(meta.index)
    data = features.loc[common, pc_cols].copy()
    clusters = meta.loc[common, "cluster"]

    required = ["C5", "C6", "C7"]
    centroids = {}

    for clust in required:
        idx = clusters == clust
        if idx.sum() < 2:
            return
        centroids[clust] = data.loc[idx].mean(axis=0).values.astype(float)

    x = data.values
    dist_c5 = np.linalg.norm(x - centroids["C5"], axis=1)
    dist_c6 = np.linalg.norm(x - centroids["C6"], axis=1)
    dist_c7 = np.linalg.norm(x - centroids["C7"], axis=1)

    nearest_c5_c6 = np.minimum(dist_c5, dist_c6)
    values = nearest_c5_c6 - dist_c7

    feature_name = "pca_lower_branch_position"
    features.loc[common, feature_name] = values
    feature_labels[feature_name] = "Lower-branch C7 position"
    feature_classes[feature_name] = "Lower-neighborhood geometry"


def add_derived_landscape_features(
    features: pd.DataFrame,
    meta: pd.DataFrame,
    feature_labels: Dict[str, str],
    feature_classes: Dict[str, str],
) -> pd.DataFrame:
    pc_cols = [col for col in features.columns if re.match(r"^landscape_PC\d+$", col)]

    pc_cols = sorted(
        pc_cols,
        key=lambda x: int(re.search(r"(\d+)", x).group(1)),
    )

    pc_cols = pc_cols[:N_PCS_TO_USE]

    add_axis_feature(
        features,
        meta,
        "pca_upper_lower_axis",
        ["C1", "C3"],
        ["C4", "C5", "C6", "C7"],
        pc_cols,
        "Upper-lower landscape axis",
        feature_labels,
        feature_classes,
    )

    add_axis_feature(
        features,
        meta,
        "pca_c2_axis",
        ["C1", "C3", "C4", "C5", "C6", "C7"],
        ["C2"],
        pc_cols,
        "C2 separation axis",
        feature_labels,
        feature_classes,
    )

    add_distance_feature(
        features,
        meta,
        "pca_distance_to_c7",
        ["C7"],
        pc_cols,
        "Distance to C7",
        "Lower-neighborhood geometry",
        feature_labels,
        feature_classes,
        negative_distance=False,
    )

    add_distance_feature(
        features,
        meta,
        "pca_c7_affinity",
        ["C7"],
        pc_cols,
        "C7 affinity",
        "Lower-neighborhood geometry",
        feature_labels,
        feature_classes,
        negative_distance=True,
    )

    add_axis_feature(
        features,
        meta,
        "pca_c6_to_c7_axis",
        ["C6"],
        ["C7"],
        pc_cols,
        "C6-to-C7 axis",
        feature_labels,
        feature_classes,
    )

    add_axis_feature(
        features,
        meta,
        "pca_c5_to_c7_axis",
        ["C5"],
        ["C7"],
        pc_cols,
        "C5-to-C7 axis",
        feature_labels,
        feature_classes,
    )

    add_lower_branch_position(
        features,
        meta,
        pc_cols,
        feature_labels,
        feature_classes,
    )

    return features


def load_mixing_features(
    meta: pd.DataFrame,
    feature_labels: Dict[str, str],
    feature_classes: Dict[str, str],
) -> Tuple[pd.DataFrame, Optional[Path]]:
    try:
        mixing_path = find_existing_file(MIXING_CANDIDATES, "neighborhood-mixing file")
    except FileNotFoundError:
        return pd.DataFrame(index=meta.index), None

    mixing = read_csv_required(mixing_path)
    mixing = set_sample_index(mixing)

    out = pd.DataFrame(index=mixing.index)

    for col in mixing.columns:
        text = str(col)

        match = re.match(r"^neighbor_frac_cluster_([1-7])$", text)
        if match:
            k = match.group(1)
            out_col = "mixing_neighbor_frac_cluster_" + k
            out[out_col] = safe_numeric(mixing[col])
            feature_labels[out_col] = "C" + k + " neighbor fraction"
            feature_classes[out_col] = "Neighborhood mixing"

        match = re.match(r"^mixing_neighbor_frac_cluster_([1-7])$", text)
        if match:
            k = match.group(1)
            out_col = "mixing_neighbor_frac_cluster_" + k
            out[out_col] = safe_numeric(mixing[col])
            feature_labels[out_col] = "C" + k + " neighbor fraction"
            feature_classes[out_col] = "Neighborhood mixing"

    common = out.index.intersection(meta.index)
    out = out.loc[common].copy()

    return out, mixing_path


def build_landscape_features(
    meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Path, Optional[Path]]:
    pca_features, feature_labels, feature_classes, pca_path = load_pca_features(meta)

    pca_features = add_derived_landscape_features(
        pca_features,
        meta,
        feature_labels,
        feature_classes,
    )

    mixing_features, mixing_path = load_mixing_features(
        meta,
        feature_labels,
        feature_classes,
    )

    all_features = pca_features.join(mixing_features, how="outer")
    all_features = all_features.loc[all_features.index.intersection(meta.index)].copy()

    definitions = []
    for feature in all_features.columns:
        definitions.append(
            {
                "feature": feature,
                "feature_label": clean_feature_label(
                    feature_labels.get(feature, feature)
                ),
                "feature_class": feature_classes.get(feature, "Unknown"),
                "interpretation": feature_interpretation(feature),
            }
        )

    definitions_df = pd.DataFrame(definitions)

    return all_features, definitions_df, pca_path, mixing_path


def feature_interpretation(feature: str) -> str:
    if feature.startswith("landscape_PC"):
        return "Continuous position along a pathway-landscape PCA coordinate."

    if feature == "pca_upper_lower_axis":
        return (
            "Higher values indicate more lower neuronal/metabolic/remodeling-like "
            "position; lower values indicate more upper inflammatory/damage-like position."
        )

    if feature == "pca_c2_axis":
        return "Higher values indicate more C2 RNA/translation-like landscape position."

    if feature == "pca_distance_to_c7":
        return "Lower values indicate closer position to the C7 neuronal/synaptic connector region."

    if feature == "pca_c7_affinity":
        return "Higher values indicate closer position to the C7 neuronal/synaptic connector region."

    if feature == "pca_c6_to_c7_axis":
        return "Higher values indicate more C7-like position relative to C6."

    if feature == "pca_c5_to_c7_axis":
        return "Higher values indicate more C7-like position relative to C5."

    if feature == "pca_lower_branch_position":
        return "Higher values indicate relatively closer position to C7 than to C5/C6 within the lower neighborhood."

    if feature.startswith("mixing_neighbor_frac_cluster_"):
        return "Fraction of local nearest neighbors belonging to the indicated subtype."

    return ""


# ASSOCIATION TESTS


def test_continuous_associations(
    merged: pd.DataFrame,
    definitions: pd.DataFrame,
) -> pd.DataFrame:
    feature_to_label = dict(zip(definitions["feature"], definitions["feature_label"]))
    feature_to_class = dict(zip(definitions["feature"], definitions["feature_class"]))

    rows = []
    feature_cols = definitions["feature"].tolist()

    for feature in feature_cols:
        if feature not in merged.columns:
            continue

        for variable in CONTINUOUS_CLINICAL:
            if variable not in merged.columns:
                continue

            sub = merged[[feature, variable]].dropna()

            if len(sub) < MIN_N_CONTINUOUS:
                continue

            x = safe_numeric(sub[feature])
            y = safe_numeric(sub[variable])
            valid = x.notna() & y.notna()

            if valid.sum() < MIN_N_CONTINUOUS:
                continue

            if x.loc[valid].nunique() < 3 or y.loc[valid].nunique() < 3:
                continue

            rho, p_value = spearmanr(x.loc[valid], y.loc[valid])

            if pd.isna(p_value):
                continue

            rows.append(
                {
                    "association_type": "continuous_clinical",
                    "feature": feature,
                    "feature_label": clean_feature_label(
                        feature_to_label.get(feature, feature)
                    ),
                    "feature_class": feature_to_class.get(feature, "Unknown"),
                    "clinical_variable": variable,
                    "friendly_variable": CLINICAL_LABELS.get(variable, variable),
                    "test": "Spearman correlation",
                    "n": int(valid.sum()),
                    "effect": float(rho),
                    "effect_name": "Spearman rho",
                    "p_value": float(p_value),
                    "display_score": signed_neglog10(p_value, rho),
                }
            )

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["fdr_global"] = bh_fdr(out["p_value"])

    out["fdr_within_feature_class"] = np.nan
    for cls, idx in out.groupby("feature_class").groups.items():
        out.loc[idx, "fdr_within_feature_class"] = bh_fdr(out.loc[idx, "p_value"])

    out["significant_global_fdr_0_05"] = out["fdr_global"] < 0.05
    out["significant_class_fdr_0_05"] = out["fdr_within_feature_class"] < 0.05

    out["display_score_fdr_global"] = [
        signed_neglog10(fdr, effect)
        for fdr, effect in zip(out["fdr_global"], out["effect"])
    ]

    out["display_score_fdr_class"] = [
        signed_neglog10(fdr, effect)
        for fdr, effect in zip(out["fdr_within_feature_class"], out["effect"])
    ]

    out = out.sort_values(
        ["fdr_global", "p_value"],
        ascending=[True, True],
    ).reset_index(drop=True)

    return out


def categorical_effect_and_test(
    values: pd.Series, groups: pd.Series
) -> Optional[Dict[str, object]]:
    df = pd.DataFrame(
        {
            "value": safe_numeric(values),
            "group": groups.map(clean_missing),
        }
    ).dropna()

    if len(df) < MIN_N_CATEGORICAL:
        return None

    counts = df["group"].value_counts()
    keep = counts[counts >= MIN_CATEGORY_N].index.tolist()
    df = df[df["group"].isin(keep)].copy()

    if len(df) < MIN_N_CATEGORICAL:
        return None

    categories = sorted(df["group"].unique().tolist())

    if len(categories) < 2:
        return None

    if len(categories) == 2:
        group_a, group_b = categories[0], categories[1]

        if set(categories) == {"No", "Yes"}:
            group_a, group_b = "No", "Yes"

        if set(categories) == {"Female", "Male"}:
            group_a, group_b = "Female", "Male"

        a = df.loc[df["group"] == group_a, "value"]
        b = df.loc[df["group"] == group_b, "value"]

        if len(a) < MIN_CATEGORY_N or len(b) < MIN_CATEGORY_N:
            return None

        stat, p_value = mannwhitneyu(a, b, alternative="two-sided")
        effect = float(np.nanmedian(b) - np.nanmedian(a))
        effect_name = "median(" + str(group_b) + ") - median(" + str(group_a) + ")"
        test = "Mann-Whitney U"

    else:
        arrays = [
            df.loc[df["group"] == category, "value"].values for category in categories
        ]

        if any(len(arr) < MIN_CATEGORY_N for arr in arrays):
            return None

        stat, p_value = kruskal(*arrays)
        medians = df.groupby("group")["value"].median()
        effect = float(medians.max() - medians.min())
        effect_name = "max median - min median"
        test = "Kruskal-Wallis"

    if pd.isna(p_value):
        return None

    return {
        "test": test,
        "n": int(len(df)),
        "n_categories": int(len(categories)),
        "categories": "; ".join(str(x) for x in categories),
        "statistic": float(stat),
        "effect": effect,
        "effect_name": effect_name,
        "p_value": float(p_value),
        "display_score": signed_neglog10(float(p_value), effect),
    }


def test_categorical_associations(
    merged: pd.DataFrame,
    definitions: pd.DataFrame,
) -> pd.DataFrame:
    feature_to_label = dict(zip(definitions["feature"], definitions["feature_label"]))
    feature_to_class = dict(zip(definitions["feature"], definitions["feature_class"]))

    rows = []
    feature_cols = definitions["feature"].tolist()

    for feature in feature_cols:
        if feature not in merged.columns:
            continue

        for variable in CATEGORICAL_CLINICAL:
            if variable not in merged.columns:
                continue

            result = categorical_effect_and_test(
                merged[feature],
                merged[variable],
            )

            if result is None:
                continue

            row = {
                "association_type": "categorical_clinical",
                "feature": feature,
                "feature_label": clean_feature_label(
                    feature_to_label.get(feature, feature)
                ),
                "feature_class": feature_to_class.get(feature, "Unknown"),
                "clinical_variable": variable,
                "friendly_variable": CLINICAL_LABELS.get(variable, variable),
            }

            row.update(result)
            rows.append(row)

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["fdr_global"] = bh_fdr(out["p_value"])

    out["fdr_within_feature_class"] = np.nan
    for cls, idx in out.groupby("feature_class").groups.items():
        out.loc[idx, "fdr_within_feature_class"] = bh_fdr(out.loc[idx, "p_value"])

    out["significant_global_fdr_0_05"] = out["fdr_global"] < 0.05
    out["significant_class_fdr_0_05"] = out["fdr_within_feature_class"] < 0.05

    out["display_score_fdr_global"] = [
        signed_neglog10(fdr, effect)
        for fdr, effect in zip(out["fdr_global"], out["effect"])
    ]

    out["display_score_fdr_class"] = [
        signed_neglog10(fdr, effect)
        for fdr, effect in zip(out["fdr_within_feature_class"], out["effect"])
    ]

    out = out.sort_values(
        ["fdr_global", "p_value"],
        ascending=[True, True],
    ).reset_index(drop=True)

    return out


def zscore(series: pd.Series) -> pd.Series:
    x = safe_numeric(series)
    sd = x.std(skipna=True)

    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index)

    return (x - x.mean(skipna=True)) / sd


def run_cox_models(
    merged: pd.DataFrame,
    definitions: pd.DataFrame,
) -> pd.DataFrame:
    if not HAS_LIFELINES:
        return pd.DataFrame()

    if "disease_duration_months" not in merged.columns:
        return pd.DataFrame()

    feature_to_label = dict(zip(definitions["feature"], definitions["feature_label"]))
    feature_to_class = dict(zip(definitions["feature"], definitions["feature_class"]))

    rows = []

    for feature in definitions["feature"].tolist():
        if feature not in merged.columns:
            continue

        base = pd.DataFrame(
            {
                "duration": safe_numeric(merged["disease_duration_months"]),
                "feature_z": zscore(merged[feature]),
                "event": 1,
            },
            index=merged.index,
        ).dropna()

        if len(base) >= MIN_N_COX and base["feature_z"].nunique() >= 3:
            row = fit_single_cox(
                base,
                feature,
                feature_to_label.get(feature, feature),
                feature_to_class.get(feature, "Unknown"),
                "unadjusted",
            )

            if row is not None:
                rows.append(row)

        if "age_at_symptom_onset" in merged.columns and "sex" in merged.columns:
            adj = pd.DataFrame(
                {
                    "duration": safe_numeric(merged["disease_duration_months"]),
                    "feature_z": zscore(merged[feature]),
                    "age_onset_z": zscore(merged["age_at_symptom_onset"]),
                    "male": (merged["sex"] == "Male").astype(float),
                    "event": 1,
                },
                index=merged.index,
            ).dropna()

            if (
                len(adj) >= MIN_N_COX
                and adj["feature_z"].nunique() >= 3
                and adj["male"].nunique() >= 2
            ):
                row = fit_single_cox(
                    adj,
                    feature,
                    feature_to_label.get(feature, feature),
                    feature_to_class.get(feature, "Unknown"),
                    "age_sex_adjusted",
                )

                if row is not None:
                    rows.append(row)

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["fdr_global"] = bh_fdr(out["p_value"])

    out["fdr_within_feature_class"] = np.nan
    for cls, idx in out.groupby("feature_class").groups.items():
        out.loc[idx, "fdr_within_feature_class"] = bh_fdr(out.loc[idx, "p_value"])

    out["significant_global_fdr_0_05"] = out["fdr_global"] < 0.05
    out["significant_class_fdr_0_05"] = out["fdr_within_feature_class"] < 0.05

    out = out.sort_values(
        ["fdr_global", "p_value"],
        ascending=[True, True],
    ).reset_index(drop=True)

    return out


def fit_single_cox(
    data: pd.DataFrame,
    feature: str,
    feature_label: str,
    feature_class: str,
    model_name: str,
) -> Optional[Dict[str, object]]:
    try:
        cph = CoxPHFitter()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph.fit(
                data,
                duration_col="duration",
                event_col="event",
                show_progress=False,
            )

        summary = cph.summary.loc["feature_z"]

        return {
            "feature": feature,
            "feature_label": clean_feature_label(feature_label),
            "feature_class": feature_class,
            "model": model_name,
            "term": "feature_z",
            "n": int(len(data)),
            "hazard_ratio": float(summary["exp(coef)"]),
            "ci_lower": float(summary["exp(coef) lower 95%"]),
            "ci_upper": float(summary["exp(coef) upper 95%"]),
            "coef": float(summary["coef"]),
            "p_value": float(summary["p"]),
        }

    except Exception:
        return None


def run_median_split_logrank(
    merged: pd.DataFrame,
    definitions: pd.DataFrame,
) -> pd.DataFrame:
    if not HAS_LIFELINES:
        return pd.DataFrame()

    if "disease_duration_months" not in merged.columns:
        return pd.DataFrame()

    feature_to_label = dict(zip(definitions["feature"], definitions["feature_label"]))
    feature_to_class = dict(zip(definitions["feature"], definitions["feature_class"]))

    rows = []

    for feature in definitions["feature"].tolist():
        if feature not in merged.columns:
            continue

        sub = pd.DataFrame(
            {
                "duration": safe_numeric(merged["disease_duration_months"]),
                "feature": safe_numeric(merged[feature]),
            },
            index=merged.index,
        ).dropna()

        if len(sub) < MIN_N_COX or sub["feature"].nunique() < 3:
            continue

        median_value = sub["feature"].median()
        low = sub[sub["feature"] <= median_value].copy()
        high = sub[sub["feature"] > median_value].copy()

        if len(low) < MIN_N_LOGRANK_GROUP or len(high) < MIN_N_LOGRANK_GROUP:
            continue

        try:
            result = logrank_test(
                low["duration"],
                high["duration"],
                event_observed_A=np.ones(len(low), dtype=int),
                event_observed_B=np.ones(len(high), dtype=int),
            )

            rows.append(
                {
                    "feature": feature,
                    "feature_label": clean_feature_label(
                        feature_to_label.get(feature, feature)
                    ),
                    "feature_class": feature_to_class.get(feature, "Unknown"),
                    "split": "median",
                    "low_group_n": int(len(low)),
                    "high_group_n": int(len(high)),
                    "low_group_median_duration": float(low["duration"].median()),
                    "high_group_median_duration": float(high["duration"].median()),
                    "p_value": float(result.p_value),
                    "test_statistic": float(result.test_statistic),
                }
            )

        except Exception:
            continue

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["fdr_global"] = bh_fdr(out["p_value"])

    out["fdr_within_feature_class"] = np.nan
    for cls, idx in out.groupby("feature_class").groups.items():
        out.loc[idx, "fdr_within_feature_class"] = bh_fdr(out.loc[idx, "p_value"])

    out["significant_global_fdr_0_05"] = out["fdr_global"] < 0.05
    out["significant_class_fdr_0_05"] = out["fdr_within_feature_class"] < 0.05

    out = out.sort_values(
        ["fdr_global", "p_value"],
        ascending=[True, True],
    ).reset_index(drop=True)

    return out


# PLOTTING HELPERS


def save_figure(fig: plt.Figure, stem: str) -> None:
    png = OUTPUT_DIR / (stem + ".png")
    pdf = OUTPUT_DIR / (stem + ".pdf")

    fig.savefig(png, dpi=350, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", png)
    print("Saved:", pdf)


def plot_no_data(ax, text: str) -> None:
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        fontsize=11,
    )


def plot_feature_by_category(
    ax,
    merged: pd.DataFrame,
    feature: str,
    category: str,
    title: str,
) -> None:
    if feature not in merged.columns or category not in merged.columns:
        plot_no_data(ax, "Feature/category missing")
        return

    sub = merged[[feature, category]].dropna().copy()

    if sub.empty:
        plot_no_data(ax, "No data")
        return

    if category == "family_history":
        order = ["No", "Yes"]
    elif category == "sex":
        order = ["Female", "Male"]
    else:
        order = sorted(sub[category].unique().tolist())

    order = [x for x in order if x in set(sub[category])]

    data = [
        safe_numeric(sub.loc[sub[category] == group, feature]).dropna().values
        for group in order
    ]

    positions = np.arange(1, len(order) + 1)

    ax.boxplot(
        data,
        positions=positions,
        widths=0.6,
        showfliers=False,
        patch_artist=False,
    )

    rng = np.random.default_rng(123)

    for pos, arr in zip(positions, data):
        jitter = rng.normal(0, 0.04, size=len(arr))
        ax.scatter(
            np.repeat(pos, len(arr)) + jitter,
            arr,
            s=16,
            alpha=0.65,
            edgecolors="none",
        )

    labels = [
        str(group) + "\n(n=" + str(len(arr)) + ")" for group, arr in zip(order, data)
    ]

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(clean_feature_label(feature))
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.25)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# FIGURES


def plot_family_history_axis(merged: pd.DataFrame) -> None:
    """Render the upper-to-lower PCA axis by ALS/FTD family history."""
    fig, ax = plt.subplots(figsize=(6, 4))
    plot_feature_by_category(
        ax,
        merged,
        "pca_upper_lower_axis",
        "family_history",
        "Upper-lower axis by ALS/FTD family history",
    )
    fig.tight_layout()
    save_figure(fig, "figure_pca_upper_lower_axis_by_family_history")


# REPORTING


def write_summary_report(
    meta: pd.DataFrame,
    features: pd.DataFrame,
    definitions: pd.DataFrame,
    continuous_assoc: pd.DataFrame,
    categorical_assoc: pd.DataFrame,
    cox: pd.DataFrame,
    logrank: pd.DataFrame,
    pca_path: Path,
    mixing_path: Optional[Path],
) -> None:
    lines = []

    lines.append("=" * 72)
    lines.append("CONTINUOUS LANDSCAPE CLINICAL ANALYSIS")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Metadata file: " + str(METADATA_FILE))
    lines.append("Output directory: " + str(OUTPUT_DIR))
    lines.append("")
    lines.append("Section 3.3 input files:")
    lines.append("- PCA coordinates: " + str(pca_path))
    lines.append(
        "- Neighborhood mixing: "
        + (str(mixing_path) if mixing_path is not None else "NOT FOUND")
    )
    lines.append("")
    lines.append("Samples with cleaned metadata: " + str(meta.shape[0]))
    lines.append(
        "Samples with at least one landscape feature: "
        + str(features.dropna(how="all").shape[0])
    )
    lines.append("Continuous landscape features tested: " + str(definitions.shape[0]))
    lines.append("")

    lines.append("Feature classes:")
    for cls, count in definitions["feature_class"].value_counts().sort_index().items():
        lines.append("- " + str(cls) + ": " + str(count) + " features")
    lines.append("")

    if not continuous_assoc.empty:
        lines.append("Top associations with continuous clinical variables:")
        for _, row in continuous_assoc.head(12).iterrows():
            lines.append(
                "- "
                + str(row["feature_label"])
                + " vs "
                + str(row["friendly_variable"])
                + ": rho="
                + f"{row['effect']:.3f}"
                + ", p="
                + f"{row['p_value']:.3e}"
                + ", global FDR="
                + f"{row['fdr_global']:.3e}"
                + ", class FDR="
                + f"{row['fdr_within_feature_class']:.3e}"
                + ", n="
                + str(int(row["n"]))
            )
    else:
        lines.append("No continuous clinical associations were tested.")
    lines.append("")

    if not categorical_assoc.empty:
        lines.append("Top associations with categorical clinical/genetic variables:")
        for _, row in categorical_assoc.head(12).iterrows():
            lines.append(
                "- "
                + str(row["feature_label"])
                + " by "
                + str(row["friendly_variable"])
                + ": "
                + str(row["test"])
                + ", p="
                + f"{row['p_value']:.3e}"
                + ", global FDR="
                + f"{row['fdr_global']:.3e}"
                + ", class FDR="
                + f"{row['fdr_within_feature_class']:.3e}"
                + ", n="
                + str(int(row["n"]))
                + ", effect="
                + f"{row['effect']:.3g}"
            )
    else:
        lines.append("No categorical clinical associations were tested.")
    lines.append("")

    if not cox.empty:
        lines.append("Top Cox models:")
        for _, row in cox.head(10).iterrows():
            lines.append(
                "- "
                + str(row["feature_label"])
                + " ("
                + str(row["model"])
                + "): HR="
                + f"{row['hazard_ratio']:.3f}"
                + ", 95% CI="
                + f"{row['ci_lower']:.3f}"
                + "-"
                + f"{row['ci_upper']:.3f}"
                + ", p="
                + f"{row['p_value']:.3e}"
                + ", global FDR="
                + f"{row['fdr_global']:.3e}"
                + ", n="
                + str(int(row["n"]))
            )
    else:
        lines.append("Cox models were not run or produced no valid results.")
    lines.append("")

    if not logrank.empty:
        lines.append("Top median-split log-rank tests:")
        for _, row in logrank.head(10).iterrows():
            lines.append(
                "- "
                + str(row["feature_label"])
                + ": low median duration="
                + f"{row['low_group_median_duration']:.3g}"
                + ", high median duration="
                + f"{row['high_group_median_duration']:.3g}"
                + ", p="
                + f"{row['p_value']:.3e}"
                + ", global FDR="
                + f"{row['fdr_global']:.3e}"
            )
    else:
        lines.append(
            "Median-split log-rank tests were not run or produced no valid results."
        )
    lines.append("")

    lines.append("Key output files:")
    output_files = [
        "continuous_landscape_feature_definitions.csv",
        "continuous_landscape_features_with_metadata.csv",
        "continuous_clinical_associations.csv",
        "categorical_clinical_associations.csv",
        "disease_duration_cox_models.csv",
        "disease_duration_median_split_logrank.csv",
        "top_continuous_landscape_clinical_associations.csv",
        "figure_pca_upper_lower_axis_by_family_history.png",
        "figure_pca_upper_lower_axis_by_family_history.pdf",
    ]

    for file_name in output_files:
        lines.append("- " + file_name)

    report_path = OUTPUT_DIR / "continuous_landscape_clinical_analysis_summary.txt"
    report_path.write_text("\n".join(lines))

    print("\n".join(lines))


# MAIN


def main() -> None:
    print("=" * 72)
    print("CONTINUOUS LANDSCAPE CLINICAL ANALYSIS")
    print("=" * 72)

    print("\n[1/7] Loading and cleaning metadata...")
    meta = load_metadata()

    print("\n[2/7] Building Section 3.3 landscape features...")
    features, definitions, pca_path, mixing_path = build_landscape_features(meta)

    merged = meta.join(features, how="left")
    merged = merged.loc[merged.index.intersection(features.index)].copy()

    print("\n[3/7] Testing continuous clinical associations...")
    continuous_assoc = test_continuous_associations(
        merged,
        definitions,
    )

    print("\n[4/7] Testing categorical clinical/genetic associations...")
    categorical_assoc = test_categorical_associations(
        merged,
        definitions,
    )

    print("\n[5/7] Running disease-duration models...")
    cox = run_cox_models(
        merged,
        definitions,
    )

    logrank = run_median_split_logrank(
        merged,
        definitions,
    )

    print("\n[6/7] Writing tables...")
    definitions.to_csv(
        OUTPUT_DIR / "continuous_landscape_feature_definitions.csv",
        index=False,
    )

    merged.to_csv(
        OUTPUT_DIR / "continuous_landscape_features_with_metadata.csv",
        index=True,
    )

    continuous_assoc.to_csv(
        OUTPUT_DIR / "continuous_clinical_associations.csv",
        index=False,
    )

    categorical_assoc.to_csv(
        OUTPUT_DIR / "categorical_clinical_associations.csv",
        index=False,
    )

    cox.to_csv(
        OUTPUT_DIR / "disease_duration_cox_models.csv",
        index=False,
    )

    logrank.to_csv(
        OUTPUT_DIR / "disease_duration_median_split_logrank.csv",
        index=False,
    )

    top_combined = pd.concat(
        [continuous_assoc, categorical_assoc],
        ignore_index=True,
    )

    if not top_combined.empty:
        top_combined = top_combined.sort_values(
            ["fdr_global", "p_value"],
            ascending=[True, True],
        )

    top_combined.to_csv(
        OUTPUT_DIR / "top_continuous_landscape_clinical_associations.csv",
        index=False,
    )

    print("\n[7/7] Plotting the landscape axis by family history...")
    plot_family_history_axis(merged)

    write_summary_report(
        meta,
        features,
        definitions,
        continuous_assoc,
        categorical_assoc,
        cox,
        logrank,
        pca_path,
        mixing_path,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
