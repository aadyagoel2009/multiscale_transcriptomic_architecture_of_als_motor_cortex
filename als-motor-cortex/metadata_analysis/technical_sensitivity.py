# Save/copy this file to:
# ./technical_sensitivity.py
#
# Run from the project root:
# cd the repository root
# python technical_sensitivity.py
#
# Purpose:
# 1) Adjust the Reactome GSVA pathway matrix for technical/sample-quality covariates only.
# 2) Recluster the adjusted matrix and compare with the original k=7 labels.
# 3) Test whether published ALS subtype scores remain cluster-associated after technical adjustment,
#    if sample-level subtype score files are available in published_subtype_overlap/.

from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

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
RESULTS_ROOT = PROJECT_ROOT / "results_motor_cortex"
NONREGION_DIR = RESULTS_ROOT / "metadata_covariate_analysis_clinical_nonregion"
SUBTYPE_DIR = RESULTS_ROOT / "published_subtype_overlap"
OUT_DIR = RESULTS_ROOT / "technical_covariate_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GSVA_MATRIX_PATH = NONREGION_DIR / "reactome_gsva_pathway_matrix_samples_x_pathways.csv"
METADATA_PATH = NONREGION_DIR / "metadata_joined_to_k7_clusters.csv"

N_CLUSTERS = 7
PCA_MAX_COMPONENTS = 50
BASE_SEED = 123
FAST_KMEANS_N_INIT = 50
MAX_ITER = 300
N_PERMUTATIONS = 20
MIN_RARE_CATEGORY_COUNT = 5

# Technical/sample-quality/source covariates only.
# These are treated as potential confounders, not biological subtype annotations.
TECHNICAL_CATEGORICAL_COVARIATES = [
    "clinical__prep",
    "clinical__platform",
    "clinical__sequencing_type",
    "clinical__site",
]

TECHNICAL_CONTINUOUS_COVARIATES = [
    "clinical__post_mortem_interval_in_hours",
    "clinical__ph",
]

SUBTYPE_SCORE_NAMES = ["ALS-Ox", "ALS-Glia", "ALS-TD", "ALS-Neu", "ALS-TE"]


def safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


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


def normalize_sample_id_index(df: pd.DataFrame) -> pd.DataFrame:
    if "sample_id" not in df.columns:
        first_col = df.columns[0]
        if str(first_col).startswith("Unnamed") or first_col.lower() in {
            "index",
            "sample",
            "sampleid",
        }:
            df = df.rename(columns={first_col: "sample_id"})
    if "sample_id" not in df.columns:
        raise ValueError(
            f"Could not identify sample_id column. Columns: {list(df.columns)[:20]}"
        )
    df["sample_id"] = df["sample_id"].astype(str)
    return df


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    if not GSVA_MATRIX_PATH.exists():
        raise FileNotFoundError(
            f"Missing GSVA matrix: {GSVA_MATRIX_PATH}\n"
            "Run metadata_covariate_analysis_gsva_clinical_nonregion.py first."
        )
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing joined metadata file: {METADATA_PATH}\n"
            "Run metadata_covariate_analysis_gsva_clinical_nonregion.py first."
        )

    X_path = pd.read_csv(GSVA_MATRIX_PATH, index_col=0)
    X_path.index = X_path.index.astype(str)
    X_path.columns = X_path.columns.astype(str)

    metadata = pd.read_csv(METADATA_PATH)
    metadata = normalize_sample_id_index(metadata)
    if "cluster" not in metadata.columns:
        raise ValueError(
            "metadata_joined_to_k7_clusters.csv must contain the original k=7 cluster column."
        )

    metadata["cluster"] = pd.to_numeric(metadata["cluster"], errors="coerce").astype(
        "Int64"
    )
    metadata = metadata.dropna(subset=["cluster"]).copy()
    metadata["cluster"] = metadata["cluster"].astype(int)

    common = [
        s
        for s in X_path.index.astype(str)
        if s in set(metadata["sample_id"].astype(str))
    ]
    if len(common) < 20:
        raise ValueError("Too few common samples between GSVA matrix and metadata.")

    X_path = X_path.loc[common].copy()
    metadata = metadata.set_index("sample_id").loc[common].reset_index()
    original_labels = metadata.set_index("sample_id")["cluster"].astype(int)

    X_path.to_csv(OUT_DIR / "input_reactome_gsva_pathway_matrix_samples_x_pathways.csv")
    metadata.to_csv(
        OUT_DIR / "input_metadata_with_original_k7_clusters.csv", index=False
    )

    return X_path, metadata, original_labels


def clean_category_values(series: pd.Series) -> pd.Series:
    s = series.copy().astype("object")
    s = s.where(~s.isna(), "Missing")
    s = s.astype(str).str.strip()
    s = s.replace({"": "Missing", "nan": "Missing", "None": "Missing", "NA": "Missing"})

    # Collapse purely case-based duplicates such as PCR-Free vs PCR-free, Female vs female.
    normalized = s.where(s.eq("Missing"), s.str.lower())
    return normalized


def collapse_rare_categories(series: pd.Series) -> pd.Series:
    s = clean_category_values(series)
    counts = s.value_counts(dropna=False)
    rare = set(counts[counts < MIN_RARE_CATEGORY_COUNT].index)
    out = s.copy()
    out[out.isin(rare)] = "other"
    return out


def infer_available_technical_covariates(metadata: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for col in TECHNICAL_CATEGORICAL_COVARIATES:
        if col not in metadata.columns:
            rows.append(
                {
                    "covariate": col,
                    "covariate_type": "categorical",
                    "status": "missing_column",
                    "n_non_missing": 0,
                    "n_unique": 0,
                }
            )
            continue
        values = metadata[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})
        non_missing = values.dropna()
        n_unique = clean_category_values(non_missing).nunique()
        status = (
            "used"
            if len(non_missing) >= 20 and n_unique >= 2
            else "skipped_low_coverage_or_low_variation"
        )
        rows.append(
            {
                "covariate": col,
                "covariate_type": "categorical",
                "status": status,
                "n_non_missing": int(len(non_missing)),
                "n_unique": int(n_unique),
            }
        )

    for col in TECHNICAL_CONTINUOUS_COVARIATES:
        if col not in metadata.columns:
            rows.append(
                {
                    "covariate": col,
                    "covariate_type": "continuous",
                    "status": "missing_column",
                    "n_non_missing": 0,
                    "n_unique": 0,
                }
            )
            continue
        values = pd.to_numeric(metadata[col], errors="coerce")
        non_missing = values.dropna()
        status = (
            "used"
            if len(non_missing) >= 20 and non_missing.nunique() >= 2
            else "skipped_low_coverage_or_low_variation"
        )
        rows.append(
            {
                "covariate": col,
                "covariate_type": "continuous",
                "status": status,
                "n_non_missing": int(len(non_missing)),
                "n_unique": int(non_missing.nunique()),
            }
        )

    info = pd.DataFrame(rows)
    info.to_csv(OUT_DIR / "technical_covariates_requested_and_used.csv", index=False)
    return info


def build_technical_design_matrix(
    metadata: pd.DataFrame, covariate_info: pd.DataFrame, prefix: str
) -> pd.DataFrame:
    parts = []
    used_rows = covariate_info[covariate_info["status"].eq("used")].copy()

    for _, row in used_rows.iterrows():
        col = row["covariate"]
        cov_type = row["covariate_type"]

        if cov_type == "categorical":
            values = collapse_rare_categories(metadata[col])
            dummies = pd.get_dummies(values, prefix=safe_filename(col), drop_first=True)
            dummies.index = metadata["sample_id"].astype(str).values
            if dummies.shape[1] > 0:
                parts.append(dummies)

        elif cov_type == "continuous":
            raw = pd.to_numeric(metadata[col], errors="coerce")
            missing = raw.isna().astype(int)
            filled = raw.fillna(raw.median())
            df = pd.DataFrame(index=metadata["sample_id"].astype(str).values)
            df[col] = filled.values
            if missing.sum() > 0:
                df[f"{col}__missing_indicator"] = missing.values
            parts.append(df)

    if not parts:
        raise ValueError(
            "No usable technical covariates were available for adjustment."
        )

    X = pd.concat(parts, axis=1)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.fillna(X.median(axis=0))
    X = X.loc[:, X.std(axis=0, ddof=0) > 0].copy()
    X.to_csv(OUT_DIR / f"{prefix}_technical_design_matrix.csv")
    pd.DataFrame({"design_column": X.columns}).to_csv(
        OUT_DIR / f"{prefix}_technical_design_columns.csv", index=False
    )
    return X


def standardize_matrix(X: pd.DataFrame) -> pd.DataFrame:
    scaler = StandardScaler(with_mean=True, with_std=True)
    values = scaler.fit_transform(X.values.astype(float))
    return pd.DataFrame(values, index=X.index, columns=X.columns)


def residualize_matrix(
    Y: pd.DataFrame, X_cov: pd.DataFrame, out_prefix: str
) -> pd.DataFrame:
    common = [s for s in Y.index.astype(str) if s in set(X_cov.index.astype(str))]
    Y = Y.loc[common].copy()
    X_cov = X_cov.loc[common].copy()

    Y_scaled = standardize_matrix(Y)
    X_scaled = StandardScaler().fit_transform(X_cov.values.astype(float))
    design = np.column_stack([np.ones((X_scaled.shape[0], 1)), X_scaled])

    rank = np.linalg.matrix_rank(design)
    pd.DataFrame(
        [
            {
                "n_samples": design.shape[0],
                "n_design_columns_including_intercept": design.shape[1],
                "design_rank": rank,
            }
        ]
    ).to_csv(OUT_DIR / f"{out_prefix}_residualization_design_rank.csv", index=False)

    beta = np.linalg.lstsq(design, Y_scaled.values.astype(float), rcond=None)[0]
    fitted = design @ beta
    residual = Y_scaled.values.astype(float) - fitted

    residual_df = pd.DataFrame(residual, index=Y.index, columns=Y.columns)
    residual_df = standardize_matrix(residual_df)
    residual_df.to_csv(
        OUT_DIR / f"{out_prefix}_technical_residualized_reactome_gsva_matrix.csv"
    )
    return residual_df


def pca_transform(X: pd.DataFrame, out_prefix: str) -> pd.DataFrame:
    n_samples, n_features = X.shape
    n_components = min(PCA_MAX_COMPONENTS, n_samples - 1, n_features)
    if n_components < 2:
        raise ValueError("Not enough samples/features for PCA.")

    pca = PCA(n_components=n_components, random_state=BASE_SEED)
    pcs = pca.fit_transform(X.values.astype(float))
    pc_cols = [f"PC{i+1}" for i in range(pcs.shape[1])]
    pc_df = pd.DataFrame(pcs, index=X.index, columns=pc_cols)
    pc_df.to_csv(OUT_DIR / f"{out_prefix}_pca_coordinates.csv")
    pd.DataFrame(
        {"PC": pc_cols, "explained_variance_ratio": pca.explained_variance_ratio_}
    ).to_csv(OUT_DIR / f"{out_prefix}_pca_explained_variance.csv", index=False)
    return pc_df


def cluster_from_pathway_matrix(
    X_path: pd.DataFrame, out_prefix: str
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    X_scaled = standardize_matrix(X_path)
    X_scaled.to_csv(OUT_DIR / f"{out_prefix}_standardized_matrix.csv")
    pc_df = pca_transform(X_scaled, out_prefix)

    km = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=FAST_KMEANS_N_INIT,
        max_iter=MAX_ITER,
        random_state=BASE_SEED,
    )
    labels_array = km.fit_predict(pc_df.values) + 1
    labels = pd.Series(labels_array, index=X_path.index.astype(str), name="cluster")
    labels.to_csv(OUT_DIR / f"{out_prefix}_labels_k7.csv", header=True)

    try:
        sil = float(silhouette_score(pc_df.values, labels.values))
    except Exception:
        sil = np.nan

    metrics = pd.DataFrame(
        [
            {
                "run": out_prefix,
                "method": "fast_kmeans_on_pca_gsva",
                "silhouette": sil,
                "min_cluster_size": int(labels.value_counts().min()),
                "max_cluster_size": int(labels.value_counts().max()),
            }
        ]
    )
    return labels, pc_df, metrics


def compare_clusterings(
    original: pd.Series, recomputed: pd.Series, adjusted: pd.Series, adjusted_name: str
) -> pd.DataFrame:
    common = sorted(
        set(original.index.astype(str))
        .intersection(recomputed.index.astype(str))
        .intersection(adjusted.index.astype(str))
    )
    original_common = original.loc[common].astype(int)
    recomputed_common = recomputed.loc[common].astype(int)
    adjusted_common = adjusted.loc[common].astype(int)

    pd.crosstab(
        original_common.rename("original_labels_k7"),
        recomputed_common.rename("recomputed_unadjusted_labels_k7"),
    ).to_csv(OUT_DIR / "crosstab_original_vs_recomputed_unadjusted_k7.csv")
    pd.crosstab(
        original_common.rename("original_labels_k7"),
        adjusted_common.rename(adjusted_name),
    ).to_csv(OUT_DIR / f"crosstab_original_vs_{adjusted_name}_k7.csv")
    pd.crosstab(
        recomputed_common.rename("recomputed_unadjusted_labels_k7"),
        adjusted_common.rename(adjusted_name),
    ).to_csv(OUT_DIR / f"crosstab_recomputed_unadjusted_vs_{adjusted_name}_k7.csv")

    assignments = pd.DataFrame(
        {
            "sample_id": common,
            "original_k7_cluster": original_common.values,
            "recomputed_unadjusted_k7_cluster": recomputed_common.values,
            f"{adjusted_name}_cluster": adjusted_common.values,
        }
    )
    assignments.to_csv(
        OUT_DIR / f"assignments_original_recomputed_and_{adjusted_name}.csv",
        index=False,
    )

    return pd.DataFrame(
        [
            {
                "adjustment": adjusted_name,
                "n_common_samples": len(common),
                "ari_original_vs_recomputed_unadjusted": adjusted_rand_score(
                    original_common, recomputed_common
                ),
                "nmi_original_vs_recomputed_unadjusted": normalized_mutual_info_score(
                    original_common, recomputed_common
                ),
                "ari_original_vs_technical_adjusted": adjusted_rand_score(
                    original_common, adjusted_common
                ),
                "nmi_original_vs_technical_adjusted": normalized_mutual_info_score(
                    original_common, adjusted_common
                ),
                "ari_recomputed_unadjusted_vs_technical_adjusted": adjusted_rand_score(
                    recomputed_common, adjusted_common
                ),
                "nmi_recomputed_unadjusted_vs_technical_adjusted": normalized_mutual_info_score(
                    recomputed_common, adjusted_common
                ),
            }
        ]
    )


def metadata_only_prediction_from_design(
    X_cov: pd.DataFrame, labels: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = sorted(set(X_cov.index.astype(str)).intersection(labels.index.astype(str)))
    X = X_cov.loc[common]
    y = labels.loc[common].astype(int).values

    min_cluster_size = pd.Series(y).value_counts().min()
    n_splits = int(min(5, min_cluster_size))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=BASE_SEED)

    observed_scores = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X.iloc[train_idx])
        X_test = scaler.transform(X.iloc[test_idx])
        model = LogisticRegression(
            max_iter=5000, class_weight="balanced", solver="lbfgs", multi_class="auto"
        )
        model.fit(X_train, y[train_idx])
        pred = model.predict(X_test)
        observed_scores.append(
            {
                "fold": fold,
                "balanced_accuracy": balanced_accuracy_score(y[test_idx], pred),
            }
        )

    observed_df = pd.DataFrame(observed_scores)
    observed_df.to_csv(
        OUT_DIR / "technical_covariates_only_cluster_prediction_cv_folds.csv",
        index=False,
    )
    observed_mean = observed_df["balanced_accuracy"].mean()

    rng = np.random.default_rng(BASE_SEED)
    null_rows = []
    for perm in range(N_PERMUTATIONS):
        print(
            f"  technical-covariate prediction permutation {perm+1}/{N_PERMUTATIONS}",
            flush=True,
        )
        y_perm = rng.permutation(y)
        fold_scores = []
        for train_idx, test_idx in skf.split(X, y_perm):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X.iloc[train_idx])
            X_test = scaler.transform(X.iloc[test_idx])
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
            {"permutation": perm + 1, "balanced_accuracy": float(np.mean(fold_scores))}
        )

    null_df = pd.DataFrame(null_rows)
    empirical_p = (1 + (null_df["balanced_accuracy"] >= observed_mean).sum()) / (
        N_PERMUTATIONS + 1
    )

    summary = pd.DataFrame(
        [
            {
                "model": "technical_covariates_only_multinomial_logistic_regression",
                "n_samples": len(common),
                "n_clusters": len(np.unique(y)),
                "n_encoded_technical_features": X.shape[1],
                "n_cv_folds": n_splits,
                "observed_balanced_accuracy_mean": observed_mean,
                "observed_balanced_accuracy_sd": observed_df["balanced_accuracy"].std(
                    ddof=1
                ),
                "null_balanced_accuracy_mean": null_df["balanced_accuracy"].mean(),
                "null_balanced_accuracy_sd": null_df["balanced_accuracy"].std(ddof=1),
                "n_permutations": N_PERMUTATIONS,
                "empirical_p_value_vs_permuted_labels": empirical_p,
            }
        ]
    )
    summary.to_csv(
        OUT_DIR / "technical_covariates_only_cluster_prediction_summary.csv",
        index=False,
    )
    null_df.to_csv(
        OUT_DIR / "technical_covariates_only_cluster_prediction_permutation_null.csv",
        index=False,
    )
    return summary, null_df


def fit_lstsq_sse(y: np.ndarray, X: np.ndarray) -> tuple[float, int]:
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ coef
    sse = float(np.sum(residual**2))
    rank = int(np.linalg.matrix_rank(X))
    return sse, rank


def partial_f_test(y: np.ndarray, X_reduced: np.ndarray, X_full: np.ndarray) -> dict:
    n = len(y)
    sse_reduced, rank_reduced = fit_lstsq_sse(y, X_reduced)
    sse_full, rank_full = fit_lstsq_sse(y, X_full)
    df_num = rank_full - rank_reduced
    df_den = n - rank_full
    if df_num <= 0 or df_den <= 0 or sse_full <= 0:
        return {
            "f_statistic": np.nan,
            "p_value": np.nan,
            "df_num": df_num,
            "df_den": df_den,
            "partial_r2": np.nan,
        }
    f_stat = ((sse_reduced - sse_full) / df_num) / (sse_full / df_den)
    p_value = float(f_dist.sf(f_stat, df_num, df_den))
    partial_r2 = (
        float(max(0.0, (sse_reduced - sse_full) / sse_reduced))
        if sse_reduced > 0
        else np.nan
    )
    return {
        "f_statistic": float(f_stat),
        "p_value": p_value,
        "df_num": int(df_num),
        "df_den": int(df_den),
        "partial_r2": partial_r2,
    }


def residualize_vector(y: pd.Series, X_cov: pd.DataFrame) -> pd.Series:
    common = [s for s in y.index.astype(str) if s in set(X_cov.index.astype(str))]
    yy = pd.to_numeric(y.loc[common], errors="coerce")
    valid = yy.notna()
    yy = yy.loc[valid]
    X = X_cov.loc[yy.index]
    Xs = StandardScaler().fit_transform(X.values.astype(float))
    design = np.column_stack([np.ones((Xs.shape[0], 1)), Xs])
    coef = np.linalg.lstsq(design, yy.values.astype(float), rcond=None)[0]
    residual = yy.values.astype(float) - design @ coef
    residual = (
        (residual - residual.mean()) / residual.std(ddof=0)
        if residual.std(ddof=0) > 0
        else residual
    )
    return pd.Series(residual, index=yy.index, name=yy.name)


def normalize_subtype_name(col: str) -> str | None:
    raw = str(col).strip()
    low = raw.lower().replace("_", "-").replace(" ", "-")
    low = re.sub(r"-+", "-", low)
    mapping = {
        "als-ox": "ALS-Ox",
        "als-glia": "ALS-Glia",
        "als-td": "ALS-TD",
        "als-neu": "ALS-Neu",
        "als-te": "ALS-TE",
    }
    if low in mapping:
        return mapping[low]
    for key, val in mapping.items():
        if key in low and any(
            token in low for token in ["score", "signature", "z", "mean", "activity"]
        ):
            return val
    return None


def find_sample_level_subtype_scores(
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame | None, Path | None, pd.DataFrame]:
    inspected = []
    if not SUBTYPE_DIR.exists():
        return (
            None,
            None,
            pd.DataFrame([{"file": str(SUBTYPE_DIR), "status": "subtype_dir_missing"}]),
        )

    sample_ids = set(metadata["sample_id"].astype(str))
    best = None
    best_score = -1
    best_file = None

    for path in sorted(SUBTYPE_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            inspected.append(
                {
                    "file": str(path),
                    "status": f"read_error:{exc}",
                    "n_rows": np.nan,
                    "n_subtype_cols": 0,
                    "sample_overlap": 0,
                }
            )
            continue

        original_cols = list(df.columns)
        if "sample_id" not in df.columns:
            first_col = df.columns[0]
            if str(first_col).startswith("Unnamed") or str(first_col).lower() in {
                "index",
                "sample",
                "sampleid",
            }:
                df = df.rename(columns={first_col: "sample_id"})

        subtype_col_map = {}
        for col in df.columns:
            norm = normalize_subtype_name(col)
            if norm is not None and norm not in subtype_col_map:
                subtype_col_map[norm] = col

        overlap = 0
        if "sample_id" in df.columns:
            df["sample_id"] = df["sample_id"].astype(str)
            overlap = len(set(df["sample_id"]).intersection(sample_ids))

        status = (
            "candidate"
            if "sample_id" in df.columns and len(subtype_col_map) >= 2 and overlap >= 20
            else "not_sample_level_score_file"
        )
        score = overlap * max(1, len(subtype_col_map))
        inspected.append(
            {
                "file": str(path),
                "status": status,
                "n_rows": df.shape[0],
                "n_cols": df.shape[1],
                "n_subtype_cols": len(subtype_col_map),
                "subtype_cols_detected": ";".join(
                    [f"{k}:{v}" for k, v in subtype_col_map.items()]
                ),
                "sample_overlap": overlap,
                "original_columns_preview": ";".join(map(str, original_cols[:12])),
            }
        )

        if status == "candidate" and score > best_score:
            keep_cols = ["sample_id"] + [
                subtype_col_map[name]
                for name in SUBTYPE_SCORE_NAMES
                if name in subtype_col_map
            ]
            candidate = df[keep_cols].copy()
            rename = {
                subtype_col_map[name]: name
                for name in SUBTYPE_SCORE_NAMES
                if name in subtype_col_map
            }
            candidate = candidate.rename(columns=rename)
            best = candidate
            best_score = score
            best_file = path

    inspected_df = pd.DataFrame(inspected)
    inspected_df.to_csv(
        OUT_DIR / "published_subtype_score_files_inspected.csv", index=False
    )

    if best is None:
        return None, None, inspected_df

    best = best.drop_duplicates(subset=["sample_id"])
    for col in SUBTYPE_SCORE_NAMES:
        if col in best.columns:
            best[col] = pd.to_numeric(best[col], errors="coerce")
    best.to_csv(OUT_DIR / "published_subtype_sample_scores_used.csv", index=False)
    return best, best_file, inspected_df


def run_subtype_score_adjusted_tests(
    metadata: pd.DataFrame,
    X_tech: pd.DataFrame,
    original_labels: pd.Series,
    adjusted_labels: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores, score_file, inspected = find_sample_level_subtype_scores(metadata)

    if scores is None:
        msg = (
            "No sample-level published subtype score file was detected automatically.\n"
            f"Look at {OUT_DIR / 'published_subtype_score_files_inspected.csv'} to see what was inspected.\n"
            "The file needs one sample_id column and columns for at least two of: ALS-Ox, ALS-Glia, ALS-TD, ALS-Neu, ALS-TE.\n"
        )
        (OUT_DIR / "published_subtype_adjusted_tests_SKIPPED.txt").write_text(msg)
        print(msg)
        return pd.DataFrame(), pd.DataFrame()

    print(f"Using published subtype sample score file: {score_file}")

    score_df = scores.set_index("sample_id")
    common = sorted(
        set(score_df.index.astype(str))
        .intersection(X_tech.index.astype(str))
        .intersection(original_labels.index.astype(str))
    )
    score_df = score_df.loc[common]
    X_cov = X_tech.loc[common]
    orig = original_labels.loc[common].astype(int)
    adj = adjusted_labels.loc[common].astype(int)

    rows = []
    residual_summary_rows = []

    for cluster_source, cluster_labels in [
        ("original_k7_cluster", orig),
        ("technical_adjusted_k7_cluster", adj),
    ]:
        cluster_dummies = pd.get_dummies(
            cluster_labels.astype(str), prefix=cluster_source, drop_first=True
        )
        cluster_dummies.index = cluster_labels.index

        for subtype in SUBTYPE_SCORE_NAMES:
            if subtype not in score_df.columns:
                continue

            y = pd.to_numeric(score_df[subtype], errors="coerce")
            valid = y.notna()
            y = y.loc[valid]
            if len(y) < 20:
                continue

            X_use = X_cov.loc[y.index]
            C_use = cluster_dummies.loc[y.index]
            Xs = StandardScaler().fit_transform(X_use.values.astype(float))
            X_reduced = np.column_stack([np.ones((Xs.shape[0], 1)), Xs])
            X_full = np.column_stack([X_reduced, C_use.values.astype(float)])
            test = partial_f_test(y.values.astype(float), X_reduced, X_full)

            y_resid = residualize_vector(y, X_use)
            cluster_for_summary = cluster_labels.loc[y_resid.index]
            raw_summary = (
                y.groupby(cluster_labels.loc[y.index])
                .agg(["count", "mean", "median", "std"])
                .reset_index()
            )
            raw_summary = raw_summary.rename(
                columns={cluster_source: "cluster", "index": "cluster"}
            )

            resid_summary = (
                y_resid.groupby(cluster_for_summary)
                .agg(["count", "mean", "median", "std"])
                .reset_index()
            )
            resid_summary = resid_summary.rename(
                columns={cluster_source: "cluster", "index": "cluster"}
            )

            for _, rr in resid_summary.iterrows():
                residual_summary_rows.append(
                    {
                        "cluster_source": cluster_source,
                        "subtype_score": subtype,
                        "cluster": int(rr.iloc[0]),
                        "n": int(rr["count"]),
                        "technical_residualized_score_mean": float(rr["mean"]),
                        "technical_residualized_score_median": float(rr["median"]),
                        "technical_residualized_score_sd": float(rr["std"])
                        if pd.notna(rr["std"])
                        else np.nan,
                    }
                )

            rows.append(
                {
                    "cluster_source": cluster_source,
                    "subtype_score": subtype,
                    "n_used": len(y),
                    "n_technical_design_features": X_use.shape[1],
                    "n_cluster_dummy_features": C_use.shape[1],
                    "cluster_partial_r2_after_technical_adjustment": test["partial_r2"],
                    "f_statistic_for_cluster_term_after_technical_adjustment": test[
                        "f_statistic"
                    ],
                    "df_num": test["df_num"],
                    "df_den": test["df_den"],
                    "p_value_cluster_term_after_technical_adjustment": test["p_value"],
                }
            )

    results = pd.DataFrame(rows)
    if not results.empty:
        results["fdr_cluster_term_after_technical_adjustment"] = bh_fdr(
            results["p_value_cluster_term_after_technical_adjustment"].values
        )
        results = results.sort_values(
            [
                "cluster_source",
                "fdr_cluster_term_after_technical_adjustment",
                "p_value_cluster_term_after_technical_adjustment",
            ]
        ).reset_index(drop=True)
        results.to_csv(
            OUT_DIR
            / "published_subtype_score_cluster_tests_after_technical_adjustment.csv",
            index=False,
        )

    residual_summary = pd.DataFrame(residual_summary_rows)
    if not residual_summary.empty:
        residual_summary.to_csv(
            OUT_DIR
            / "published_subtype_score_technical_residualized_cluster_means.csv",
            index=False,
        )
        plot_subtype_residual_heatmaps(residual_summary)

    return results, residual_summary


def plot_subtype_residual_heatmaps(residual_summary: pd.DataFrame) -> None:
    for cluster_source in residual_summary["cluster_source"].dropna().unique():
        df = residual_summary[
            residual_summary["cluster_source"].eq(cluster_source)
        ].copy()
        if df.empty:
            continue
        mat = df.pivot(
            index="cluster",
            columns="subtype_score",
            values="technical_residualized_score_mean",
        )
        mat = mat.reindex(columns=[c for c in SUBTYPE_SCORE_NAMES if c in mat.columns])
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(mat.values, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(mat.shape[1]))
        ax.set_xticklabels(mat.columns, rotation=45, ha="right")
        ax.set_yticks(np.arange(mat.shape[0]))
        ax.set_yticklabels(mat.index)
        ax.set_xlabel("Published ALS subtype score")
        ax.set_ylabel("Cluster")
        ax.set_title(f"Technical-residualized subtype scores by {cluster_source}")
        fig.colorbar(im, ax=ax, label="Mean residualized score")
        fig.tight_layout()
        fig.savefig(
            OUT_DIR
            / f"figure_technical_residualized_published_subtype_scores_by_{safe_filename(cluster_source)}.png",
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
    ax.set_xlabel("Technical-adjusted cluster")
    ax.set_ylabel("Original cluster")
    ax.set_title(title)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            ax.text(j, i, str(tab.iloc[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Number of samples")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_prediction_null(summary: pd.DataFrame, null_df: pd.DataFrame) -> None:
    if summary.empty or null_df.empty:
        return
    observed = summary.loc[0, "observed_balanced_accuracy_mean"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(null_df["balanced_accuracy"], bins=15, alpha=0.85)
    ax.axvline(observed, linestyle="--", linewidth=2)
    ax.set_xlabel("Cross-validated balanced accuracy")
    ax.set_ylabel("Permutation count")
    ax.set_title("Technical covariates-only prediction of k=7 cluster labels")
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "figure_technical_covariates_only_prediction_null.png", dpi=300
    )
    plt.close(fig)


def write_readme(
    stability: pd.DataFrame,
    prediction_summary: pd.DataFrame,
    subtype_results: pd.DataFrame,
) -> None:
    lines = []
    lines.append("Technical covariate sensitivity analysis\n")
    lines.append("Technical covariates used as potential confounders:")
    lines.extend(
        [
            f"- {x}"
            for x in TECHNICAL_CATEGORICAL_COVARIATES + TECHNICAL_CONTINUOUS_COVARIATES
        ]
    )
    lines.append("")
    lines.append("Main interpretation rules:")
    lines.append(
        "- High original-vs-recomputed ARI/NMI means the fast clustering reproduces the original GSVA structure."
    )
    lines.append(
        "- Original-vs-technical-adjusted ARI/NMI measures how much cluster structure remains after adjusting for technical/sample-quality variables."
    )
    lines.append(
        "- Technical-covariates-only prediction asks whether technical variables alone can predict clusters."
    )
    lines.append(
        "- Published subtype adjusted tests ask whether cluster differences in ALS subtype scores remain after technical adjustment."
    )
    lines.append("")
    if not stability.empty:
        lines.append("Clustering stability summary:")
        lines.append(stability.to_csv(index=False))
    if not prediction_summary.empty:
        lines.append("Technical-only prediction summary:")
        lines.append(prediction_summary.to_csv(index=False))
    if not subtype_results.empty:
        lines.append("Published subtype score tests after technical adjustment:")
        lines.append(subtype_results.to_csv(index=False))
    else:
        lines.append(
            "Published subtype score tests were skipped if no sample-level subtype score file was detected."
        )
    (OUT_DIR / "README_interpretation_guide.txt").write_text("\n".join(lines))


def main() -> None:
    warnings.filterwarnings("ignore")
    print("Loading prior GSVA matrix, metadata, and original k=7 labels...")
    X_path, metadata, original_labels = load_inputs()
    print(f"Loaded {X_path.shape[0]} samples x {X_path.shape[1]} Reactome pathways.")

    print("Building technical/sample-quality design matrix...")
    covariate_info = infer_available_technical_covariates(metadata)
    print(covariate_info)
    X_tech = build_technical_design_matrix(
        metadata, covariate_info, prefix="core_technical"
    )
    print(
        f"Technical design matrix: {X_tech.shape[0]} samples x {X_tech.shape[1]} encoded features."
    )

    print("Testing technical covariates-only prediction of original cluster labels...")
    prediction_summary, prediction_null = metadata_only_prediction_from_design(
        X_tech, original_labels
    )

    print("Recomputing fast unadjusted clustering from the original GSVA matrix...")
    recomputed_labels, pc_unadjusted, unadjusted_metrics = cluster_from_pathway_matrix(
        X_path, "recomputed_unadjusted_gsva"
    )

    print("Residualizing GSVA matrix for technical/sample-quality covariates only...")
    X_resid = residualize_matrix(X_path, X_tech, "core_technical")

    print("Clustering technical-residualized GSVA matrix...")
    adjusted_labels, pc_adjusted, adjusted_metrics = cluster_from_pathway_matrix(
        X_resid, "technical_adjusted_gsva"
    )

    print("Comparing original, recomputed, and technical-adjusted cluster labels...")
    stability = compare_clusterings(
        original_labels, recomputed_labels, adjusted_labels, "technical_adjusted_labels"
    )
    stability.to_csv(
        OUT_DIR / "technical_adjusted_clustering_stability_summary.csv", index=False
    )
    pd.concat([unadjusted_metrics, adjusted_metrics], ignore_index=True).to_csv(
        OUT_DIR / "technical_adjusted_clustering_internal_metrics.csv", index=False
    )

    plot_crosstab_heatmap(
        OUT_DIR / "crosstab_original_vs_technical_adjusted_labels_k7.csv",
        OUT_DIR / "figure_original_vs_technical_adjusted_cluster_crosstab.png",
        "Original k=7 clusters vs technical-adjusted clusters",
    )
    plot_prediction_null(prediction_summary, prediction_null)

    print(
        "Testing published ALS subtype scores after technical adjustment, if sample-level score file is available..."
    )
    subtype_results, subtype_residual_summary = run_subtype_score_adjusted_tests(
        metadata=metadata,
        X_tech=X_tech,
        original_labels=original_labels,
        adjusted_labels=adjusted_labels,
    )

    write_readme(stability, prediction_summary, subtype_results)

    print("\nSaved outputs to:")
    print(OUT_DIR)
    print("\nTechnical-adjusted clustering stability summary:")
    print(stability)
    print("\nTechnical covariates-only prediction summary:")
    print(prediction_summary)
    if not subtype_results.empty:
        print("\nPublished subtype score tests after technical adjustment:")
        print(subtype_results)
    else:
        print(
            "\nPublished subtype score tests skipped. See published_subtype_adjusted_tests_SKIPPED.txt if created."
        )


if __name__ == "__main__":
    main()
