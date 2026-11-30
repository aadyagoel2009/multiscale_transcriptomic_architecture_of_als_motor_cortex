"""
Donor-heldout_validation for ALS motor-cortex subtype architecture.

This script tests whether the pathway-defined k=7 subtype architecture can be
recovered in held-out donors from the same Target ALS motor-cortex cohort.

Design:
  - Features are GSVA/Reactome pathway activity scores only.
  - Donor IDs are used only for train/test splitting, not as model features.
  - Clinical/genetic/technical metadata are not used as model features.
  - Held-out samples are projected onto all training-defined subtype centroids,
    producing a soft centroid-similarity profile and hard top-1/top-2 labels.
  - Performance is evaluated for exact C1-C7 recovery and broader region
    recovery: upper C1/C3, C2, and lower C4-C7.

Default project assumptions match the existing ALS subtype project:
  the repository root
      load_data.py
      prepare_data.py
      results_motor_cortex/labels_k7.csv

Quick code test:
  python heldout_projection.py --self-test --n-splits 5 --n-permutations 3

The self-test writes to results_motor_cortex/held_out_subtype_projection_selftest
unless you explicitly provide --outdir.

Main run:
  python heldout_projection.py --n-splits 20 --n-permutations 20
"""

from __future__ import annotations

import os
import argparse
import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
DEFAULT_OUTDIR = RESULTS_ROOT / "held_out_subtype_projection"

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

SUBTYPE_CLASSES = np.array([1, 2, 3, 4, 5, 6, 7], dtype=int)
REGION_CLASSES = ["Upper_C1_C3", "C2", "Lower_C4_C7"]
REGION_MAP = {
    1: "Upper_C1_C3",
    2: "C2",
    3: "Upper_C1_C3",
    4: "Lower_C4_C7",
    5: "Lower_C4_C7",
    6: "Lower_C4_C7",
    7: "Lower_C4_C7",
}

METRIC_COLUMNS_FOR_SUMMARY = [
    "exact_top1_accuracy",
    "exact_top1_balanced_accuracy",
    "exact_top1_macro_f1",
    "top2_accuracy",
    "region_accuracy",
    "region_balanced_accuracy",
    "region_macro_f1",
    "same_region_fraction",
    "mean_similarity_margin",
]


@dataclass
class ProjectInputs:
    X_pathway: pd.DataFrame
    sample_table: pd.DataFrame
    y_subtype: np.ndarray
    donor_ids: np.ndarray


def clean_key(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def subtype_name(label: int) -> str:
    return f"C{int(label)}"


def subtype_to_region(label: int) -> str:
    return REGION_MAP[int(label)]


def bh_fdr(pvalues: Sequence[float]) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    out = np.full(pvalues.shape, np.nan)
    valid = np.isfinite(pvalues)
    if valid.sum() == 0:
        return out
    p = pvalues[valid]
    order = np.argsort(p)
    ranked = p[order]
    m = len(ranked)
    adjusted_sorted = ranked * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(p)
    adjusted[order] = adjusted_sorted
    out[valid] = adjusted
    return out


def stable_softmax(values: np.ndarray, temperature: float = 0.10) -> np.ndarray:
    """Row-wise softmax. Used as normalized similarity, not calibrated probability."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = values / float(temperature)
    z = z - np.nanmax(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    denom = np.nansum(exp_z, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return exp_z / denom


def cosine_similarity_matrix(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    X_norm = np.linalg.norm(X, axis=1, keepdims=True)
    C_norm = np.linalg.norm(centroids, axis=1, keepdims=True).T
    X_norm[X_norm == 0] = 1.0
    C_norm[C_norm == 0] = 1.0
    return (X @ centroids.T) / (X_norm @ C_norm)


def euclidean_distance_matrix(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - centroids[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def load_cluster_labels(labels_path: Path) -> pd.DataFrame:
    labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError(f"Could not find k=7 labels file: {labels_path}")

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
        if sample_candidates and cluster_candidates:
            out = pd.DataFrame(
                {
                    "sample_id": df[sample_candidates[0]].astype(str),
                    "cluster": pd.to_numeric(
                        df[cluster_candidates[0]], errors="coerce"
                    ),
                }
            )
        elif df.shape[1] >= 2:
            out = pd.DataFrame(
                {
                    "sample_id": df.iloc[:, 0].astype(str),
                    "cluster": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
                }
            )
        else:
            raise ValueError(
                f"Could not parse labels file {labels_path}. Columns found: {list(df.columns)}"
            )

    out = out.dropna(subset=["sample_id", "cluster"]).copy()
    out["sample_id"] = out["sample_id"].map(clean_key)
    out["cluster"] = out["cluster"].astype(int)

    bad = sorted(set(out["cluster"]) - set(SUBTYPE_CLASSES.tolist()))
    if bad:
        raise ValueError(f"Unexpected cluster labels in {labels_path}: {bad}")
    if out["sample_id"].duplicated().any():
        duplicated = (
            out.loc[out["sample_id"].duplicated(), "sample_id"].head(10).tolist()
        )
        raise ValueError(
            f"Duplicate sample IDs in labels file. First examples: {duplicated}"
        )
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
    """Build minimal sample metadata. Only patient_id is needed for grouping splits."""
    df = long_df.copy()
    if "sample_id" not in df.columns:
        required = {"patient_id", "data_file_id"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                "long_df does not contain sample_id and cannot construct it because "
                f"these columns are missing: {sorted(missing)}"
            )
        df["sample_id"] = (
            df["patient_id"].astype(str) + "|" + df["data_file_id"].astype(str)
        )

    cols = [
        c
        for c in ["sample_id", "patient_id", "data_file_id", "tissue"]
        if c in df.columns
    ]
    metadata = df[cols].drop_duplicates().copy()
    metadata["sample_id"] = metadata["sample_id"].map(clean_key)

    if "patient_id" in metadata.columns:
        metadata["patient_id"] = metadata["patient_id"].map(clean_key)
    else:
        metadata["patient_id"] = metadata["sample_id"]

    if "data_file_id" in metadata.columns:
        metadata["data_file_id"] = metadata["data_file_id"].map(clean_key)
    if "tissue" in metadata.columns:
        metadata["motor_region_label"] = metadata["tissue"].map(
            infer_motor_region_label
        )

    return metadata.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)


def load_project_inputs(
    project_root: Path,
    data_dir: Path,
    labels_path: Path,
    outdir: Path,
    use_existing_pathway_matrix: Optional[Path] = None,
) -> ProjectInputs:
    """Load/rebuild pathway matrix and align to k=7 labels and donor IDs."""
    project_root = Path(project_root)
    data_dir = Path(data_dir)
    labels_path = Path(labels_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    print("Loading original k=7 labels...")
    labels_df = load_cluster_labels(labels_path)

    print("Loading/rebuilding Reactome GSVA pathway matrix...")
    if use_existing_pathway_matrix is not None:
        use_existing_pathway_matrix = Path(use_existing_pathway_matrix)
        if not use_existing_pathway_matrix.exists():
            raise FileNotFoundError(
                f"--use-existing-pathway-matrix provided but file does not exist: {use_existing_pathway_matrix}"
            )
        X_path = pd.read_csv(use_existing_pathway_matrix, index_col=0)
        X_path.index = X_path.index.astype(str)
        X_path.columns = X_path.columns.astype(str)
        from load_data import build_data_multiindex_matrix

        long_df, _, _ = build_data_multiindex_matrix(data_dir, TISSUE_FILES)
    else:
        from load_data import build_data_multiindex_matrix
        from prepare_data import prepare_data_for_clustering

        print(f"  Loading motor-cortex count files from: {data_dir}")
        long_df, counts_matrix, _ = build_data_multiindex_matrix(data_dir, TISSUE_FILES)
        print("  Running prepare_data_for_clustering(counts_matrix)...")
        prepared = prepare_data_for_clustering(counts_matrix)
        X_path = prepared.pathway_activity.T.copy()
        X_path.index = X_path.index.astype(str)
        X_path.columns = X_path.columns.astype(str)
        X_path.to_csv(outdir / "reactome_gsva_pathway_matrix_samples_x_pathways.csv")

    print(
        f"Pathway matrix shape before alignment: {X_path.shape[0]} samples x {X_path.shape[1]} pathways"
    )

    print(
        "Building minimal sample table with patient_id used only for donor-held-out splits..."
    )
    base_metadata = make_base_metadata(long_df)
    sample_table = labels_df.merge(base_metadata, on="sample_id", how="left")
    sample_table["sample_id"] = sample_table["sample_id"].astype(str)

    if "patient_id" not in sample_table.columns:
        sample_table["patient_id"] = sample_table["sample_id"]
    else:
        missing_patient = sample_table["patient_id"].isna() | (
            sample_table["patient_id"].astype(str).str.strip() == ""
        )
        if missing_patient.any():
            sample_table.loc[missing_patient, "patient_id"] = sample_table.loc[
                missing_patient, "sample_id"
            ]

    sample_set = set(sample_table["sample_id"].astype(str))
    common_samples = [s for s in X_path.index.astype(str).tolist() if s in sample_set]
    if len(common_samples) < 20:
        raise ValueError(
            "Too few overlapping samples across k=7 labels, donor IDs, and GSVA matrix. "
            f"Only {len(common_samples)} samples overlapped."
        )

    X_path = X_path.loc[common_samples].copy()
    sample_table = sample_table.set_index("sample_id").loc[common_samples].reset_index()

    X_path = X_path.apply(pd.to_numeric, errors="coerce")
    X_path = X_path.replace([np.inf, -np.inf], np.nan)
    X_path = X_path.loc[:, X_path.notna().any(axis=0)].copy()
    if X_path.shape[1] < 10:
        raise ValueError(
            f"Too few usable pathway features after cleaning: {X_path.shape[1]}"
        )

    sample_table["cluster"] = sample_table["cluster"].astype(int)
    sample_table["subtype"] = sample_table["cluster"].map(subtype_name)
    sample_table["region"] = sample_table["cluster"].map(subtype_to_region)
    sample_table.to_csv(
        outdir / "heldout_projection_aligned_sample_table.csv", index=False
    )

    y = sample_table["cluster"].to_numpy(dtype=int)
    donors = sample_table["patient_id"].astype(str).to_numpy()

    print(f"Aligned sample count: {len(sample_table)}")
    print(f"Unique donors: {pd.Series(donors).nunique()}")
    print("Subtype counts:")
    print(sample_table["subtype"].value_counts().sort_index().to_string())
    print("Region counts:")
    print(sample_table["region"].value_counts().reindex(REGION_CLASSES).to_string())

    return ProjectInputs(
        X_pathway=X_path, sample_table=sample_table, y_subtype=y, donor_ids=donors
    )


def generate_donor_heldout_splits(
    y: np.ndarray,
    donor_ids: np.ndarray,
    n_splits: int,
    test_fraction: float,
    seed: int,
    max_attempts: int,
    min_train_per_class: int = 1,
    min_test_per_class: int = 1,
) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Generate repeated donor-held-out train/test splits."""
    if not (0 < test_fraction < 1):
        raise ValueError("test_fraction must be between 0 and 1")

    rng = np.random.default_rng(seed)
    donor_ids = np.asarray(donor_ids).astype(str)
    y = np.asarray(y, dtype=int)
    unique_donors = np.array(sorted(pd.unique(donor_ids)))
    n_test_donors = int(round(len(unique_donors) * test_fraction))
    n_test_donors = max(1, min(len(unique_donors) - 1, n_test_donors))

    splits: List[Tuple[int, np.ndarray, np.ndarray]] = []
    attempts = 0

    while len(splits) < n_splits and attempts < max_attempts:
        attempts += 1
        test_donors = set(
            rng.choice(unique_donors, size=n_test_donors, replace=False).tolist()
        )
        test_mask = np.array([d in test_donors for d in donor_ids], dtype=bool)
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        if train_idx.size == 0 or test_idx.size == 0:
            continue

        train_counts = pd.Series(y[train_idx]).value_counts()
        test_counts = pd.Series(y[test_idx]).value_counts()
        train_ok = all(
            train_counts.get(c, 0) >= min_train_per_class for c in SUBTYPE_CLASSES
        )
        test_ok = all(
            test_counts.get(c, 0) >= min_test_per_class for c in SUBTYPE_CLASSES
        )
        if train_ok and test_ok:
            splits.append((len(splits) + 1, train_idx, test_idx))

    if len(splits) < n_splits:
        raise RuntimeError(
            f"Could only generate {len(splits)} valid donor-held-out splits after {attempts} attempts. "
            "Try lowering --n-splits or adjusting --test-fraction."
        )
    return splits


def make_split_matrices(
    X: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Split-level median imputation and train-only standardization."""
    X_train_df = X.iloc[train_idx].copy()
    X_test_df = X.iloc[test_idx].copy()
    train_medians = X_train_df.median(axis=0, skipna=True).fillna(0.0)
    X_train_df = X_train_df.fillna(train_medians)
    X_test_df = X_test_df.fillna(train_medians)

    train_std = X_train_df.std(axis=0, ddof=0)
    keep = train_std > 0
    X_train_df = X_train_df.loc[:, keep]
    X_test_df = X_test_df.loc[:, keep]
    if X_train_df.shape[1] < 10:
        raise ValueError("Too few non-constant pathway features in a training split.")

    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_scaled = scaler.fit_transform(X_train_df.values.astype(float))
    X_test_scaled = scaler.transform(X_test_df.values.astype(float))
    return X_train_scaled, X_test_scaled


def fit_centroids(X_train_scaled: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    centroids = []
    for cls in SUBTYPE_CLASSES:
        mask = y_train == cls
        if mask.sum() == 0:
            raise ValueError(f"Training split has no samples for class C{cls}")
        centroids.append(X_train_scaled[mask].mean(axis=0))
    return np.vstack(centroids)


def project_to_centroids(
    X_test_scaled: np.ndarray, centroids: np.ndarray, softmax_temperature: float
) -> Dict[str, np.ndarray]:
    cosine = cosine_similarity_matrix(X_test_scaled, centroids)
    distance = euclidean_distance_matrix(X_test_scaled, centroids)
    soft_scores = stable_softmax(cosine, temperature=softmax_temperature)

    order = np.argsort(-cosine, axis=1)
    pred_top1 = SUBTYPE_CLASSES[order[:, 0]]
    pred_top2 = SUBTYPE_CLASSES[order[:, 1]]

    top1_similarity = cosine[np.arange(cosine.shape[0]), order[:, 0]]
    top2_similarity = cosine[np.arange(cosine.shape[0]), order[:, 1]]
    similarity_margin = top1_similarity - top2_similarity

    distance_order = np.argsort(distance, axis=1)
    nearest_distance = distance[np.arange(distance.shape[0]), distance_order[:, 0]]
    second_distance = distance[np.arange(distance.shape[0]), distance_order[:, 1]]
    distance_margin = second_distance - nearest_distance

    return {
        "cosine_similarity": cosine,
        "euclidean_distance": distance,
        "soft_scores": soft_scores,
        "pred_top1": pred_top1,
        "pred_top2": pred_top2,
        "top1_similarity": top1_similarity,
        "top2_similarity": top2_similarity,
        "similarity_margin": similarity_margin,
        "nearest_distance": nearest_distance,
        "second_distance": second_distance,
        "distance_margin": distance_margin,
    }


def compute_metrics(
    y_true: np.ndarray,
    pred_top1: np.ndarray,
    pred_top2: np.ndarray,
    similarity_margin: np.ndarray,
    split_id: int,
    n_train_samples: int,
    n_test_samples: int,
    n_train_donors: int,
    n_test_donors: int,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    pred_top1 = np.asarray(pred_top1, dtype=int)
    pred_top2 = np.asarray(pred_top2, dtype=int)
    true_region = np.array([subtype_to_region(x) for x in y_true])
    pred_region = np.array([subtype_to_region(x) for x in pred_top1])
    top2_correct = np.array(
        [true in {p1, p2} for true, p1, p2 in zip(y_true, pred_top1, pred_top2)],
        dtype=bool,
    )
    same_region = true_region == pred_region

    return {
        "split": int(split_id),
        "n_train_samples": int(n_train_samples),
        "n_test_samples": int(n_test_samples),
        "n_train_donors": int(n_train_donors),
        "n_test_donors": int(n_test_donors),
        "exact_top1_accuracy": float(accuracy_score(y_true, pred_top1)),
        "exact_top1_balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred_top1)
        ),
        "exact_top1_macro_f1": float(
            f1_score(
                y_true,
                pred_top1,
                labels=SUBTYPE_CLASSES,
                average="macro",
                zero_division=0,
            )
        ),
        "top2_accuracy": float(top2_correct.mean()),
        "region_accuracy": float(accuracy_score(true_region, pred_region)),
        "region_balanced_accuracy": float(
            balanced_accuracy_score(true_region, pred_region)
        ),
        "region_macro_f1": float(
            f1_score(
                true_region,
                pred_region,
                labels=REGION_CLASSES,
                average="macro",
                zero_division=0,
            )
        ),
        "same_region_fraction": float(same_region.mean()),
        "mean_similarity_margin": float(np.mean(similarity_margin)),
        "median_similarity_margin": float(np.median(similarity_margin)),
    }


def build_prediction_rows(
    sample_table: pd.DataFrame,
    test_idx: np.ndarray,
    y_true: np.ndarray,
    projection: Dict[str, np.ndarray],
    split_id: int,
    train_idx: np.ndarray,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    test_samples = sample_table.iloc[test_idx].reset_index(drop=True)
    train_donors = set(sample_table.iloc[train_idx]["patient_id"].astype(str))
    test_donors = set(test_samples["patient_id"].astype(str))
    overlap = train_donors.intersection(test_donors)
    if overlap:
        raise RuntimeError(
            f"Donor leakage detected in split {split_id}: {sorted(list(overlap))[:5]}"
        )

    cosine = projection["cosine_similarity"]
    distance = projection["euclidean_distance"]
    soft_scores = projection["soft_scores"]
    pred_top1 = projection["pred_top1"]
    pred_top2 = projection["pred_top2"]

    for i, row in test_samples.iterrows():
        true_label = int(y_true[i])
        p1 = int(pred_top1[i])
        p2 = int(pred_top2[i])
        out: Dict[str, object] = {
            "split": int(split_id),
            "sample_id": row["sample_id"],
            "patient_id": row["patient_id"],
            "true_subtype": subtype_name(true_label),
            "pred_top1_subtype": subtype_name(p1),
            "pred_top2_subtype": subtype_name(p2),
            "true_region": subtype_to_region(true_label),
            "pred_top1_region": subtype_to_region(p1),
            "top1_exact_correct": bool(true_label == p1),
            "top2_contains_true": bool(true_label in {p1, p2}),
            "top1_same_region": bool(
                subtype_to_region(true_label) == subtype_to_region(p1)
            ),
            "top1_similarity": float(projection["top1_similarity"][i]),
            "top2_similarity": float(projection["top2_similarity"][i]),
            "similarity_margin": float(projection["similarity_margin"][i]),
            "nearest_distance": float(projection["nearest_distance"][i]),
            "second_distance": float(projection["second_distance"][i]),
            "distance_margin": float(projection["distance_margin"][i]),
        }
        if "tissue" in row.index:
            out["tissue"] = row["tissue"]
        if "motor_region_label" in row.index:
            out["motor_region_label"] = row["motor_region_label"]
        for j, cls in enumerate(SUBTYPE_CLASSES):
            cname = subtype_name(int(cls))
            out[f"cosine_similarity_{cname}"] = float(cosine[i, j])
            out[f"euclidean_distance_{cname}"] = float(distance[i, j])
            out[f"soft_similarity_score_{cname}"] = float(soft_scores[i, j])
        rows.append(out)
    return rows


def run_projection_across_splits(
    X: pd.DataFrame,
    sample_table: pd.DataFrame,
    y: np.ndarray,
    donor_ids: np.ndarray,
    splits: List[Tuple[int, np.ndarray, np.ndarray]],
    softmax_temperature: float,
    collect_predictions: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: List[Dict[str, float]] = []
    prediction_rows: List[Dict[str, object]] = []

    for split_id, train_idx, test_idx in splits:
        X_train_scaled, X_test_scaled = make_split_matrices(X, train_idx, test_idx)
        y_train = y[train_idx]
        y_test = y[test_idx]
        centroids = fit_centroids(X_train_scaled, y_train)
        projection = project_to_centroids(X_test_scaled, centroids, softmax_temperature)
        n_train_donors = len(set(donor_ids[train_idx].astype(str)))
        n_test_donors = len(set(donor_ids[test_idx].astype(str)))

        metric_rows.append(
            compute_metrics(
                y_true=y_test,
                pred_top1=projection["pred_top1"],
                pred_top2=projection["pred_top2"],
                similarity_margin=projection["similarity_margin"],
                split_id=split_id,
                n_train_samples=len(train_idx),
                n_test_samples=len(test_idx),
                n_train_donors=n_train_donors,
                n_test_donors=n_test_donors,
            )
        )

        if collect_predictions:
            prediction_rows.extend(
                build_prediction_rows(
                    sample_table, test_idx, y_test, projection, split_id, train_idx
                )
            )

    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def run_permutation_null(
    X: pd.DataFrame,
    sample_table: pd.DataFrame,
    y: np.ndarray,
    donor_ids: np.ndarray,
    splits: List[Tuple[int, np.ndarray, np.ndarray]],
    n_permutations: int,
    seed: int,
    softmax_temperature: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 100000)
    rows: List[Dict[str, object]] = []
    if n_permutations <= 0:
        return pd.DataFrame()

    for perm in range(1, n_permutations + 1):
        print(f"  permutation {perm}/{n_permutations}", flush=True)
        y_perm = rng.permutation(y)
        valid_splits: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for split_id, train_idx, test_idx in splits:
            train_counts = pd.Series(y_perm[train_idx]).value_counts()
            test_counts = pd.Series(y_perm[test_idx]).value_counts()
            train_ok = all(train_counts.get(c, 0) >= 1 for c in SUBTYPE_CLASSES)
            test_ok = all(test_counts.get(c, 0) >= 1 for c in SUBTYPE_CLASSES)
            if train_ok and test_ok:
                valid_splits.append((split_id, train_idx, test_idx))

        if not valid_splits:
            rows.append({"permutation": perm, "n_valid_splits": 0})
            continue

        perm_metrics, _ = run_projection_across_splits(
            X=X,
            sample_table=sample_table,
            y=y_perm,
            donor_ids=donor_ids,
            splits=valid_splits,
            softmax_temperature=softmax_temperature,
            collect_predictions=False,
        )
        row: Dict[str, object] = {
            "permutation": perm,
            "n_valid_splits": int(len(valid_splits)),
        }
        for metric in METRIC_COLUMNS_FOR_SUMMARY:
            row[f"mean_{metric}"] = float(perm_metrics[metric].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_metrics(
    observed_metrics: pd.DataFrame, permutation_null: pd.DataFrame
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for metric in METRIC_COLUMNS_FOR_SUMMARY:
        obs_mean = float(observed_metrics[metric].mean())
        row: Dict[str, object] = {
            "metric": metric,
            "observed_mean": obs_mean,
            "observed_sd": float(observed_metrics[metric].std(ddof=1)),
            "observed_median": float(observed_metrics[metric].median()),
            "observed_min": float(observed_metrics[metric].min()),
            "observed_max": float(observed_metrics[metric].max()),
            "n_splits": int(observed_metrics.shape[0]),
        }
        null_col = f"mean_{metric}"
        if not permutation_null.empty and null_col in permutation_null.columns:
            null_values = permutation_null[null_col].dropna()
            row["null_mean"] = float(null_values.mean()) if len(null_values) else np.nan
            row["null_sd"] = (
                float(null_values.std(ddof=1)) if len(null_values) > 1 else np.nan
            )
            row["n_permutations"] = int(len(null_values))
            row["empirical_p_value_vs_permuted_labels"] = (
                float((1 + (null_values >= obs_mean).sum()) / (len(null_values) + 1))
                if len(null_values)
                else np.nan
            )
        else:
            row["null_mean"] = np.nan
            row["null_sd"] = np.nan
            row["n_permutations"] = 0
            row["empirical_p_value_vs_permuted_labels"] = np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["empirical_p_fdr_bh"] = bh_fdr(
        summary["empirical_p_value_vs_permuted_labels"].values
    )
    return summary


def row_fraction_table(counts: pd.DataFrame) -> pd.DataFrame:
    denom = counts.sum(axis=1).replace(0, np.nan)
    return counts.div(denom, axis=0)


def write_confusion_tables(predictions: pd.DataFrame, outdir: Path) -> None:
    subtype_order = [subtype_name(c) for c in SUBTYPE_CLASSES]
    subtype_counts = pd.crosstab(
        predictions["true_subtype"], predictions["pred_top1_subtype"]
    ).reindex(index=subtype_order, columns=subtype_order, fill_value=0)
    subtype_frac = row_fraction_table(subtype_counts)
    subtype_counts.to_csv(outdir / "confusion_matrix_subtype_counts.csv")
    subtype_frac.to_csv(outdir / "confusion_matrix_subtype_row_fraction.csv")

    region_counts = pd.crosstab(
        predictions["true_region"], predictions["pred_top1_region"]
    ).reindex(index=REGION_CLASSES, columns=REGION_CLASSES, fill_value=0)
    region_frac = row_fraction_table(region_counts)
    region_counts.to_csv(outdir / "confusion_matrix_region_counts.csv")
    region_frac.to_csv(outdir / "confusion_matrix_region_row_fraction.csv")


def plot_confusion_heatmap(
    table: pd.DataFrame, out_path: Path, title: str, value_format: str = ".2f"
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(table.values, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_yticklabels(table.index)
    ax.set_xlabel("Projected label")
    ax.set_ylabel("Original consensus label")
    ax.set_title(title)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            val = table.iloc[i, j]
            text = (
                format(float(val), value_format)
                if isinstance(val, (float, np.floating))
                else str(val)
            )
            ax.text(j, i, text, ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_metric_distributions(observed_metrics: pd.DataFrame, outdir: Path) -> None:
    metrics_to_plot = [
        "exact_top1_balanced_accuracy",
        "top2_accuracy",
        "region_balanced_accuracy",
        "same_region_fraction",
    ]
    data = [observed_metrics[m].dropna().values for m in metrics_to_plot]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, labels=metrics_to_plot, vert=True)
    ax.set_ylabel("Held-out split performance")
    ax.set_title("Donor-heldout_validation performance")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(outdir / "figure_heldout_projection_metric_distributions.png", dpi=300)
    plt.close(fig)


def plot_permutation_nulls(
    summary: pd.DataFrame, permutation_null: pd.DataFrame, outdir: Path
) -> None:
    if permutation_null.empty:
        return
    for metric in [
        "exact_top1_balanced_accuracy",
        "top2_accuracy",
        "region_balanced_accuracy",
    ]:
        null_col = f"mean_{metric}"
        if null_col not in permutation_null.columns:
            continue
        obs = summary.loc[summary["metric"] == metric, "observed_mean"]
        if obs.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(permutation_null[null_col].dropna().values, bins=30)
        ax.axvline(float(obs.iloc[0]), linestyle="--", linewidth=2)
        ax.set_xlabel(f"Permutation mean {metric}")
        ax.set_ylabel("Permutation count")
        ax.set_title(f"Permutation null: {metric}")
        fig.tight_layout()
        fig.savefig(
            outdir / f"figure_permutation_null_{safe_filename(metric)}.png", dpi=300
        )
        plt.close(fig)


def make_figures(outdir: Path) -> None:
    subtype_frac_path = outdir / "confusion_matrix_subtype_row_fraction.csv"
    region_frac_path = outdir / "confusion_matrix_region_row_fraction.csv"
    if subtype_frac_path.exists():
        subtype_frac = pd.read_csv(subtype_frac_path, index_col=0)
        plot_confusion_heatmap(
            subtype_frac,
            outdir / "figure_confusion_matrix_subtype_row_fraction.png",
            "Held-out projection: C1-C7 row-normalized confusion",
            value_format=".2f",
        )
    if region_frac_path.exists():
        region_frac = pd.read_csv(region_frac_path, index_col=0)
        plot_confusion_heatmap(
            region_frac,
            outdir / "figure_confusion_matrix_region_row_fraction.png",
            "Held-out projection: region row-normalized confusion",
            value_format=".2f",
        )


def write_run_config(args: argparse.Namespace, outdir: Path) -> None:
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with (outdir / "run_config.json").open("w") as f:
        json.dump(config, f, indent=2, sort_keys=True)


def run_heldout_projection(
    X: pd.DataFrame,
    sample_table: pd.DataFrame,
    y: np.ndarray,
    donor_ids: np.ndarray,
    outdir: Path,
    n_splits: int,
    test_fraction: float,
    seed: int,
    max_split_attempts: int,
    n_permutations: int,
    softmax_temperature: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating donor-held-out splits...")
    splits = generate_donor_heldout_splits(
        y=y,
        donor_ids=donor_ids,
        n_splits=n_splits,
        test_fraction=test_fraction,
        seed=seed,
        max_attempts=max_split_attempts,
        min_train_per_class=1,
        min_test_per_class=1,
    )

    split_rows: List[Dict[str, object]] = []
    for split_id, train_idx, test_idx in splits:
        split_rows.append(
            {
                "split": int(split_id),
                "n_train_samples": int(len(train_idx)),
                "n_test_samples": int(len(test_idx)),
                "n_train_donors": int(pd.Series(donor_ids[train_idx]).nunique()),
                "n_test_donors": int(pd.Series(donor_ids[test_idx]).nunique()),
                "train_subtype_counts": json.dumps(
                    {
                        subtype_name(k): int(v)
                        for k, v in pd.Series(y[train_idx])
                        .value_counts()
                        .sort_index()
                        .items()
                    }
                ),
                "test_subtype_counts": json.dumps(
                    {
                        subtype_name(k): int(v)
                        for k, v in pd.Series(y[test_idx])
                        .value_counts()
                        .sort_index()
                        .items()
                    }
                ),
            }
        )
    pd.DataFrame(split_rows).to_csv(
        outdir / "heldout_projection_split_summary.csv", index=False
    )

    print("Running observed donor-heldout_validation...")
    observed_metrics, predictions = run_projection_across_splits(
        X=X,
        sample_table=sample_table,
        y=y,
        donor_ids=donor_ids,
        splits=splits,
        softmax_temperature=softmax_temperature,
        collect_predictions=True,
    )
    observed_metrics.to_csv(
        outdir / "heldout_projection_split_metrics.csv", index=False
    )
    predictions.to_csv(
        outdir / "heldout_projection_sample_predictions.csv", index=False
    )
    write_confusion_tables(predictions, outdir)

    print("Running permutation null...")
    permutation_null = run_permutation_null(
        X=X,
        sample_table=sample_table,
        y=y,
        donor_ids=donor_ids,
        splits=splits,
        n_permutations=n_permutations,
        seed=seed,
        softmax_temperature=softmax_temperature,
    )
    permutation_null.to_csv(
        outdir / "heldout_projection_permutation_null.csv", index=False
    )

    summary = summarize_metrics(observed_metrics, permutation_null)
    summary.to_csv(outdir / "heldout_projection_summary.csv", index=False)

    print("Creating figures...")
    plot_metric_distributions(observed_metrics, outdir)
    plot_permutation_nulls(summary, permutation_null, outdir)
    make_figures(outdir)

    print("\nDone. Outputs written to:")
    print(outdir)
    print("\nMain summary:")
    display_cols = [
        "metric",
        "observed_mean",
        "observed_sd",
        "null_mean",
        "empirical_p_value_vs_permuted_labels",
        "empirical_p_fdr_bh",
    ]
    print(summary[display_cols].to_string(index=False))
    return observed_metrics, predictions, summary


def make_synthetic_inputs(seed: int = 123) -> ProjectInputs:
    """Synthetic data for code testing only."""
    rng = np.random.default_rng(seed)
    n_features = 120
    samples_per_class = {1: 36, 2: 28, 3: 34, 4: 32, 5: 45, 6: 36, 7: 48}

    upper_anchor = rng.normal(0, 1, n_features)
    c2_anchor = rng.normal(0, 1, n_features)
    lower_anchor = rng.normal(0, 1, n_features)
    subtype_offsets = {
        1: upper_anchor + rng.normal(0, 0.4, n_features),
        3: upper_anchor + rng.normal(0, 0.4, n_features),
        2: c2_anchor + rng.normal(0, 0.4, n_features),
        4: lower_anchor + rng.normal(0, 0.4, n_features),
        5: lower_anchor + rng.normal(0, 0.4, n_features),
        6: lower_anchor + rng.normal(0, 0.4, n_features),
        7: lower_anchor + rng.normal(0, 0.4, n_features),
    }

    X_rows: List[np.ndarray] = []
    sample_rows: List[Dict[str, object]] = []
    y: List[int] = []
    donor_ids: List[str] = []
    donor_counter = 1
    sample_counter = 1

    for cls in SUBTYPE_CLASSES:
        n = samples_per_class[int(cls)]
        for _ in range(n):
            donor_id = f"D{donor_counter:04d}"
            donor_counter += 1
            repeat = 2 if rng.random() < 0.18 else 1
            for _r in range(repeat):
                sample_id = f"S{sample_counter:05d}"
                sample_counter += 1
                X_rows.append(
                    subtype_offsets[int(cls)] + rng.normal(0, 0.9, n_features)
                )
                sample_rows.append(
                    {
                        "sample_id": sample_id,
                        "patient_id": donor_id,
                        "cluster": int(cls),
                        "subtype": subtype_name(int(cls)),
                        "region": subtype_to_region(int(cls)),
                    }
                )
                y.append(int(cls))
                donor_ids.append(donor_id)

    X = pd.DataFrame(
        np.vstack(X_rows),
        index=[r["sample_id"] for r in sample_rows],
        columns=[f"Reactome_pathway_{i:03d}" for i in range(1, n_features + 1)],
    )
    return ProjectInputs(
        X_pathway=X,
        sample_table=pd.DataFrame(sample_rows),
        y_subtype=np.asarray(y, dtype=int),
        donor_ids=np.asarray(donor_ids).astype(str),
    )


def run_self_test(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print("Running synthetic self-test...")
    inputs = make_synthetic_inputs(seed=args.seed)
    observed_metrics, predictions, summary = run_heldout_projection(
        X=inputs.X_pathway,
        sample_table=inputs.sample_table,
        y=inputs.y_subtype,
        donor_ids=inputs.donor_ids,
        outdir=outdir,
        n_splits=args.n_splits,
        test_fraction=args.test_fraction,
        seed=args.seed,
        max_split_attempts=args.max_split_attempts,
        n_permutations=args.n_permutations,
        softmax_temperature=args.softmax_temperature,
    )
    if predictions.empty:
        raise AssertionError("Self-test failed: no predictions were produced.")
    if observed_metrics.empty:
        raise AssertionError("Self-test failed: no split metrics were produced.")
    exact_mean = float(
        summary.loc[
            summary["metric"] == "exact_top1_balanced_accuracy", "observed_mean"
        ].iloc[0]
    )
    region_mean = float(
        summary.loc[
            summary["metric"] == "region_balanced_accuracy", "observed_mean"
        ].iloc[0]
    )
    if exact_mean <= 0.20:
        raise AssertionError(
            f"Self-test failed: exact balanced accuracy too low ({exact_mean:.3f})."
        )
    if region_mean <= 0.40:
        raise AssertionError(
            f"Self-test failed: region balanced accuracy too low ({region_mean:.3f})."
        )
    print("\nSelf-test passed.")
    print(f"Synthetic exact balanced accuracy mean: {exact_mean:.3f}")
    print(f"Synthetic region balanced accuracy mean: {region_mean:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run donor-heldout_validation for ALS motor-cortex k=7 architecture."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help=f"ALS subtype project root. Default: {PROJECT_ROOT}",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Target ALS count-file directory. Default: {DATA_DIR}",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=LABELS_PATH,
        help=f"Existing k=7 labels CSV. Default: {LABELS_PATH}",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Output directory. Default: {DEFAULT_OUTDIR}",
    )
    parser.add_argument(
        "--use-existing-pathway-matrix",
        type=Path,
        default=None,
        help="Optional existing samples x pathways CSV to avoid recomputing GSVA. Not used by default.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=20,
        help="Number of repeated donor-held-out splits. Default: 20",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.20,
        help="Fraction of donors held out per split. Default: 0.20",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=20,
        help="Number of label-permutation null runs. Default: 20",
    )
    parser.add_argument("--seed", type=int, default=17, help="Random seed. Default: 17")
    parser.add_argument(
        "--max-split-attempts",
        type=int,
        default=10000,
        help="Maximum attempts to generate valid donor-held-out splits. Default: 2000",
    )
    parser.add_argument(
        "--softmax-temperature",
        type=float,
        default=0.10,
        help="Temperature for normalized centroid-similarity scores. These are not calibrated probabilities. Default: 0.10",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic self-test instead of loading Target ALS project data.",
    )
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore")
    args = parse_args()

    # Keep synthetic test outputs separate from the real analysis outputs unless
    # the user explicitly provides --outdir.
    if args.self_test and Path(args.outdir) == DEFAULT_OUTDIR:
        args.outdir = RESULTS_ROOT / "held_out_subtype_projection_selftest"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_run_config(args, outdir)

    if args.self_test:
        run_self_test(args)
        return

    inputs = load_project_inputs(
        project_root=args.project_root,
        data_dir=args.data_dir,
        labels_path=args.labels_path,
        outdir=outdir,
        use_existing_pathway_matrix=args.use_existing_pathway_matrix,
    )
    run_heldout_projection(
        X=inputs.X_pathway,
        sample_table=inputs.sample_table,
        y=inputs.y_subtype,
        donor_ids=inputs.donor_ids,
        outdir=outdir,
        n_splits=args.n_splits,
        test_fraction=args.test_fraction,
        seed=args.seed,
        max_split_attempts=args.max_split_attempts,
        n_permutations=args.n_permutations,
        softmax_temperature=args.softmax_temperature,
    )


if __name__ == "__main__":
    main()
