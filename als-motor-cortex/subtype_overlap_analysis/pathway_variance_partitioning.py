from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from load_data import build_data_multiindex_matrix
from prepare_data import prepare_data_for_clustering

TISSUE_FILES = [
    "BA4_Motor_Cortex_counts.csv",
    "Cortex_Motor_BA4_counts.csv",
    "Cortex_Motor_Unspecified_counts.csv",
    "Lateral_Motor_Cortex_counts.csv",
    "Medial_Motor_Cortex_counts.csv",
    "Motor_Cortex_counts.csv",
    "Motor_Cortex_Lateral_counts.csv" "Motor_Cortex_Medial_counts.csv",
    "Primary_Motor_Cortex_L_counts.csv",
    "Primary_Motor_Cortex_M_counts.csv",
]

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
PROJECT_DIR = Path.cwd()
LABELS_PATH = PROJECT_DIR / "results_motor_cortex" / "labels_k7.csv"
OUT_DIR = PROJECT_DIR / "results_motor_cortex" / "pathway_variance_partitioning"

PATHWAYS_TO_TEST = [
    "Activation of AMPA receptors",
    "Diseases of mitochondrial beta oxidation",
    "Biosynthesis of DPAn-6 SPMs",
    "Activation, translocation and oligomerization of BAX",
    "Organic anion transport by SLC22 transporters",
]


def load_labels(labels_path: Path) -> pd.Series:
    df = pd.read_csv(labels_path)

    if df.shape[1] >= 2 and str(df.columns[0]).startswith("Unnamed"):
        sample_col = df.columns[0]
        cluster_col = df.columns[1]
        return pd.Series(
            df[cluster_col].astype(int).values,
            index=df[sample_col].astype(str),
            name="cluster",
        )

    possible_sample_cols = [c for c in df.columns if "sample" in str(c).lower()]
    possible_cluster_cols = [c for c in df.columns if "cluster" in str(c).lower()]

    if possible_sample_cols and possible_cluster_cols:
        return pd.Series(
            df[possible_cluster_cols[0]].astype(int).values,
            index=df[possible_sample_cols[0]].astype(str),
            name="cluster",
        )

    raise ValueError(f"Could not parse labels file columns: {list(df.columns)}")


def fit_model(df: pd.DataFrame, formula: str):
    model = smf.ols(formula=formula, data=df).fit()
    return {
        "formula": formula,
        "r2": model.rsquared,
        "adj_r2": model.rsquared_adj,
        "aic": model.aic,
        "bic": model.bic,
        "f_pvalue": model.f_pvalue,
        "df_model": model.df_model,
        "df_resid": model.df_resid,
    }


def classify_pattern(row: pd.Series) -> str:
    r2_cluster = row["r2_cluster_only"]
    r2_pc = row["r2_pc_only"]
    r2_combined = row["r2_combined"]

    # relative comparison
    if r2_cluster >= r2_pc + 0.10:
        base = "mostly discrete"
    elif r2_pc >= r2_cluster + 0.10:
        base = "mostly continuous"
    else:
        base = "mixed"

    # extra gain from combining
    gain_over_best = r2_combined - max(r2_cluster, r2_pc)
    if gain_over_best >= 0.05:
        return f"{base} with added joint structure"
    return base


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {OUT_DIR.resolve()}")

    print("Loading data...")
    long_df, counts_matrix, _ = build_data_multiindex_matrix(DATA_DIR, TISSUE_FILES)

    print("Preparing GSVA matrix...")
    prepared = prepare_data_for_clustering(counts_matrix)
    pathway_activity = prepared.pathway_activity  # pathways x samples

    print("Loading labels...")
    labels = load_labels(LABELS_PATH)

    print("Aligning samples...")
    common_samples = [s for s in labels.index if s in pathway_activity.columns]
    if len(common_samples) == 0:
        raise ValueError(
            "No overlapping samples found between labels and pathway_activity."
        )

    labels = labels.loc[common_samples]
    pathway_activity = pathway_activity.loc[:, common_samples]

    # samples x pathways
    X = pathway_activity.T.copy()

    print("Running PCA...")
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X.values)

    pca = PCA(n_components=2, random_state=123)
    X_pca = pca.fit_transform(X_scaled)

    base_df = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "cluster": labels.loc[X.index].astype(int).values,
        }
    )

    base_df.to_csv(OUT_DIR / "pca_coordinates.csv", index=False)

    print("Explained variance:")
    print(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
    print(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")

    available_pathways = set(pathway_activity.index.astype(str))
    found = [p for p in PATHWAYS_TO_TEST if p in available_pathways]
    missing = [p for p in PATHWAYS_TO_TEST if p not in available_pathways]

    print("\nFound pathways:")
    for p in found:
        print(f"  {p}")

    if missing:
        print("\nMissing pathways:")
        for p in missing:
            print(f"  {p}")

    if not found:
        raise ValueError(
            "None of the requested pathways were found in pathway_activity.index."
        )

    model_rows = []

    for pathway_name in found:
        df = base_df.copy()
        df["pathway_score"] = (
            pathway_activity.loc[pathway_name, df["sample_id"]].astype(float).values
        )

        # cluster as categorical
        model_cluster = fit_model(df, "pathway_score ~ C(cluster)")
        model_pc = fit_model(df, "pathway_score ~ PC1 + PC2")
        model_combined = fit_model(df, "pathway_score ~ C(cluster) + PC1 + PC2")

        row = {
            "pathway": pathway_name,
            "r2_cluster_only": model_cluster["r2"],
            "adj_r2_cluster_only": model_cluster["adj_r2"],
            "aic_cluster_only": model_cluster["aic"],
            "bic_cluster_only": model_cluster["bic"],
            "f_pvalue_cluster_only": model_cluster["f_pvalue"],
            "r2_pc_only": model_pc["r2"],
            "adj_r2_pc_only": model_pc["adj_r2"],
            "aic_pc_only": model_pc["aic"],
            "bic_pc_only": model_pc["bic"],
            "f_pvalue_pc_only": model_pc["f_pvalue"],
            "r2_combined": model_combined["r2"],
            "adj_r2_combined": model_combined["adj_r2"],
            "aic_combined": model_combined["aic"],
            "bic_combined": model_combined["bic"],
            "f_pvalue_combined": model_combined["f_pvalue"],
        }

        row["delta_r2_combined_vs_cluster"] = (
            row["r2_combined"] - row["r2_cluster_only"]
        )
        row["delta_r2_combined_vs_pc"] = row["r2_combined"] - row["r2_pc_only"]
        row["delta_r2_cluster_minus_pc"] = row["r2_cluster_only"] - row["r2_pc_only"]

        row["interpretation"] = classify_pattern(pd.Series(row))
        model_rows.append(row)

    results_df = pd.DataFrame(model_rows)

    results_df = (
        results_df[
            [
                "pathway",
                "r2_cluster_only",
                "adj_r2_cluster_only",
                "r2_pc_only",
                "adj_r2_pc_only",
                "r2_combined",
                "adj_r2_combined",
                "delta_r2_combined_vs_cluster",
                "delta_r2_combined_vs_pc",
                "delta_r2_cluster_minus_pc",
                "f_pvalue_cluster_only",
                "f_pvalue_pc_only",
                "f_pvalue_combined",
                "interpretation",
            ]
        ]
        .sort_values("pathway")
        .reset_index(drop=True)
    )

    out_csv = OUT_DIR / "pathway_variance_partitioning_results.csv"
    results_df.to_csv(out_csv, index=False)

    print("\nVariance partitioning results:")
    print(results_df.round(4).to_string(index=False))
    print(f"\nSaved: {out_csv.resolve()}")


if __name__ == "__main__":
    main()
