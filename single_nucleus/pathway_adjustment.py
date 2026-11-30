"""One-click C1-C7 defining-pathway marker-score sensitivity (corrected).

Place BESIDE deconvolve_cell_types.py in:
  ./single_nucleus/
Then press Run. No flags. This uses the original bulk GSVA and fixed labels.

Corrections from the previous version:
  1. Explicit, locked, exact-name Reactome pathways: NO substring/regex matching.
  2. Reuse the established sample-level Target ALS metadata merge already used in
     the manuscript. Technical covariates are encoded with the SAME missing-data
     strategy as that workflow: continuous variables are median-imputed; categorical
     variables retain Missing as a level and rare levels are collapsed to Other.
     There is NO arbitrary 80% coverage cutoff.
  3. Rank-deficient/duplicate nuisance columns are pruned safely instead of aborting
     the entire analysis.
  4. Preserve equal-donor weighting, 100 one-sample-per-donor draws, full/odd/even
     independently constructed bulk marker-expression scores.

Outputs: results_motor_cortex/cell_type_deconvolution/
         subtype_defining_pathway_robustness_CURATED_TECHNICAL/

IMPORTANT: marker-expression scores are not cell fractions. Subtypes and their
pathways were discovered in these same samples. Descriptive sensitivity only;
no independent validation, cell-composition independence, or causal claims.
"""
from __future__ import annotations

from pathlib import Path
import json
import traceback
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = (
    ROOT
    / "results_motor_cortex"
    / "cell_type_deconvolution"
    / "subtype_defining_pathway_robustness_CURATED_TECHNICAL"
)
AUDIT = (
    ROOT / "results_motor_cortex" / "cell_type_deconvolution" / "marker_signature_audit"
)
# Verified path from the user's existing metadata-covariate analysis script.
# Change ONLY if that original export has been moved on the cluster.
CLINICAL_METADATA_FILE = Path(
    "data/Postmortem_Tissue_Core/"
    "collections.postmortem_tissue_core.als_cases_with_multiple_datasets-export-2026-02-04T23:14:18.273476195Z.csv"
)
REPEATS = 100
SEED = 20260921
MIN_NONMISSING = 30
MIN_CATEGORY_N = 5
MAX_CATEGORICAL_LEVELS = 25
CELL_TYPES = [
    "Excitatory",
    "Inhibitory",
    "Astrocytes",
    "Microglia",
    "Oligodendrocytes",
    "OPCs",
    "Vascular",
]

# Exact GSVA names checked against the user's actual selected_pathways.csv.
# Defined directly from named manuscript program examples, with irrelevant
# keyword hits (meiotic/immunological synapses, viral apoptosis, etc.) EXCLUDED.
CURATED = {
    1: (
        "Inflammatory lipid / membrane",
        ["Biosynthesis of DPAn-6 SPMs", "Inflammasomes", "CASP4 inflammasome assembly"],
    ),
    2: (
        "RNA processing / translation",
        [
            "Peptide chain elongation",
            "Eukaryotic Translation Termination",
            "Nonsense-Mediated Decay (NMD)",
        ],
    ),
    3: (
        "Damage / apoptosis",
        [
            "Activation, translocation and oligomerization of BAX",
            "Apoptosis",
            "Metallothioneins bind metals",
        ],
    ),
    4: (
        "Glial-associated iron / lipid",
        [
            "Defective CP causes aceruloplasminemia (ACERULOP)",
            "Defective SLC40A1 causes hemochromatosis 4 (HFE4) (macrophages)",
            "Glycosphingolipid transport",
        ],
    ),
    5: (
        "Transport / lysosomal remodeling",
        [
            "Organic anion transport by SLC22 transporters",
            "Lysosomal oligosaccharide catabolism",
            "Defective SLC22A5 causes systemic primary carnitine deficiency (CDSP)",
        ],
    ),
    6: (
        "Mitochondrial / oxidative metabolism",
        ["Mitochondrial Fatty Acid Beta-Oxidation", "Propionyl-CoA catabolism"],
    ),
    7: (
        "Neuronal / synaptic signaling",
        [
            "Activation of AMPA receptors",
            "Neuronal System",
            "Transmission across Chemical Synapses",
        ],
    ),
}
# Do not add clinical/genetic outcomes or subtype-derived scores as covariates.
# These are predeclared technical/sample-handling covariates in the known export.
TECH_CATEGORICAL = (
    "sequencing_type",
    "prep",
    "platform",
    "site_sample_collected",
    "site_specimen_collected",
)
TECH_NUMERIC = ("post_mortem_interval_in_hours", "ph")


def normalize_id(x):
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "na", "n/a", "unknown"}:
        return ""
    # CSVs sometimes coerce purely numeric identifiers to floating-point.
    return re.sub(r"^(\d+)\.0$", r"\1", s)


def clean_missing(s):
    v = s.astype("string").str.strip()
    return v.mask(
        v.str.lower().isin(["", "nan", "none", "na", "n/a", "unknown", "null"])
    )


def load_technical(meta):
    """Load technical covariates using the SAME sample-level merge already used
    in the manuscript metadata analysis.

    Priority:
      1) Reuse metadata_joined_to_k7_clusters.csv produced by the established
         metadata_covariate_analysis_gsva_clinical_nonregion.py workflow.
      2) If that file is absent, import that established script and reuse its
         merge_external_metadata() function on the current 600 samples.

    We intentionally do NOT require data_file_id to be unique. In the Target ALS
    export it can recur across rows/samples, so treating it as a globally unique
    sample key was the bug in the previous version.
    """
    samples = pd.Index(meta.index.astype(str), name="sample_id")
    preferred = (
        ROOT
        / "results_motor_cortex"
        / "metadata_covariate_analysis_clinical_nonregion"
        / "metadata_joined_to_k7_clusters.csv"
    )

    def _extract_from_merged(frame, source_label):
        frame = frame.copy()
        if "sample_id" not in frame.columns:
            return None, None
        frame["sample_id"] = frame["sample_id"].astype(str).str.strip()
        frame = frame[frame["sample_id"] != ""]
        if frame.empty:
            return None, None

        # The established metadata workflow writes one row per clustered sample.
        # If duplicates exist, accept them only when the technical values agree.
        out = pd.DataFrame(index=samples)
        audit = []
        any_found = False

        for field in (*TECH_CATEGORICAL, *TECH_NUMERIC):
            candidates = [f"clinical__{field}", field]
            src_col = next((c for c in candidates if c in frame.columns), None)
            if src_col is None:
                audit.append(
                    {
                        "covariate": field,
                        "status": f"absent_from_{source_label}",
                        "coverage": 0.0,
                        "ambiguous_file_ids": 0,
                        "unique_values": 0,
                    }
                )
                continue

            tmp = frame[["sample_id", src_col]].copy()
            tmp[src_col] = clean_missing(tmp[src_col])
            conflicts = tmp.groupby("sample_id")[src_col].nunique(dropna=True)
            ambiguous = set(conflicts.index[conflicts > 1])
            if ambiguous:
                tmp.loc[tmp["sample_id"].isin(ambiguous), src_col] = pd.NA

            safe = tmp.groupby("sample_id")[src_col].agg(
                lambda x: x.dropna().iloc[0] if x.notna().any() else pd.NA
            )
            aligned = samples.to_series(index=samples).map(safe)
            aligned.index = samples
            out[field] = aligned
            any_found = any_found or aligned.notna().any()
            audit.append(
                {
                    "covariate": field,
                    "status": source_label,
                    "coverage": float(aligned.notna().mean()),
                    "ambiguous_file_ids": int(len(ambiguous)),
                    "unique_values": int(aligned.nunique(dropna=True)),
                }
            )

        if not any_found:
            return None, None
        return out, pd.DataFrame(audit)

    # 1) Reuse the already-merged sample-level metadata from the manuscript run.
    if preferred.is_file():
        merged = pd.read_csv(preferred, low_memory=False)
        tech, audit = _extract_from_merged(merged, "prior_manuscript_metadata_merge")
        if tech is not None:
            print("Technical metadata source:", preferred, flush=True)
            return tech, audit

    # 2) Reuse the exact established merge code if its script is available.
    established_script = ROOT / "metadata_analysis" / "prepare_metadata.py"
    if established_script.is_file():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "existing_metadata_merge", established_script
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        base = pd.DataFrame(
            {
                "sample_id": samples,
                "patient_id": meta.loc[samples, "donor"].astype(str).to_numpy(),
                "data_file_id": meta.loc[samples, "data_file_id"]
                .astype(str)
                .to_numpy(),
                "tissue": meta.loc[samples, "tissue"].astype(str).to_numpy(),
            }
        )
        merged = mod.merge_external_metadata(base)
        tech, audit = _extract_from_merged(
            merged, "established_metadata_merge_function"
        )
        if tech is not None:
            print(
                "Technical metadata source: established metadata merge function",
                flush=True,
            )
            return tech, audit

    raise RuntimeError(
        "Could not obtain sample-level technical covariates using the established metadata "
        "workflow. Expected either:\n"
        f"  {preferred}\n"
        "or:\n"
        f"  {established_script}\n"
        "Do not fall back to a data_file_id-only join, because data_file_id is not a unique "
        "sample identifier in this cohort."
    )


def base_design(meta):
    """Intercept plus tissue dummy variables, with no redundant intercept."""
    tissue = clean_missing(meta.tissue).fillna("Missing").astype(str)
    dummies = pd.get_dummies(tissue, prefix="tissue", drop_first=True, dtype=float)
    result = pd.DataFrame({"intercept": np.ones(len(meta))}, index=meta.index)
    return pd.concat([result, dummies], axis=1)


def _collapse_rare_categories(series, min_count=MIN_CATEGORY_N):
    """Match the established metadata workflow: missing is retained as a level,
    and genuinely sparse categorical levels are pooled as Other."""
    values = clean_missing(series).fillna("Missing").astype(str)
    counts = values.value_counts(dropna=False)
    rare = set(counts[counts < min_count].index)
    if rare:
        values = values.where(~values.isin(rare), "Other")
    return values


def _add_columns_rank_safe(design, proposed, covariate_name):
    """Add as many proposed columns as are identifiable.

    A whole technical covariate is NOT discarded merely because one of its dummy
    columns is redundant with tissue or another technical factor. Columns are added
    one-by-one only when they increase matrix rank.
    """
    kept = []
    dropped = []
    current = design.copy()
    current_rank = np.linalg.matrix_rank(current.to_numpy(dtype=float))

    for col in proposed.columns:
        x = pd.to_numeric(proposed[col], errors="coerce").astype(float)
        if not np.isfinite(x.to_numpy()).all():
            dropped.append((col, "nonfinite"))
            continue
        if float(x.std(ddof=0)) < 1e-12:
            dropped.append((col, "constant"))
            continue
        trial = pd.concat([current, x.rename(col)], axis=1)
        trial_rank = np.linalg.matrix_rank(trial.to_numpy(dtype=float))
        if trial_rank > current_rank:
            current = trial
            current_rank = trial_rank
            kept.append(col)
        else:
            dropped.append((col, "redundant_or_collinear"))

    return current, kept, dropped


def add_technical(design, tech, audit):
    """Add technical/sample-quality covariates without an arbitrary coverage cutoff.

    This deliberately follows the established manuscript metadata design behavior:
      * require >=30 observed values for a covariate to be considered;
      * continuous: numeric coercion, median imputation, and z-scoring;
      * categorical: Missing is an explicit level; levels with <5 samples collapse
        to Other; dummy-code with one reference level;
      * prune only redundant design columns, never abort because of collinearity.

    Returns a full 600-sample design matrix. The analysis remains a sensitivity
    analysis because technical metadata are incomplete for many samples.
    """
    records = []
    included_covariates = []
    dropped_column_rows = []

    for field in (*TECH_CATEGORICAL, *TECH_NUMERIC):
        if field not in tech.columns:
            records.append(
                {
                    "covariate": field,
                    "included": False,
                    "reason": "absent",
                    "coverage": 0.0,
                    "n_nonmissing": 0,
                    "unique_values": 0,
                    "encoded_columns_proposed": 0,
                    "encoded_columns_kept": 0,
                }
            )
            continue

        raw = tech[field].reindex(design.index)
        observed = clean_missing(raw)
        n_nonmissing = int(observed.notna().sum())
        coverage = float(n_nonmissing / len(raw)) if len(raw) else 0.0
        unique_values = int(observed.nunique(dropna=True))
        reason = None
        proposed = pd.DataFrame(index=design.index)

        if n_nonmissing < MIN_NONMISSING:
            reason = f"fewer than {MIN_NONMISSING} observed samples"

        elif field in TECH_NUMERIC:
            numeric = pd.to_numeric(observed, errors="coerce")
            n_numeric = int(numeric.notna().sum())
            if n_numeric < MIN_NONMISSING or int(numeric.nunique(dropna=True)) < 3:
                reason = "insufficient numeric information"
            else:
                median = float(numeric.median())
                filled = numeric.fillna(median).astype(float)
                sd = float(filled.std(ddof=0))
                if not np.isfinite(sd) or sd < 1e-12:
                    reason = "constant numeric variable"
                else:
                    proposed[field] = (filled - float(filled.mean())) / sd

        else:
            categorical = _collapse_rare_categories(observed)
            n_levels = int(categorical.nunique(dropna=False))
            if n_levels < 2:
                reason = "fewer than 2 encoded levels"
            elif n_levels > MAX_CATEGORICAL_LEVELS:
                reason = f"{n_levels} encoded levels exceeds {MAX_CATEGORICAL_LEVELS}"
            else:
                proposed = pd.get_dummies(
                    categorical, prefix=field, drop_first=True, dtype=float
                )
                proposed.index = design.index

        kept = []
        dropped = []
        if reason is None:
            design, kept, dropped = _add_columns_rank_safe(design, proposed, field)
            if kept:
                included_covariates.append(field)
            else:
                reason = "all encoded columns redundant/constant"

        for col, why in dropped:
            dropped_column_rows.append(
                {"covariate": field, "encoded_column": col, "reason": why}
            )

        records.append(
            {
                "covariate": field,
                "included": bool(kept),
                "reason": reason or "included",
                "coverage": coverage,
                "n_nonmissing": n_nonmissing,
                "unique_values": unique_values,
                "encoded_columns_proposed": int(proposed.shape[1]),
                "encoded_columns_kept": int(len(kept)),
            }
        )

    detail = pd.DataFrame(records)
    if not audit.empty:
        audit_base = audit.copy()
        audit_base = audit_base.rename(
            columns={
                "coverage": "coverage_source",
                "unique_values": "unique_values_source",
            }
        )
    else:
        audit_base = pd.DataFrame({"covariate": detail["covariate"]})
    detail = detail.rename(
        columns={
            "coverage": "coverage_encoded",
            "unique_values": "unique_values_encoded",
        }
    )
    merged = audit_base.merge(detail, on="covariate", how="outer")
    pd.DataFrame(dropped_column_rows).to_csv(
        OUT / "technical_design_columns_dropped.csv", index=False
    )

    # Do not crash the whole analysis if a future dataset lacks technical fields.
    # The output will explicitly identify that the technical sensitivity was
    # unavailable, while still preserving the already-valid tissue+marker model.
    if not included_covariates:
        print(
            "WARNING: no technical covariate contributed an identifiable design column. "
            "Proceeding with tissue+marker sensitivity only; this will be explicit in outputs.",
            flush=True,
        )

    return design, included_covariates, merged


def marker_matrix(samples, cell_types, panel):
    path = AUDIT / f"bulk_marker_scores_{panel}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing prior validated marker scores: {path}")
    frame = pd.read_csv(path, index_col=0)
    frame.index = frame.index.astype(str)
    if frame.index.has_duplicates or not samples.isin(frame.index).all():
        raise ValueError(f"{panel}: marker sample IDs not unique/exactly aligned.")
    if not set(cell_types).issubset(frame.columns):
        raise ValueError(
            f"{panel}: missing marker classes: {set(cell_types)-set(frame)}"
        )
    x = frame.loc[samples, cell_types].to_numpy(float)
    sd = x.std(axis=0, ddof=1)
    if not np.isfinite(x).all() or (sd < 1e-12).any():
        raise ValueError(f"{panel}: nonfinite or constant marker scores.")
    return (x - x.mean(axis=0)) / sd


def exact_pathways(pathway_cols):
    # Strict full-name matching (case-insensitive for technical capitalization only).
    mapping = {}
    for col in pathway_cols:
        key = str(col).strip().casefold()
        if key in mapping:
            raise ValueError(f"Ambiguous duplicated pathway name: {col}")
        mapping[key] = str(col)
    chosen = []
    missing = []
    for sub, (program, names) in CURATED.items():
        for name in names:
            actual = mapping.get(name.strip().casefold())
            if actual is None:
                missing.append(f"C{sub}: {name}")
            else:
                chosen.append((sub, program, actual))
    if missing:
        (OUT / "missing_curated_pathways.txt").write_text("\n".join(missing))
        raise ValueError(
            "Some curated pathways not found EXACTLY in original GSVA. "
            "See missing_curated_pathways.txt; do not substitute by keywords."
        )
    result = pd.DataFrame(chosen, columns=["subtype", "program", "pathway"])
    result.to_csv(OUT / "curated_pathways_LOCKED.csv", index=False)
    return result


def fit_rss_beta(y, design, weights=None):
    if weights is None:
        sw = 1.0
    else:
        sw = np.sqrt(np.asarray(weights, float))
    a = design * sw if np.isscalar(sw) else design * sw[:, None]
    yy = y * sw
    beta = np.linalg.lstsq(a, yy, rcond=None)[0]
    residual = yy - a @ beta
    return float(residual @ residual), beta


def _rank(x, tol=None):
    return int(np.linalg.matrix_rank(np.asarray(x, float), tol=tol))


def comparison(y, is_subtype, nuisance, marker=None, weights=None):
    """Nested-model partial R2 before/after cell-marker adjustment.

    np.linalg.lstsq is intentionally used even if a one-per-donor subset makes one
    nuisance dummy redundant. The subtype term is reported only when it increases
    model rank; otherwise NaNs are returned for that comparison rather than killing
    the full run.
    """
    y = np.asarray(y, float)
    s = np.asarray(is_subtype, float).reshape(-1, 1)
    output = []

    if len(np.unique(s)) < 2:
        return [np.nan, np.nan, np.nan, np.nan]

    for extra in (None, marker):
        d = np.asarray(nuisance, float)
        if extra is not None:
            d = np.column_stack([d, np.asarray(extra, float)])
        augmented = np.column_stack([d, s])

        # A subtype effect is not identifiable if the subtype indicator adds no
        # independent dimension to the nuisance model.
        if _rank(augmented) <= _rank(d):
            output.extend((np.nan, np.nan))
            continue

        r0, _ = fit_rss_beta(y, d, weights)
        r1, b = fit_rss_beta(y, augmented, weights)
        pr2 = max(0.0, (r0 - r1) / r0) if r0 > 1e-12 else np.nan
        output.extend((pr2, float(b[-1])))

    return output  # R2 before, contrast before, R2 after, contrast after


def summarize(df):
    return df.groupby(["analysis", "subtype", "program"], as_index=False).agg(
        n_pathways=("pathway", "size"),
        median_R2_before=("R2_before", "median"),
        median_R2_after=("R2_after", "median"),
        n_R2_decreased=("R2_decreased", "sum"),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stale_error = OUT / "ERROR.txt"
    if stale_error.exists():
        stale_error.unlink()
    print("Output folder:", OUT, flush=True)
    import deconvolve_cell_types as original

    _, _, paths, labels, meta = original.load_bulk(ROOT, original.BULK)
    samples = pd.Index(labels.index.astype(str))
    paths = paths.loc[samples].astype(float)
    labels = labels.loc[samples].astype(int)
    meta = meta.loc[samples].copy()
    if len(samples) != 600 or meta.donor.nunique() != 348:
        raise ValueError(
            f"Unexpected cohort: {len(samples)} samples, {meta.donor.nunique()} donors."
        )
    if not np.isfinite(paths.to_numpy(float)).all() or set(labels.unique()) != set(
        range(1, 8)
    ):
        raise ValueError("Invalid GSVA matrix or fixed subtype labels.")

    selected = exact_pathways(paths.columns)
    tech, tech_audit = load_technical(meta)
    nuisance_df, tech_used, tech_audit = add_technical(
        base_design(meta), tech, tech_audit
    )
    tech_audit.to_csv(OUT / "technical_covariate_audit.csv", index=False)
    nuisance_df.to_csv(
        OUT / "nuisance_design_matrix_tissue_plus_technical.csv", index=True
    )
    print(
        "TECHNICAL COVARIATES ACTUALLY INCLUDED:",
        ", ".join(tech_used) if tech_used else "NONE",
        flush=True,
    )
    print("Nuisance-design columns:", list(nuisance_df.columns), flush=True)

    eligibility = pd.read_csv(AUDIT / "marker_counts_and_eligibility.csv")
    yes = eligibility.score_eligible.astype(str).str.lower().eq("true")
    cell_types = [x for x in CELL_TYPES if x in set(eligibility.loc[yes, "cell_type"])]
    if len(cell_types) < 5:
        raise ValueError("Fewer than 5 validated cell-marker classes.")
    marker = {
        name: marker_matrix(samples, cell_types, name)
        for name in ("full", "odd", "even")
    }
    x = nuisance_df.to_numpy(float)
    rank_rows = []
    for panel_name in ("full", "odd", "even"):
        combined = np.column_stack([x, marker[panel_name]])
        rank_rows.append(
            {
                "panel": panel_name,
                "n_nuisance_columns": int(x.shape[1]),
                "n_marker_columns": int(marker[panel_name].shape[1]),
                "combined_columns": int(combined.shape[1]),
                "combined_rank": int(np.linalg.matrix_rank(combined)),
                "rank_deficiency": int(
                    combined.shape[1] - np.linalg.matrix_rank(combined)
                ),
            }
        )
    pd.DataFrame(rank_rows).to_csv(
        OUT / "marker_plus_nuisance_rank_audit.csv", index=False
    )

    donor = meta.donor.astype(str).to_numpy()
    donor_groups = [np.flatnonzero(donor == d) for d in np.unique(donor)]
    weights = np.zeros(len(samples), dtype=float)
    for idx in donor_groups:
        weights[idx] = 1.0 / len(idx)
    if len(donor_groups) != 348 or not np.all(weights > 0):
        raise ValueError("Repeated donor groups invalid.")
    labels_arr = labels.to_numpy()
    rows = []
    cols = [
        "analysis",
        "subtype",
        "program",
        "pathway",
        "R2_before",
        "contrast_before",
        "R2_after",
        "contrast_after",
    ]
    for panel in ("full", "odd", "even"):
        for equal_donor in (False, True) if panel == "full" else (False,):
            analysis = panel + ("_equal_donor" if equal_donor else "_all_samples")
            w = weights if equal_donor else None
            for sub, program, pathway in selected.itertuples(index=False, name=None):
                vals = comparison(
                    paths[pathway].to_numpy(float),
                    labels_arr == sub,
                    x,
                    marker[panel],
                    w,
                )
                rows.append((analysis, sub, program, pathway, *vals))
            print("Completed:", analysis, flush=True)
    result = pd.DataFrame(rows, columns=cols)
    result["R2_decreased"] = result.R2_after < result.R2_before
    result.to_csv(OUT / "curated_pathway_subtype_vs_rest.csv", index=False)
    summarize(result).to_csv(OUT / "curated_summary_by_subtype.csv", index=False)

    # Draw exactly one original sample per donor, without inventing donor labels.
    rng = np.random.default_rng(SEED)
    replicate_rows = []
    for rep in range(1, REPEATS + 1):
        idx = np.sort(np.array([rng.choice(group) for group in donor_groups]))
        assert len(idx) == 348 and len(set(donor[idx])) == 348
        for sub, program, pathway in selected.itertuples(index=False, name=None):
            vals = comparison(
                paths[pathway].to_numpy(float)[idx],
                labels_arr[idx] == sub,
                x[idx],
                marker["full"][idx],
            )
            replicate_rows.append((rep, sub, program, pathway, *vals))
        if rep % 20 == 0:
            print(f"One-per-donor draws: {rep}/{REPEATS}", flush=True)
    reps = pd.DataFrame(
        replicate_rows,
        columns=[
            "replicate",
            "subtype",
            "program",
            "pathway",
            "R2_before",
            "contrast_before",
            "R2_after",
            "contrast_after",
        ],
    )
    reps.to_csv(OUT / "one_per_donor_CURATED_pathways.csv", index=False)
    per_rep = reps.groupby(["replicate", "subtype", "program"], as_index=False).agg(
        median_R2_before=("R2_before", "median"), median_R2_after=("R2_after", "median")
    )
    donor_summary = per_rep.groupby(["subtype", "program"], as_index=False).agg(
        median_draw_R2_before=("median_R2_before", "median"),
        median_draw_R2_after=("median_R2_after", "median"),
        min_draw_R2_after=("median_R2_after", "min"),
        max_draw_R2_after=("median_R2_after", "max"),
    )
    donor_summary.to_csv(OUT / "one_per_donor_CURATED_summary.csv", index=False)
    (OUT / "READ_ME_FIRST.txt").write_text(
        f"CURATED PATHWAY / TECHNICAL-SCORE SENSITIVITY\n"
        f"Samples {len(samples)}, donors {len(donor_groups)}.\n"
        f"Original fixed subtypes; number of curated pathways {len(selected)}.\n"
        "Technical covariates reused from the established manuscript sample-level metadata merge when available.\n"
        f"Technical covariates ACTUALLY INCLUDED: {tech_used}.\n"
        f"Design columns: {list(nuisance_df.columns)}.\n"
        "Technical covariates use the same missing-data encoding strategy as the established manuscript metadata workflow; redundant columns are pruned and audited.\n"
        "One-sample-per-donor draws are sensitivity ranges, NOT confidence intervals.\n"
        "Cell marker scores measure expression, NOT cell proportions.\n"
        "Original subtypes were defined using these same pathways: in-cohort, post-selection "
        "robustness ONLY; not independent validation or causal/cell-intrinsic evidence.\n"
    )
    (OUT / "SUMMARY.json").write_text(
        json.dumps(
            {
                "n_samples": len(samples),
                "n_donors": len(donor_groups),
                "n_curated_pathways": len(selected),
                "technical_covariates_used": tech_used,
                "n_one_per_donor_draws": REPEATS,
                "n_marker_classes": len(cell_types),
                "output_folder": str(OUT),
            },
            indent=2,
        )
    )
    print("FINISHED. Results:", OUT, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "ERROR.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
