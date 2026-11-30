#!/usr/bin/env python3
"""Summarize single-nucleus program scores by donor and cell class."""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_ind

from figure_scripts import figure_03_localization as base

ROOT = base.ROOT
OUT = base.OUT
LOG = logging.getLogger("single_nucleus_full_analysis")
C = [f"C{i}" for i in range(1, 8)]
CONTRASTS = [("ALS", "PN"), ("C9ALS", "PN"), ("ALS", "C9ALS")]
FAMILIES = {
    "Upper_C1_C3": ["C1", "C3"],
    "C2": ["C2"],
    "Lower_C4_C7": ["C4", "C5", "C6", "C7"],
    "Focused_Lower_C5_C7": ["C5", "C6", "C7"],
}
REGION_COLUMNS = list(FAMILIES) + [
    "Lower_minus_Upper",
    "C1_minus_C3",
    "C5_minus_C7",
    "C6_minus_C7",
]


def save_csv(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path


def clean_id(value):
    return base.donor_key(value)


def numeric(series):
    # Accept numeric spreadsheet cells and decimal strings, but never infer units.
    return pd.to_numeric(series, errors="coerce")


def donor_covariates(s01: Path, inventory: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Extract only explicitly named, donor-linked covariates, never guess group."""
    sheets = pd.read_excel(s01, sheet_name=None)
    donor_sheet = next(
        (s for name, s in sheets.items() if "donor" in name.lower()), None
    )
    if donor_sheet is None:
        raise RuntimeError(
            "S01 donor_information sheet is required for donor covariate extraction"
        )
    source = donor_sheet.copy()
    donor_name = base.col(source, ["Donor", "Donor_ID", "DonorID"], "donor in S01")
    sex_name = base.col(source, ["Sex", "sex", "BiologicalSex"], "sex", required=False)
    pmi_name = base.col(
        source,
        ["PMI", "PostmortemInterval", "post_mortem_interval_in_hours"],
        "PMI",
        required=False,
    )
    age_name = base.col(
        source, ["Age_at_death", "AgeAtDeath", "Age"], "age at death", required=False
    )
    df = pd.DataFrame({"donor": source[donor_name].map(clean_id)})
    if sex_name:
        raw = source[sex_name].astype("string").str.upper().str.strip()
        df["sex"] = raw.replace(
            {
                "MALE": "M",
                "FEMALE": "F",
                "UNKNOWN": pd.NA,
                "NONE": pd.NA,
                "NAN": pd.NA,
                "": pd.NA,
            }
        )
        df.loc[~df["sex"].isin(["M", "F"]), "sex"] = pd.NA
    else:
        df["sex"] = pd.NA
    df["pmi"] = numeric(source[pmi_name]) if pmi_name else np.nan
    df["age_at_death"] = numeric(source[age_name]) if age_name else np.nan
    df = df[df.donor.notna()].copy()
    selected = set(inventory["donor"].astype(str))
    df = df[df.donor.isin(selected)]
    cols = ["sex", "pmi", "age_at_death"]
    bad = []
    rows = []
    for donor, records in df.groupby("donor", sort=False):
        result = {"donor": donor}
        for field in cols:
            vals = records[field].dropna().unique()
            if len(vals) > 1:
                bad.append(
                    {"donor": donor, "field": field, "values": list(map(str, vals))}
                )
            result[field] = vals[0] if len(vals) == 1 else np.nan
        rows.append(result)
    if bad:
        save_csv(pd.DataFrame(bad), out / "qc" / "conflicting_donor_covariates.csv")
        raise RuntimeError(
            "S01 has inconsistent donor covariates; inspect qc/conflicting_donor_covariates.csv"
        )
    cov = pd.DataFrame(rows, columns=["donor", *cols])
    missing = sorted(selected - set(cov.donor))
    if missing:
        LOG.warning(
            "%s selected donors absent from S01 covariate table. Their unadjusted results remain eligible.",
            len(missing),
        )
    # Sample-prefix is only a PROXY for processing cohort, NOT verified sequencing batch.
    prefix = inventory[["donor", "sample_id"]].copy()
    prefix["sample_prefix_proxy"] = prefix.sample_id.astype(str).str.extract(
        r"^(\d{6})_", expand=False
    )
    prefix = (
        prefix.groupby("donor")
        .sample_prefix_proxy.agg(
            lambda s: s.dropna().iloc[0]
            if s.dropna().nunique() == 1 and len(s.dropna())
            else pd.NA
        )
        .reset_index()
    )
    cov = (
        inventory[["donor", "group"]]
        .drop_duplicates("donor")
        .merge(cov, on="donor", how="left", validate="one_to_one")
    )
    cov = cov.merge(prefix, on="donor", how="left", validate="one_to_one")
    cov.to_csv(out / "qc" / "donor_covariate_coverage.csv", index=False)
    return cov


def class_scores(sample_type: pd.DataFrame, min_cells: int, out: Path) -> pd.DataFrame:
    """Aggregate cell-type means by observed nucleus counts *within each sample*.

    Average class scores across a donor's samples so donor sampling depth does
    not make individual donors weigh more heavily in statistical comparisons.
    """
    keys = ["sample_id", "donor", "group", "cell_class"]
    pieces = []
    for _, d in sample_type.groupby(keys, sort=False, dropna=False):
        row = {k: d.iloc[0][k] for k in keys}
        row["cell_type"] = "__ALL_TYPES__"
        weights = d.n_nuclei.to_numpy(dtype=float)
        row["n_nuclei"] = int(weights.sum())
        for c in C:
            row[c] = np.average(d[c].to_numpy(dtype=float), weights=weights)
        pieces.append(row)
    sample_class = pd.DataFrame(pieces)
    save_csv(
        sample_class, out / "cell_type_analysis" / "sample_cellclass_mean_scores.csv"
    )
    group = ["donor", "group", "cell_class", "cell_type"]
    donor_class = sample_class.groupby(group, as_index=False)[C].mean()
    cell_counts = sample_class.groupby(group, as_index=False).n_nuclei.sum()
    donor_class = donor_class.merge(cell_counts, on=group, validate="one_to_one")
    save_csv(
        donor_class, out / "cell_type_analysis" / "donor_cellclass_mean_scores.csv"
    )
    return donor_class


def combine_donor_tables(
    donor_types: pd.DataFrame, donor_classes: pd.DataFrame, min_cells: int, out: Path
):
    a = donor_types.copy()
    b = donor_classes.copy()
    a["resolution"] = "cell_type"
    b["resolution"] = "cell_class"
    full = pd.concat([a, b], ignore_index=True)
    full["passes_min_nuclei"] = full.n_nuclei.ge(min_cells)
    save_csv(
        full, out / "cell_type_analysis" / "donor_program_scores_all_resolutions.csv"
    )
    excluded = full.loc[~full.passes_min_nuclei].copy()
    save_csv(excluded, out / "qc" / "donor_populations_below_min_nuclei.csv")
    return full


def standardized_region_scores(full: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Within a cell population, z-score each of seven gene signatures across donors.

    Then average *equally standardized* C1/C3, C2, C4-C7, and C5-C7 scores.
    This is not bulk PCA projection or evidence for temporal transitions.
    """
    qualifying = full[full.passes_min_nuclei].copy()
    rows = []
    scales = []
    keys = ["resolution", "cell_class", "cell_type"]
    for population, data in qualifying.groupby(keys, dropna=False, sort=False):
        row = data.copy()
        for c in C:
            mean = float(data[c].mean())
            std = float(data[c].std(ddof=0))
            scales.append(
                dict(
                    zip(keys, population),
                    program=c,
                    mean=mean,
                    sd=std,
                    n_donors=len(data),
                    status="PASS" if std > 1e-12 else "CONSTANT",
                )
            )
            row[f"Z_{c}"] = (data[c] - mean) / std if std > 1e-12 else np.nan
        for name, members in FAMILIES.items():
            zs = [f"Z_{c}" for c in members]
            row[name] = row[zs].mean(axis=1, skipna=False)
        row["Lower_minus_Upper"] = row.Lower_C4_C7 - row.Upper_C1_C3
        row["C1_minus_C3"] = row.Z_C1 - row.Z_C3
        row["C5_minus_C7"] = row.Z_C5 - row.Z_C7
        row["C6_minus_C7"] = row.Z_C6 - row.Z_C7
        rows.append(row)
    save_csv(pd.DataFrame(scales), out / "qc" / "region_standardization_parameters.csv")
    if not rows:
        raise RuntimeError(
            "No donor cell populations passed minimum nucleus counts. Check QC threshold."
        )
    result = pd.concat(rows, ignore_index=True)
    save_csv(
        result, out / "cell_type_analysis" / "donor_region_and_continuous_scores.csv"
    )
    return result


def welch(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan, np.nan
    diff = float(a.mean() - b.mean())
    s1 = float(a.var(ddof=1) / len(a))
    s2 = float(b.var(ddof=1) / len(b))
    if s1 + s2 <= 0:
        return diff, (1.0 if diff == 0 else np.nan), np.nan, np.nan
    df = (s1 + s2) ** 2 / (s1 * s1 / (len(a) - 1) + s2 * s2 / (len(b) - 1))
    se = math.sqrt(s1 + s2)
    crit = float(student_t.ppf(0.975, df))
    p = float(ttest_ind(a, b, equal_var=False).pvalue)
    return diff, p, diff - crit * se, diff + crit * se


def unadjusted_tests(
    data: pd.DataFrame, features: list, min_donors: int, out: Path, label: str
) -> pd.DataFrame:
    result = []
    keys = ["resolution", "cell_class", "cell_type"]
    for pop, d in data.groupby(keys, sort=True, dropna=False):
        for group_a, group_b in CONTRASTS:
            a = d[d.group == group_a]
            b = d[d.group == group_b]
            for feature in features:
                aa = a[feature].dropna().to_numpy(float)
                bb = b[feature].dropna().to_numpy(float)
                row = dict(
                    zip(keys, pop),
                    contrast=f"{group_a}_vs_{group_b}",
                    program=feature,
                    n_a=len(aa),
                    n_b=len(bb),
                    mean_a=float(aa.mean()) if len(aa) else np.nan,
                    mean_b=float(bb.mean()) if len(bb) else np.nan,
                    effect=np.nan,
                    ci_low=np.nan,
                    ci_high=np.nan,
                    p=np.nan,
                    status="INSUFFICIENT_DONORS",
                )
                if min(len(aa), len(bb)) >= min_donors:
                    eff, p, lo, hi = welch(aa, bb)
                    row.update(
                        effect=eff,
                        p=p,
                        ci_low=lo,
                        ci_high=hi,
                        status="TESTED" if np.isfinite(p) else "NO_VARIANCE",
                    )
                result.append(row)
    df = pd.DataFrame(result)
    apply_fdr(df)
    save_csv(df, out / "disease_comparisons" / f"{label}_donor_welch_tests.csv")
    return df


def apply_fdr(df: pd.DataFrame):
    """FDR per contrast/resolution over all cell populations and programs;
    additionally global FDR over entire output as a conservative reference.
    """
    df["fdr_global"] = base.bh(df.p.to_numpy(dtype=float))
    df["fdr_within_contrast_resolution"] = np.nan
    for _, idx in df.groupby(["contrast", "resolution"]).groups.items():
        df.loc[idx, "fdr_within_contrast_resolution"] = base.bh(
            df.loc[idx, "p"].to_numpy(dtype=float)
        )


def hc3_group_model(
    df: pd.DataFrame, feature: str, min_donors: int, include_batch_proxy: bool = False
) -> dict:
    """Two-group OLS, explicit donor-level complete cases, robust HC3 SE.

    Add group first. Additional covariates are added only if identifiable. If
    covariates are unavailable/unidentifiable the output says so; do NOT relabel
    an unadjusted estimate as covariate-adjusted.
    """
    groups = sorted(df.group.dropna().unique().tolist())
    if len(groups) != 2:
        return dict(status="NOT_TWO_GROUPS")
    # Caller provides A then B encoded by 'group_indicator', preserve order.
    columns = [
        "group_indicator",
        feature,
        "sex",
        "pmi",
        "age_at_death",
        "sample_prefix_proxy",
    ]
    x = df.copy()
    for c in columns:
        if c not in x.columns:
            x[c] = np.nan
    x = x.dropna(subset=[feature, "group_indicator"]).copy()
    if (
        x.group_indicator.sum() < min_donors
        or (1 - x.group_indicator).sum() < min_donors
    ):
        return dict(status="INSUFFICIENT_DONORS")
    # Covariate inclusion policy: sex and PMI are primary; optional age is
    # included only if measured with enough coverage. Sample-prefix is a proxy.
    choices = [
        ("sex", "categorical"),
        ("pmi", "continuous"),
        ("age_at_death", "continuous"),
    ]
    if include_batch_proxy:
        choices.append(("sample_prefix_proxy", "categorical"))
    picked = []
    notes = []
    for name, kind in choices:
        good = x[name].notna().mean()
        unique = x[name].dropna().nunique()
        if good < 0.8 or unique < 2:
            notes.append(f"{name}:missing_or_constant")
        else:
            picked.append((name, kind))
    if not picked:
        return dict(
            status="NO_ESTIMABLE_COVARIATES", covariates="", excluded=";".join(notes)
        )
    x = x.dropna(subset=[name for name, _ in picked]).copy()
    n_a = int(x.group_indicator.sum())
    n_b = int((1 - x.group_indicator).sum())
    if min(n_a, n_b) < min_donors:
        return dict(
            status="INSUFFICIENT_COMPLETE_CASE_DONORS",
            n_a=n_a,
            n_b=n_b,
            covariates="",
            excluded=";".join(notes),
        )
    group = x.group_indicator.to_numpy(float)
    X = np.column_stack([np.ones(len(x)), group])
    included = []
    for name, kind in picked:
        if kind == "continuous":
            values = numeric(x[name]).to_numpy(float)
            vals = (values - values.mean()) / values.std(ddof=0)
            candidates = [(name, vals)] if np.isfinite(vals).all() else []
        else:
            dummy = pd.get_dummies(x[name].astype(str), prefix=name, drop_first=True)
            candidates = list(dummy.items())
        used = False
        for cname, col in candidates:
            candidate = np.asarray(col, dtype=float).reshape(-1, 1)
            proposed = np.column_stack([X, candidate])
            if np.linalg.matrix_rank(proposed) > np.linalg.matrix_rank(X):
                X = proposed
                used = True
            else:
                notes.append(f"{cname}:collinear")
        if used:
            included.append(name)
    if not included:
        return dict(
            status="COVARIATES_COLLINEAR",
            n_a=n_a,
            n_b=n_b,
            covariates="",
            excluded=";".join(notes),
        )
    n, k = X.shape
    if n - k < 3:
        return dict(
            status="INSUFFICIENT_MODEL_DF",
            n_a=n_a,
            n_b=n_b,
            covariates=";".join(included),
            excluded=";".join(notes),
        )
    Y = x[feature].to_numpy(float)
    inv = np.linalg.pinv(X.T @ X)
    beta = inv @ X.T @ Y
    residual = Y - X @ beta
    leverage = np.sum((X @ inv) * X, axis=1)
    if np.any(leverage >= 1 - 1e-8):
        return dict(
            status="HIGH_LEVERAGE_UNSTABLE",
            n_a=n_a,
            n_b=n_b,
            covariates=";".join(included),
            excluded=";".join(notes),
        )
    meat = X.T @ ((residual / (1 - leverage))[:, None] ** 2 * X)
    covariance = inv @ meat @ inv
    se = float(np.sqrt(max(float(covariance[1, 1]), 0.0)))
    if se <= 0 or not np.isfinite(se):
        return dict(
            status="NONESTIMABLE_HC3",
            n_a=n_a,
            n_b=n_b,
            covariates=";".join(included),
            excluded=";".join(notes),
        )
    dfree = n - k
    estimate = float(beta[1])
    pv = float(2 * student_t.sf(abs(estimate / se), df=dfree))
    critical = float(student_t.ppf(0.975, df=dfree))
    return dict(
        status="ADJUSTED_HC3",
        n_a=n_a,
        n_b=n_b,
        effect=estimate,
        se=se,
        ci_low=estimate - critical * se,
        ci_high=estimate + critical * se,
        p=pv,
        covariates=";".join(included),
        excluded=";".join(notes),
        residual_df=dfree,
    )


def adjusted_tests(
    data: pd.DataFrame, features: list, cov: pd.DataFrame, args, out: Path, label: str
):
    df = data.merge(
        cov.drop(columns="group"), on="donor", how="left", validate="many_to_one"
    )
    rows = []
    keys = ["resolution", "cell_class", "cell_type"]
    for pop, d in df.groupby(keys, sort=True, dropna=False):
        for ga, gb in CONTRASTS:
            contrast = d[d.group.isin([ga, gb])].copy()
            contrast["group_indicator"] = contrast.group.eq(ga).astype(int)
            for feature in features:
                result = hc3_group_model(
                    contrast,
                    feature,
                    args.min_donors,
                    include_batch_proxy=args.include_sample_prefix_proxy,
                )
                rows.append(
                    dict(
                        zip(keys, pop),
                        contrast=f"{ga}_vs_{gb}",
                        program=feature,
                        **result,
                    )
                )
    result = pd.DataFrame(rows)
    if "p" not in result:
        result["p"] = np.nan
    apply_fdr(result)
    save_csv(
        result,
        out / "disease_comparisons" / f"{label}_donor_covariate_adjusted_hc3.csv",
    )
    return result


def lodo_sensitivity(
    data: pd.DataFrame, tests: pd.DataFrame, args, out: Path, label: str
):
    rows = []
    # Only test initially estimable contrasts; computations are donor-level.
    for t in tests.itertuples(index=False):
        if t.status != "TESTED":
            continue
        selection = (
            data.resolution.eq(t.resolution)
            & data.cell_class.eq(t.cell_class)
            & data.cell_type.eq(t.cell_type)
        )
        ga, gb = t.contrast.split("_vs_")
        d = data[selection & data.group.isin([ga, gb])][
            ["donor", "group", t.program]
        ].dropna()
        effects = []
        for donor in d.donor.unique():
            cut = d[d.donor.ne(donor)]
            a = cut[cut.group.eq(ga)][t.program].to_numpy(float)
            b = cut[cut.group.eq(gb)][t.program].to_numpy(float)
            if min(len(a), len(b)) < args.min_donors:
                continue
            effects.append(float(a.mean() - b.mean()))
        status = "PASS" if effects else "NOT_ESTIMABLE"
        reference = float(t.effect)
        rows.append(
            dict(
                resolution=t.resolution,
                cell_class=t.cell_class,
                cell_type=t.cell_type,
                contrast=t.contrast,
                program=t.program,
                original_effect=reference,
                n_leave_one_donor_out=len(effects),
                min_effect=min(effects) if effects else np.nan,
                max_effect=max(effects) if effects else np.nan,
                max_abs_effect_change=max(abs(x - reference) for x in effects)
                if effects
                else np.nan,
                fraction_same_direction=(
                    np.mean(np.sign(effects) == np.sign(reference))
                    if effects
                    else np.nan
                ),
                status=status,
            )
        )
    save_csv(
        pd.DataFrame(rows),
        out / "disease_comparisons" / f"{label}_leave_one_donor_out.csv",
    )


def nucleus_threshold_sensitivity(
    data: pd.DataFrame, features: list, args, out: Path, label: str
):
    strict = data[data.n_nuclei.ge(args.sensitivity_min_nuclei)].copy()
    save_csv(strict, out / "qc" / f"{label}_donors_passing_strict_cell_threshold.csv")
    return unadjusted_tests(
        strict, features, args.min_donors, out, f"{label}_strict_cells"
    )


def heatmap(matrix: pd.DataFrame, title: str, path: Path, z_by_program: bool = True):
    if matrix.empty:
        return
    data = matrix.copy()
    if z_by_program:
        # Color gradients only; source scores remain in CSV in original units.
        for c in data.columns:
            sd = data[c].std(ddof=0)
            data[c] = (data[c] - data[c].mean()) / sd if sd > 1e-12 else 0.0
    values = data.to_numpy(dtype=float)
    fig, ax = plt.subplots(
        figsize=(max(9, 0.7 * len(data.columns) + 4), max(4, 0.28 * len(data) + 2))
    )
    image = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-2 if z_by_program else None,
        vmax=2 if z_by_program else None,
    )
    ax.set_xticks(
        range(len(data.columns)), data.columns, rotation=40, ha="right", fontsize=8
    )
    ax.set_yticks(range(len(data.index)), [str(v) for v in data.index], fontsize=7)
    ax.set_title(title)
    fig.colorbar(
        image,
        ax=ax,
        label="Column z-score (display only)" if z_by_program else "Raw program score",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_figures(
    full: pd.DataFrame,
    regions: pd.DataFrame,
    subtype_tests: pd.DataFrame,
    region_tests: pd.DataFrame,
    out: Path,
):
    # Separate class-only and type-only heatmaps for each disease group and pooled donors.
    for resolution in ["cell_class", "cell_type"]:
        d = full[(full.resolution == resolution) & full.passes_min_nuclei]
        for group in ["ALL", "ALS", "C9ALS", "PN"]:
            sel = d if group == "ALL" else d[d.group == group]
            tab = sel.groupby(["cell_class", "cell_type"])[C].mean()
            if len(tab):
                tab.index = [
                    cl if resolution == "cell_class" else f"{cl} | {ty}"
                    for cl, ty in tab.index
                ]
                heatmap(
                    tab,
                    f"{group} {resolution}: donor-level mean subtype scores",
                    out / "figures" / f"{group}_{resolution}_C1_C7_heatmap.png",
                )
    for resolution in ["cell_class", "cell_type"]:
        d = regions[regions.resolution == resolution]
        for group in ["ALL", "ALS", "C9ALS", "PN"]:
            sel = d if group == "ALL" else d[d.group == group]
            tab = sel.groupby(["cell_class", "cell_type"])[REGION_COLUMNS].mean()
            if len(tab):
                tab.index = [
                    cl if resolution == "cell_class" else f"{cl} | {ty}"
                    for cl, ty in tab.index
                ]
                heatmap(
                    tab,
                    f"{group} {resolution}: standardized upper/C2/lower profiles",
                    out / "figures" / f"{group}_{resolution}_region_heatmap.png",
                    z_by_program=False,
                )
    for label, test in [("subtypes", subtype_tests), ("regions", region_tests)]:
        for resolution in ["cell_class", "cell_type"]:
            for ga, gb in CONTRASTS:
                d = test[
                    (test.resolution == resolution) & (test.contrast == f"{ga}_vs_{gb}")
                ]
                if not len(d):
                    continue
                tab = d.pivot_table(
                    index=["cell_class", "cell_type"],
                    columns="program",
                    values="effect",
                    aggfunc="first",
                ).reindex(columns=C if label == "subtypes" else REGION_COLUMNS)
                tab.index = [
                    cl if resolution == "cell_class" else f"{cl} | {ty}"
                    for cl, ty in tab.index
                ]
                if tab.notna().any().any():
                    limit = float(np.nanmax(abs(tab.to_numpy(dtype=float))))
                    fig, ax = plt.subplots(
                        figsize=(
                            max(9, len(tab.columns) * 0.85),
                            max(4, len(tab) * 0.28 + 2),
                        )
                    )
                    im = ax.imshow(
                        tab.to_numpy(dtype=float),
                        cmap="coolwarm",
                        vmin=-limit,
                        vmax=limit,
                        aspect="auto",
                    )
                    ax.set_xticks(
                        range(len(tab.columns)),
                        tab.columns,
                        rotation=40,
                        ha="right",
                        fontsize=8,
                    )
                    ax.set_yticks(range(len(tab)), tab.index, fontsize=7)
                    ax.set_title(
                        f"{ga} − {gb}: {label}, {resolution} (donor differences)"
                    )
                    fig.colorbar(
                        im, ax=ax, label="Mean difference (original score units)"
                    )
                    fig.tight_layout()
                    fig.savefig(
                        out
                        / "figures"
                        / f"{ga}_vs_{gb}_{resolution}_{label}_effect.png",
                        dpi=200,
                    )
                    plt.close(fig)


def summary_table(full: pd.DataFrame, features: list, out: Path, label: str):
    rows = []
    for (resolution, cl, ct, group), d in full.groupby(
        ["resolution", "cell_class", "cell_type", "group"], sort=False
    ):
        for feature in features:
            values = d[feature].dropna()
            rows.append(
                dict(
                    resolution=resolution,
                    cell_class=cl,
                    cell_type=ct,
                    group=group,
                    program=feature,
                    n_donors=int(values.count()),
                    mean=float(values.mean()) if len(values) else np.nan,
                    median=float(values.median()) if len(values) else np.nan,
                    sd=float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    total_nuclei=int(d.n_nuclei.sum()),
                )
            )
    save_csv(pd.DataFrame(rows), out / "tables" / f"{label}_donor_group_summary.csv")


def report(
    args,
    audit: pd.DataFrame,
    full: pd.DataFrame,
    signatures: dict,
    subtype_tests: pd.DataFrame,
    region_tests: pd.DataFrame,
    adjusted_subtype: pd.DataFrame,
    adjusted_region: pd.DataFrame,
    cov: pd.DataFrame,
    out: Path,
):
    params = vars(args).copy()
    params = {k: str(v) if isinstance(v, Path) else v for k, v in params.items()}
    (out / "qc" / "full_run_config.json").write_text(
        json.dumps(params, indent=2, sort_keys=True)
    )

    def significant(df):
        if "fdr_within_contrast_resolution" not in df:
            return 0
        return int(df.fdr_within_contrast_resolution.lt(0.05).sum())

    sig = pd.read_csv(out / "signatures" / "signature_validation.csv")
    info = [
        "# READ ME FIRST — ALS BA4 single-nucleus program mapping",
        "",
        "## What was actually computed",
        f"- BA4 samples: {len(audit)}; donors: {audit.donor.nunique()}; "
        + f"disease groups (samples): {audit.group.value_counts().to_dict()}.",
        "- Reused existing Target ALS consensus labels; newly constructed positive gene signatures from bulk subtype-versus-rest tests.",
        "- All seven nucleus scores are continuous mean log1p(CP10K) gene-signature scores (NOT calibrated probabilities).",
        "- Each donor contributes once to each within-cell-class or within-cell-type inferential comparison.",
        f"- Donor/population minimum nucleus count: {args.min_nuclei}; "
        + f"strict sensitivity threshold: {args.sensitivity_min_nuclei}.",
        "- Upper/C2/lower program scores are within-population standardized across donors, then averaged by predefined families.",
        "- Lower_minus_Upper is a standardized relative-expression contrast, NOT the bulk PCA coordinate.",
        "- C5_minus_C7 and C6_minus_C7 measure program balance; they do not establish cellular transitions.",
        "- Covariate-adjusted results use donor-level OLS with HC3 robust standard errors only when explicitly measured covariates are sufficiently complete and identifiable.",
        "- A sample-ID prefix, if enabled, is an exploratory proxy, NOT a validated technical batch label.",
        "",
        "## Essential QC",
        "- `qc/sample_inventory.csv`: counts, annotation coverage, verified BA4 selection.",
        "- `qc/sample_group_provenance.csv`: how S01/curated fixed roster resolved each disease group.",
        "- `qc/per_sample_gene_coverage.csv`: gene matching for each signature and sample.",
        "- `qc/donor_covariate_coverage.csv`: donor sex/PMI/age coverage; missing values are not imputed.",
        "- `qc/region_standardization_parameters.csv`: reference means and SDs for composite scores.",
        "- `qc/donor_populations_below_min_nuclei.csv`: populations omitted from comparisons.",
        "",
        "## Core outputs",
        "- `signatures/C1_genes.csv` ... `C7_genes.csv`: original derived gene programs.",
        "- `program_scores/<sample>_scores.csv.gz`: nucleus-level scores and annotations.",
        "- `cell_type_analysis/donor_program_scores_all_resolutions.csv`: class and type scores.",
        "- `cell_type_analysis/donor_region_and_continuous_scores.csv`: broader families and relative axes.",
        "- `disease_comparisons/subtypes_donor_welch_tests.csv`, `regions_donor_welch_tests.csv`: unadjusted estimates.",
        "- `disease_comparisons/*_covariate_adjusted_hc3.csv`: adjusted estimates OR explicit nonestimable status.",
        "- `disease_comparisons/*_leave_one_donor_out.csv`: one-donor influence analysis.",
        "- `disease_comparisons/*_strict_cells_donor_welch_tests.csv`: cell-count sensitivity.",
        "- `figures/`: separate cell-class/cell-type heatmaps and effect summaries.",
        "",
        "## Results inventory (NOT independent validation)",
        f"- Derived gene counts: {dict(zip(sig.subtype, sig.n_genes))}.",
        f"- Subtype program tests with within-contrast/resolution FDR < 0.05: {significant(subtype_tests)}.",
        f"- Region/axis tests with within-contrast/resolution FDR < 0.05: {significant(region_tests)}.",
        f'- Estimable adjusted subtype tests: {int(adjusted_subtype.status.eq("ADJUSTED_HC3").sum())}.',
        f'- Estimable adjusted region tests: {int(adjusted_region.status.eq("ADJUSTED_HC3").sum())}.',
        "",
        "## Interpretation and limitations",
        "This is cellular localization and exploratory external biological comparison of bulk-derived programs, not discovery of seven nucleus-level ALS subtypes.",
        "The bulk signature genes are selected using existing bulk subtype labels; post-selection statistics in the discovery cohort are not external validation.",
        "Per-nucleus detection and gene-set overlap vary, and cell composition can differ by disease. Use within-population comparisons and inspect QC.",
        "Pineda disease groups may have study/preparation confounding. Sex/PMI/age adjustment is not equivalent to verified batch correction.",
        "Small donor counts, unmeasured pathology, and postmortem sampling preclude causal or longitudinal transition interpretations.",
        "FDR is computed within each contrast/resolution across all cell populations and programs; global FDR is supplied too.",
        "Zero-variance or sparse analyses are explicitly nonestimable, not silently treated as null.",
        "Do not report findings as manuscript results until completeness, signatures, group provenance, and robust/sensitivity consistency have been reviewed.",
        "",
    ]
    (out / "tables" / "READ_ME_FIRST.md").write_text("\n".join(info))
    summary = pd.DataFrame(
        [
            {"result": "n_samples", "value": len(audit)},
            {"result": "n_donors", "value": int(audit.donor.nunique())},
            {"result": "n_donor_population_rows_all", "value": len(full)},
            {
                "result": "n_donor_population_rows_pass_qc",
                "value": int(full.passes_min_nuclei.sum()),
            },
            {
                "result": "n_subtype_tested",
                "value": int(subtype_tests.status.eq("TESTED").sum()),
            },
            {
                "result": "n_region_tested",
                "value": int(region_tests.status.eq("TESTED").sum()),
            },
            {
                "result": "n_adjusted_subtype",
                "value": int(adjusted_subtype.status.eq("ADJUSTED_HC3").sum()),
            },
            {
                "result": "n_adjusted_region",
                "value": int(adjusted_region.status.eq("ADJUSTED_HC3").sum()),
            },
        ]
    )
    save_csv(summary, out / "tables" / "analysis_summary.csv")


def harmonize_signatures(records: dict, signatures: dict, args, out: Path) -> dict:
    """Use the SAME gene set for each subtype in all samples.

    This prevents comparing program averages with different missing genes across
    groups. Retain initial signature lists separately for audit and provenance.
    """
    common = None
    per_sample = []
    for sample, (folder, rec, orientation, gc, cc, tc) in records.items():
        features = base.read_tsv(folder / "row_metadata.tsv")
        available = set(base.clean(features[gc]).dropna().str.upper())
        common = available if common is None else common & available
        for label, genes in signatures.items():
            overlap = set(genes) & available
            per_sample.append(
                dict(
                    sample_id=sample,
                    program=label,
                    n_signature=len(genes),
                    n_detected=len(overlap),
                    coverage=len(overlap) / len(genes) if len(genes) else 0,
                )
            )
    save_csv(
        pd.DataFrame(per_sample),
        out / "qc" / "original_signature_coverage_by_sample.csv",
    )
    harmonized = {}
    stats = []
    for label, genes in signatures.items():
        fixed = sorted(set(genes) & common)
        save_csv(
            pd.DataFrame({"gene": fixed}),
            out / "signatures" / f"{label}_harmonized_genes.csv",
        )
        stats.append(
            dict(
                program=label,
                original_genes=len(genes),
                present_in_all_samples=len(fixed),
                coverage_all_samples=len(fixed) / len(genes) if len(genes) else 0,
                status="PASS" if len(fixed) >= args.min_detected_genes else "FAIL",
            )
        )
        harmonized[label] = fixed
    table = pd.DataFrame(stats)
    save_csv(table, out / "signatures" / "harmonized_signature_validation.csv")
    if table.status.eq("FAIL").any():
        raise RuntimeError(
            "Gene-set overlap too small for at least one subtype; inspect signatures/harmonized_signature_validation.csv"
        )
    return harmonized


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-dir", type=Path, default=base.NUCLEUS_DIR)
    p.add_argument("--s01", type=Path, default=None)
    p.add_argument("--s03", type=Path, default=None)
    p.add_argument("--gmt", type=Path, default=None)
    p.add_argument(
        "--use-existing-pathway-matrix",
        type=Path,
        default=None,
        help="Optional original samples x Reactome pathways CSV; skip expensive GSVA recalculation.",
    )
    p.add_argument("--expected-samples", type=int, default=49)
    p.add_argument("--pathway-fdr", type=float, default=0.05)
    p.add_argument("--pathway-effect", type=float, default=0.25)
    p.add_argument("--max-pathways", type=int, default=25)
    p.add_argument("--gene-fdr", type=float, default=0.05)
    p.add_argument("--gene-effect", type=float, default=0.20)
    p.add_argument("--min-genes", type=int, default=12)
    p.add_argument("--min-detected-genes", type=int, default=10)
    p.add_argument("--min-donors", type=int, default=3)
    p.add_argument("--min-nuclei", type=int, default=20)
    p.add_argument("--sensitivity-min-nuclei", type=int, default=50)
    p.add_argument(
        "--include-sample-prefix-proxy",
        action="store_true",
        help="Exploratory processing-proxy adjustment; prefix is NOT verified sequencing batch.",
    )
    p.add_argument(
        "--reuse-signatures",
        action="store_true",
        help="Read validated C1-C7 signature CSVs; skip rebuilding bulk GSVA.",
    )
    p.add_argument(
        "--reuse-scores",
        action="store_true",
        help="Read completed per-sample/donor score CSVs; skip reading all .mtx matrices. Requires prior complete run.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Test extension functions on synthetic donor tables; NO real data.",
    )
    return p.parse_args()


def self_test():
    from tempfile import TemporaryDirectory

    rng = np.random.default_rng(71)
    with TemporaryDirectory() as d:
        out = Path(d)
        (out / "figures").mkdir(parents=True, exist_ok=True)
        rows = []
        for group, ids in [
            ("ALS", range(1, 9)),
            ("C9ALS", range(9, 17)),
            ("PN", range(17, 25)),
        ]:
            for i in ids:
                for cell_class, cell_type in [("Neuron", "Exc"), ("Glia", "Ast")]:
                    record = dict(
                        sample_id=f"S{i}",
                        donor=f"D{i}",
                        group=group,
                        cell_class=cell_class,
                        cell_type=cell_type,
                        n_nuclei=80,
                    )
                    for k, c in enumerate(C):
                        record[c] = float(
                            rng.normal(
                                1
                                + (group == "ALS") * 0.2
                                + (cell_class == "Neuron") * 0.3,
                                0.1,
                            )
                        )
                    rows.append(record)
        data = pd.DataFrame(rows)
        classes = class_scores(data, 20, out)
        typed = data.groupby(
            ["donor", "group", "cell_class", "cell_type"], as_index=False
        )[C].mean()
        typed["n_nuclei"] = 80
        full = combine_donor_tables(typed, classes, 20, out)
        region = standardized_region_scores(full, out)
        assert {"Upper_C1_C3", "C2", "Lower_C4_C7", "Lower_minus_Upper"}.issubset(
            region.columns
        )
        raw = unadjusted_tests(full, C, 3, out, "subtypes")
        reg = unadjusted_tests(region, REGION_COLUMNS, 3, out, "regions")
        assert raw.status.eq("TESTED").sum() == 2 * 2 * 3 * 7
        cov = pd.DataFrame(
            [
                dict(
                    donor=f"D{i}",
                    group=group,
                    sex="M" if i % 2 else "F",
                    pmi=8 + (i % 3),
                    age_at_death=65 + (i % 7),
                    sample_prefix_proxy="191112",
                )
                for group, ids in [
                    ("ALS", range(1, 9)),
                    ("C9ALS", range(9, 17)),
                    ("PN", range(17, 25)),
                ]
                for i in ids
            ]
        )
        adjusted = adjusted_tests(
            full,
            C,
            cov,
            argparse.Namespace(min_donors=3, include_sample_prefix_proxy=False),
            out,
            "subtypes",
        )
        assert (
            adjusted.status.eq("ADJUSTED_HC3").sum() > 0
        ), adjusted.status.value_counts().to_dict()
        ns = argparse.Namespace(min_donors=3, sensitivity_min_nuclei=50)
        lodo_sensitivity(full, raw, ns, out, "subtypes")
        nucleus_threshold_sensitivity(full, C, ns, out, "subtypes")
        make_figures(full, region, raw, reg, out)
        assert (out / "figures" / "ALL_cell_class_C1_C7_heatmap.png").is_file()
        assert (
            out / "disease_comparisons" / "subtypes_donor_welch_tests.csv"
        ).is_file()
    print(
        "SELF-TEST PASSED: cell-class aggregation, donor region scores, Welch/FDR, HC3, leave-one-donor-out, threshold sensitivity and heatmaps."
    )


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.min_nuclei < 1 or args.sensitivity_min_nuclei < args.min_nuclei:
        raise ValueError("Require sensitivity-min-nuclei >= min-nuclei >= 1")
    base.mkdirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUT / "qc" / "full_mapping_run.log"),
        ],
    )
    try:
        LOG.info("STAGE 1/6: Audit selected Pineda BA4 samples")
        s01 = base.metadata_paths(args.data_dir, args.s01, base.S01)
        s03 = base.metadata_paths(args.data_dir, args.s03, base.S03)
        inventory, records, ann = base.audit(
            args.data_dir, s01, s03, args.expected_samples
        )
        cov = donor_covariates(s01, inventory, OUT)
        LOG.info("STAGE 2/6: Derive/reuse seven bulk gene programs")
        if args.reuse_signatures:
            signatures = base.existing_signatures(args.min_genes)
        else:
            signatures = base.signatures(args, records=records)
        signatures = harmonize_signatures(records, signatures, args, OUT)
        LOG.info("STAGE 3/6: Score each nucleus, then average within donor/population")
        score_path = OUT / "cell_type_analysis" / "donor_celltype_mean_scores.csv"
        sample_path = OUT / "cell_type_analysis" / "sample_celltype_mean_scores.csv"
        if args.reuse_scores:
            if not score_path.exists() or not sample_path.exists():
                raise RuntimeError(
                    "--reuse-scores requires both prior donor and sample cell-type mean CSVs"
                )
            donor = pd.read_csv(score_path, dtype={"donor": str, "sample_id": str})
            sample = pd.read_csv(sample_path, dtype={"donor": str, "sample_id": str})
            done_files = list((OUT / "program_scores").glob("*_scores.csv.gz"))
            if set(f.stem.replace("_scores.csv", "") for f in done_files) != set(
                inventory.sample_id
            ):
                # Use true full filename, rather than Path.stem (which strips .gz only).
                existing = {f.name.removesuffix("_scores.csv.gz") for f in done_files}
                if existing != set(inventory.sample_id):
                    raise RuntimeError(
                        "--reuse-scores requested but per-nucleus files do not cover all audited samples"
                    )
        else:
            donor = base.run_scoring(records, ann, signatures, args)
            sample = pd.read_csv(sample_path, dtype={"donor": str, "sample_id": str})
        # Critical: pandas otherwise infers integer donor IDs when reading sample-level CSV,
        # while in-memory nucleus-derived donor IDs and S01 covariate keys are strings.
        # Mixed types silently prevent cell-class rows from matching donor covariates.
        donor["donor"] = donor["donor"].astype(str)
        sample["donor"] = sample["donor"].astype(str)
        cov["donor"] = cov["donor"].astype(str)
        LOG.info("STAGE 4/6: Cell-class aggregation, multiscale region scores")
        classes = class_scores(sample, args.min_nuclei, OUT)
        full = combine_donor_tables(donor, classes, args.min_nuclei, OUT)
        usable = full[full.passes_min_nuclei].copy()
        region = standardized_region_scores(full, OUT)
        summary_table(usable, C, OUT, "subtypes")
        summary_table(region, REGION_COLUMNS, OUT, "regions")
        LOG.info("STAGE 5/6: Disease comparisons, adjustments and sensitivity analyses")
        subt = unadjusted_tests(usable, C, args.min_donors, OUT, "subtypes")
        reg = unadjusted_tests(region, REGION_COLUMNS, args.min_donors, OUT, "regions")
        adj_subt = adjusted_tests(usable, C, cov, args, OUT, "subtypes")
        adj_reg = adjusted_tests(region, REGION_COLUMNS, cov, args, OUT, "regions")
        lodo_sensitivity(usable, subt, args, OUT, "subtypes")
        lodo_sensitivity(region, reg, args, OUT, "regions")
        nucleus_threshold_sensitivity(full, C, args, OUT, "subtypes")
        # Threshold sensitivity recalculates z-scales within the more restricted
        # donor set, so the resulting region composites use an explicit new basis.
        strict_full = full[full.n_nuclei.ge(args.sensitivity_min_nuclei)].copy()
        if len(strict_full):
            strict_full.passes_min_nuclei = True
            strict_region = standardized_region_scores(strict_full, OUT / "sensitivity")
            unadjusted_tests(
                strict_region,
                REGION_COLUMNS,
                args.min_donors,
                OUT,
                "regions_strict_cells",
            )
        LOG.info("STAGE 6/6: Separate heatmaps, tables, manuscript review inventory")
        make_figures(full, region, subt, reg, OUT)
        report(
            args, inventory, full, signatures, subt, reg, adj_subt, adj_reg, cov, OUT
        )
        LOG.info(
            "FULL ANALYSIS FINISHED. Review %s", OUT / "tables" / "READ_ME_FIRST.md"
        )
    except Exception as exc:
        LOG.exception("Full run stopped: %s", exc)
        (OUT / "qc" / "full_run_error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
