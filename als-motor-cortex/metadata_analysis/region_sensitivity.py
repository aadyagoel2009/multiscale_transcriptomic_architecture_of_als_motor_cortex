"""
Exploratory sensitivity analyses for broader ALS motor-cortex landscape regions
==============================================================================

This script assumes that figure_07abc_clinical_regions.py is in the same
folder and contains the cleaned metadata loader + helper functions from the
broader landscape-region analysis.

Analyses:
1. C9orf72-removal sensitivity:
   Remove all known C9orf72-positive samples and repeat broader region tests.

2. Complete-case sensitivity:
   Restrict to samples with complete key clinical/genetic metadata and repeat
   broader region tests.

3. Within-lower-region focused analysis:
   Test whether C9orf72/family-history/site-of-onset signals are spread across
   C4/C5/C6/C7 or concentrated in one lower-region subtype.

Run:
    python \
        ./metadata_analysis/region_sensitivity.py
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Import helper functions/constants from the broader-region analysis script.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from figure_scripts import figure_07abc_clinical_regions as base


# Output folder

OUT_DIR = base.RESULTS_DIR / "clinical_landscape_region_exploratory_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Make imported plotting/parsing functions write into this folder.
base.OUT_DIR = OUT_DIR


# Settings

KEY_CATEGORICAL = [
    "family_history",
    "site_of_motor_onset",
    "reported_genomic_mutations",
    "c9orf72_status",
]

C9_REMOVAL_ENRICHMENT_VARIABLES = [
    "family_history",
    "site_of_motor_onset",
    "reported_genomic_mutations",
]

LOWER_FOCUSED_VARIABLES = [
    "family_history",
    "site_of_motor_onset",
    "reported_genomic_mutations",
    "c9orf72_status",
    "parsed_C9ORF72_status",
    "parsed_SOD1_status",
]

LOWER_FOCUSED_GENES = ["C9ORF72", "SOD1"]


# Small helpers


def add_parsed_binary_status(meta: pd.DataFrame) -> pd.DataFrame:
    """Add categorical Yes/No versions of parsed mutation indicators."""
    meta = meta.copy()

    if "mutation_C9ORF72" in meta.columns:
        meta["parsed_C9ORF72_status"] = meta["mutation_C9ORF72"].map(
            lambda x: "Yes" if bool(x) else "No"
        )
    if "mutation_SOD1" in meta.columns:
        meta["parsed_SOD1_status"] = meta["mutation_SOD1"].map(
            lambda x: "Yes" if bool(x) else "No"
        )

    return meta


def add_known_c9_positive_flag(meta: pd.DataFrame) -> pd.DataFrame:
    """Flag samples with any evidence of C9orf72 positivity."""
    meta = meta.copy()
    meta["known_c9orf72_positive"] = False

    if "c9orf72_status" in meta.columns:
        meta["known_c9orf72_positive"] = meta["known_c9orf72_positive"] | meta[
            "c9orf72_status"
        ].eq("Yes")

    if "mutation_C9ORF72" in meta.columns:
        meta["known_c9orf72_positive"] = meta["known_c9orf72_positive"] | meta[
            "mutation_C9ORF72"
        ].astype(bool)

    return meta


def safe_write(df: pd.DataFrame, filename: str) -> None:
    df.to_csv(OUT_DIR / filename, index=False)


def top_lines_global(df: pd.DataFrame, n: int = 10) -> list[str]:
    lines = []
    if df.empty:
        return ["- No valid results."]

    d = df.dropna(subset=["fdr"]).sort_values(["fdr", "p_value"]).head(n)
    if d.empty:
        return ["- No valid results."]

    for _, r in d.iterrows():
        lines.append(
            f"- {r.get('grouping', '')} | {r.get('friendly_name', r.get('variable', ''))}: "
            f"p={r.get('p_value', np.nan):.3e}, FDR={r.get('fdr', np.nan):.3e}, "
            f"n={r.get('n_total', 'NA')}"
        )
    return lines


def top_lines_enrichment(df: pd.DataFrame, n: int = 12) -> list[str]:
    lines = []
    if df.empty:
        return ["- No valid results."]

    d = df.dropna(subset=["fdr"]).sort_values(["fdr", "p_value"]).head(n)
    if d.empty:
        return ["- No valid results."]

    for _, r in d.iterrows():
        label = r.get("category", r.get("gene", ""))
        lines.append(
            f"- {r.get('grouping', '')} | {r.get('group_label', '')} | "
            f"{r.get('friendly_name', r.get('gene', r.get('variable', '')))}: {label}: "
            f"{r.get('direction', '')}, OR={r.get('odds_ratio', np.nan):.3g}, "
            f"p={r.get('p_value', np.nan):.3e}, FDR={r.get('fdr', np.nan):.3e}, "
            f"group fraction={r.get('fraction_group', np.nan):.3f}, "
            f"rest fraction={r.get('fraction_rest', np.nan):.3f}"
        )
    return lines


def write_section(lines: list[str], title: str, rows: list[str]) -> None:
    lines.append("")
    lines.append(title)
    lines.extend(rows)


# Main


def main() -> None:
    meta, cols = base.load_metadata()
    meta = base.add_mutation_columns(meta, cols)
    meta = add_parsed_binary_status(meta)
    meta = add_known_c9_positive_flag(meta)

    safe_write(meta, "exploratory_cleaned_metadata_with_flags.csv")

    results: dict[str, pd.DataFrame] = {}

    # -------------------------------------------------------------------------
    # 1. C9orf72-removal sensitivity
    # -------------------------------------------------------------------------
    c9_removed = meta.loc[~meta["known_c9orf72_positive"]].copy()
    safe_write(c9_removed, "metadata_after_removing_c9orf72_positive_samples.csv")

    results["c9_removed_global_categorical_3group"] = base.analyze_categorical_by_group(
        c9_removed,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
    )
    results["c9_removed_global_continuous_3group"] = base.analyze_continuous_by_group(
        c9_removed,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
    )
    results[
        "c9_removed_category_enrichment_3group"
    ] = base.fisher_group_category_enrichment(
        c9_removed,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        C9_REMOVAL_ENRICHMENT_VARIABLES,
    )

    results["c9_removed_global_categorical_core"] = base.analyze_categorical_by_group(
        c9_removed,
        "landscape_region_core",
        base.REGION_CORE_ORDER,
    )
    results["c9_removed_global_continuous_core"] = base.analyze_continuous_by_group(
        c9_removed,
        "landscape_region_core",
        base.REGION_CORE_ORDER,
    )
    results[
        "c9_removed_category_enrichment_core"
    ] = base.fisher_group_category_enrichment(
        c9_removed,
        "landscape_region_core",
        base.REGION_CORE_ORDER,
        C9_REMOVAL_ENRICHMENT_VARIABLES,
    )

    # -------------------------------------------------------------------------
    # 2. Complete-case sensitivity
    # -------------------------------------------------------------------------
    complete_case = meta.dropna(subset=KEY_CATEGORICAL).copy()
    safe_write(complete_case, "metadata_complete_case_key_categorical_variables.csv")

    results[
        "complete_case_global_categorical_3group"
    ] = base.analyze_categorical_by_group(
        complete_case,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
    )
    results[
        "complete_case_category_enrichment_3group"
    ] = base.fisher_group_category_enrichment(
        complete_case,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        KEY_CATEGORICAL,
    )

    results[
        "complete_case_global_categorical_core"
    ] = base.analyze_categorical_by_group(
        complete_case,
        "landscape_region_core",
        base.REGION_CORE_ORDER,
    )
    results[
        "complete_case_category_enrichment_core"
    ] = base.fisher_group_category_enrichment(
        complete_case,
        "landscape_region_core",
        base.REGION_CORE_ORDER,
        KEY_CATEGORICAL,
    )

    # -------------------------------------------------------------------------
    # 3. Within-lower-region focused analysis
    # -------------------------------------------------------------------------
    lower = meta.loc[meta["cluster_str"].isin(["C4", "C5", "C6", "C7"])].copy()
    safe_write(lower, "metadata_lower_landscape_only.csv")

    results["lower_focused_global_categorical"] = base.analyze_categorical_by_group(
        lower,
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
    )
    results["lower_focused_global_continuous"] = base.analyze_continuous_by_group(
        lower,
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
    )
    results[
        "lower_focused_category_enrichment"
    ] = base.fisher_group_category_enrichment(
        lower,
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
        LOWER_FOCUSED_VARIABLES,
    )
    results[
        "lower_focused_mutation_gene_enrichment"
    ] = base.fisher_group_mutation_enrichment(
        lower,
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
    )

    # Keep focused mutation output to C9ORF72/SOD1 in an additional table.
    mut = results["lower_focused_mutation_gene_enrichment"]
    if not mut.empty and "gene" in mut.columns:
        results["lower_focused_c9_sod1_mutation_enrichment"] = mut[
            mut["gene"].isin(LOWER_FOCUSED_GENES)
        ].copy()
    else:
        results["lower_focused_c9_sod1_mutation_enrichment"] = pd.DataFrame()

    # -------------------------------------------------------------------------
    # Save tables
    # -------------------------------------------------------------------------
    for name, df in results.items():
        safe_write(df, f"{name}.csv")

    # -------------------------------------------------------------------------
    # Figures
    # -------------------------------------------------------------------------
    base.plot_fdr_summary(
        results["c9_removed_global_categorical_3group"],
        results["c9_removed_global_continuous_3group"],
        "landscape_region_3group",
        "figure_c9_removed_3group_fdr_summary.png",
        "Clinical-variable differences after removing C9orf72-positive samples",
    )
    base.plot_enrichment_heatmap(
        results["c9_removed_category_enrichment_3group"],
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        "figure_c9_removed_3group_category_enrichment_heatmap.png",
        "Category enrichment after removing C9orf72-positive samples",
        top_n=12,
    )
    base.plot_stacked(
        c9_removed,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        "family_history",
        "figure_c9_removed_family_history_by_region.png",
        "ALS/FTD family history after removing C9orf72-positive samples",
    )
    base.plot_stacked(
        c9_removed,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        "site_of_motor_onset",
        "figure_c9_removed_site_of_onset_by_region.png",
        "Site of motor onset after removing C9orf72-positive samples",
    )

    base.plot_fdr_summary(
        results["complete_case_global_categorical_3group"],
        pd.DataFrame(),
        "landscape_region_3group",
        "figure_complete_case_3group_fdr_summary.png",
        "Complete-case clinical-variable differences across landscape regions",
    )
    base.plot_enrichment_heatmap(
        results["complete_case_category_enrichment_3group"],
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        "figure_complete_case_3group_category_enrichment_heatmap.png",
        "Complete-case category enrichment across landscape regions",
        top_n=12,
    )
    base.plot_stacked(
        complete_case,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        "family_history",
        "figure_complete_case_family_history_by_region.png",
        "Complete-case ALS/FTD family history across landscape regions",
    )
    base.plot_stacked(
        complete_case,
        "landscape_region_3group",
        base.REGION_3GROUP_ORDER,
        "site_of_motor_onset",
        "figure_complete_case_site_of_onset_by_region.png",
        "Complete-case site of motor onset across landscape regions",
    )

    base.plot_fdr_summary(
        results["lower_focused_global_categorical"],
        results["lower_focused_global_continuous"],
        "lower_landscape_subregion",
        "figure_lower_region_focused_fdr_summary.png",
        "Focused clinical/genetic differences within the lower landscape",
    )
    base.plot_enrichment_heatmap(
        results["lower_focused_category_enrichment"],
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
        "figure_lower_region_focused_category_enrichment_heatmap.png",
        "Focused category enrichment within the lower landscape",
        top_n=14,
    )
    base.plot_mutation_heatmap(
        results["lower_focused_c9_sod1_mutation_enrichment"],
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
        "figure_lower_region_focused_c9_sod1_mutation_heatmap.png",
        "Focused parsed C9ORF72/SOD1 enrichment within the lower landscape",
    )
    base.plot_stacked(
        lower,
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
        "c9orf72_status",
        "figure_lower_region_c9orf72_status_by_subregion.png",
        "C9orf72 repeat expansion status within the lower landscape",
    )
    base.plot_stacked(
        lower,
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
        "family_history",
        "figure_lower_region_family_history_by_subregion.png",
        "ALS/FTD family history within the lower landscape",
    )
    base.plot_stacked(
        lower,
        "lower_landscape_subregion",
        base.LOWER_SUBREGION_ORDER,
        "site_of_motor_onset",
        "figure_lower_region_site_of_onset_by_subregion.png",
        "Site of motor onset within the lower landscape",
    )

    # -------------------------------------------------------------------------
    # Summary file
    # -------------------------------------------------------------------------
    lines: list[str] = []
    lines.append(
        "EXPLORATORY SENSITIVITY ANALYSES FOR BROADER LANDSCAPE-REGION CLINICAL SIGNALS"
    )
    lines.append("=" * 92)
    lines.append("")
    lines.append(f"Output directory: {OUT_DIR}")
    lines.append(f"Total samples after subtype filtering: {len(meta)}")
    lines.append(
        f"Known C9orf72-positive samples removed: {int(meta['known_c9orf72_positive'].sum())}"
    )
    lines.append(
        f"Samples retained after C9orf72-positive removal: {int((~meta['known_c9orf72_positive']).sum())}"
    )
    lines.append(
        f"Complete-case samples for key categorical variables: {len(complete_case)}"
    )
    lines.append(f"Lower-region samples: {len(lower)}")

    write_section(
        lines,
        "1) C9orf72-removal sensitivity: global 3-region categorical tests",
        top_lines_global(results["c9_removed_global_categorical_3group"]),
    )
    write_section(
        lines,
        "1) C9orf72-removal sensitivity: core upper-vs-lower categorical tests",
        top_lines_global(results["c9_removed_global_categorical_core"]),
    )
    write_section(
        lines,
        "1) C9orf72-removal sensitivity: 3-region category enrichments",
        top_lines_enrichment(results["c9_removed_category_enrichment_3group"]),
    )

    write_section(
        lines,
        "2) Complete-case sensitivity: global 3-region categorical tests",
        top_lines_global(results["complete_case_global_categorical_3group"]),
    )
    write_section(
        lines,
        "2) Complete-case sensitivity: core upper-vs-lower categorical tests",
        top_lines_global(results["complete_case_global_categorical_core"]),
    )
    write_section(
        lines,
        "2) Complete-case sensitivity: 3-region category enrichments",
        top_lines_enrichment(results["complete_case_category_enrichment_3group"]),
    )

    write_section(
        lines,
        "3) Within-lower-region focused global tests",
        top_lines_global(results["lower_focused_global_categorical"]),
    )
    write_section(
        lines,
        "3) Within-lower-region focused category enrichments",
        top_lines_enrichment(results["lower_focused_category_enrichment"]),
    )
    write_section(
        lines,
        "3) Within-lower-region focused parsed C9ORF72/SOD1 enrichments",
        top_lines_enrichment(results["lower_focused_c9_sod1_mutation_enrichment"]),
    )

    lines.append("")
    lines.append("Key output figures:")
    for fname in [
        "figure_c9_removed_3group_fdr_summary.png",
        "figure_c9_removed_3group_category_enrichment_heatmap.png",
        "figure_c9_removed_family_history_by_region.png",
        "figure_c9_removed_site_of_onset_by_region.png",
        "figure_complete_case_3group_fdr_summary.png",
        "figure_complete_case_3group_category_enrichment_heatmap.png",
        "figure_complete_case_family_history_by_region.png",
        "figure_complete_case_site_of_onset_by_region.png",
        "figure_lower_region_focused_fdr_summary.png",
        "figure_lower_region_focused_category_enrichment_heatmap.png",
        "figure_lower_region_focused_c9_sod1_mutation_heatmap.png",
        "figure_lower_region_c9orf72_status_by_subregion.png",
        "figure_lower_region_family_history_by_subregion.png",
        "figure_lower_region_site_of_onset_by_subregion.png",
    ]:
        lines.append(f"- {fname}")

    (OUT_DIR / "exploratory_sensitivity_summary_for_paper.txt").write_text(
        "\n".join(lines)
    )

    print("=" * 92)
    print("Exploratory sensitivity analyses complete.")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 92)
    print(
        f"Known C9orf72-positive samples removed: {int(meta['known_c9orf72_positive'].sum())}"
    )
    print(
        f"Samples retained after C9orf72-positive removal: {int((~meta['known_c9orf72_positive']).sum())}"
    )
    print(f"Complete-case samples: {len(complete_case)}")
    print(f"Lower-region samples: {len(lower)}")
    print("")
    print("Send me:")
    print("- exploratory_sensitivity_summary_for_paper.txt")
    print("- c9_removed_global_categorical_3group.csv")
    print("- complete_case_global_categorical_3group.csv")
    print("- lower_focused_global_categorical.csv")
    print("- lower_focused_c9_sod1_mutation_enrichment.csv")


if __name__ == "__main__":
    main()
