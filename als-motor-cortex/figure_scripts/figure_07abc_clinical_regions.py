"""
Broader subtype-family / landscape-region clinical relevance analysis
====================================================================

This script repeats the subtype-level clinical/genetic-background analysis at
broader levels of the ALS motor-cortex subtype landscape.

Main grouping used for paper interpretation:
    Upper inflammatory/damage region: C1, C3
    Lower neuronal/metabolic/remodeling region: C4, C5, C6, C7
    C2 RNA/translation-stress: retained as a separate non-core group

The script also includes a core upper-vs-lower comparison that excludes C2.

Run:
    python \
        ./figure_scripts/figure_07abc_clinical_regions.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import re

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Paths and settings

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results_motor_cortex"

METADATA_PATH = (
    RESULTS_DIR
    / "metadata_covariate_analysis_clinical_nonregion"
    / "metadata_joined_to_k7_clusters.csv"
)

OUT_DIR = RESULTS_DIR / "clinical_landscape_region_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Figure text formatting
# Change these values to adjust all figures in one place.

FIGURE_TITLE_FONT_SIZE = 19
PANEL_TITLE_FONT_SIZE = 15
AXIS_LABEL_FONT_SIZE = 13
TICK_LABEL_FONT_SIZE = 9.5
COMPACT_TICK_FONT_SIZE = 8
LEGEND_FONT_SIZE = 9
LEGEND_TITLE_FONT_SIZE = 10
COLORBAR_LABEL_FONT_SIZE = 12
COLORBAR_TICK_FONT_SIZE = 10
PANEL_LABEL_FONT_SIZE = 20
TABLE_HEADER_FONT_SIZE = 10
TABLE_BODY_FONT_SIZE = 9
ANNOTATION_MIN_FONT_SIZE = 8

FONT_WEIGHT = "bold"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": PANEL_TITLE_FONT_SIZE,
        "axes.titleweight": FONT_WEIGHT,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "axes.labelweight": FONT_WEIGHT,
        "xtick.labelsize": TICK_LABEL_FONT_SIZE,
        "ytick.labelsize": TICK_LABEL_FONT_SIZE,
        "figure.titlesize": FIGURE_TITLE_FONT_SIZE,
        "figure.titleweight": FONT_WEIGHT,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


CLUSTER_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]

REGION_3GROUP_ORDER = [
    "Upper inflammatory/damage",
    "C2 RNA/translation-stress",
    "Lower neuronal/metabolic/remodeling",
]

REGION_CORE_ORDER = [
    "Upper inflammatory/damage",
    "Lower neuronal/metabolic/remodeling",
]

LOWER_SUBREGION_ORDER = [
    "C4 glial/remodeling",
    "C5 transporter/lysosomal",
    "C6 mitochondrial/metabolic",
    "C7 neuronal/synaptic",
]

# Short plotting labels prevent clipping and make the final figures cleaner.
DISPLAY_LABELS = {
    "Upper inflammatory/damage": "Upper\ninflammatory/damage",
    "C2 RNA/translation-stress": "C2\nRNA/translation",
    "Lower neuronal/metabolic/remodeling": "Lower\nneuronal/metabolic",
    "C4 glial/remodeling": "C4\nglial/remodeling",
    "C5 transporter/lysosomal": "C5\ntransporter/lysosomal",
    "C6 mitochondrial/metabolic": "C6\nmitochondrial/metabolic",
    "C7 neuronal/synaptic": "C7\nneuronal/synaptic",
}

SHORT_LABELS_INLINE = {
    "Upper inflammatory/damage": "Upper inflammatory/damage",
    "C2 RNA/translation-stress": "C2 RNA/translation",
    "Lower neuronal/metabolic/remodeling": "Lower neuronal/metabolic",
    "C4 glial/remodeling": "C4 glial/remodeling",
    "C5 transporter/lysosomal": "C5 transporter/lysosomal",
    "C6 mitochondrial/metabolic": "C6 mitochondrial/metabolic",
    "C7 neuronal/synaptic": "C7 neuronal/synaptic",
}


CLINICAL_VARIABLES_CATEGORICAL = [
    "sex",
    "site_of_motor_onset",
    "family_history",
    "reported_genomic_mutations",
    "c9orf72_status",
    "mnd_with_dementia",
    "mnd_with_ftd",
    "revised_el_escorial",
]

CLINICAL_VARIABLES_CONTINUOUS = [
    "disease_duration_months",
    "age_at_symptom_onset",
    "age_at_death",
]

FOLLOWUP_CATEGORICAL = [
    "family_history",
    "site_of_motor_onset",
    "reported_genomic_mutations",
    "c9orf72_status",
]

EXPLORATORY_VARIABLES = {"c9orf72_status"}

MIN_TOTAL_N = 20
MIN_GROUP_N = 5
MIN_CATEGORY_N = 3
FDR_ALPHA = 0.05
PERMUTATION_N = 10000
PERMUTATION_SEED = 123
MIN_EXPECTED_FOR_ASYMPTOTIC = 5.0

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
    "missing",
    "no data",
    "no_data",
    "not reported",
    "not_reported",
    "unavailable",
    "unspecified",
    "not specified",
}

COLUMN_CANDIDATES = {
    "sample_id": ["sample_id", "sample", "SampleID"],
    "cluster": ["cluster", "k7_cluster", "cluster_k7", "subtype", "subtype_k7"],
    "sex": ["clinical__sex", "sex", "gender"],
    "site_of_motor_onset": [
        "clinical__site_of_motor_onset",
        "site_of_motor_onset",
        "site of motor onset",
        "onset_site",
        "site_of_onset",
    ],
    "family_history": [
        "clinical__family_history_of_als_ftd",
        "clinical__family_history_als_ftd",
        "family_history_of_als_ftd",
        "family_history_als_ftd",
        "family_history",
    ],
    "reported_genomic_mutations": [
        "clinical__reported_genomic_mutations",
        "reported_genomic_mutations",
        "reported genomic mutations",
        "genomic_mutations",
        "mutation",
    ],
    "c9orf72_status": [
        "clinical__c9orf72_repeat_expansion",
        "c9orf72_repeat_expansion",
        "c9orf72",
        "c9orf72_status",
    ],
    "mnd_with_dementia": [
        "clinical__mnd_with_dementia",
        "mnd_with_dementia",
        "mnd dementia",
        "dementia",
    ],
    "mnd_with_ftd": [
        "clinical__mnd_with_ftd",
        "mnd_with_ftd",
        "frontotemporal dementia",
        "ftd",
    ],
    "revised_el_escorial": [
        "clinical__revised_el_escorial",
        "revised_el_escorial",
        "el_escorial",
        "revised el escorial",
    ],
    "disease_duration_months": [
        "clinical__disease_duration_in_months",
        "disease_duration_in_months",
        "disease_duration_months",
        "disease_duration",
    ],
    "age_at_symptom_onset": [
        "clinical__age_at_symptom_onset",
        "age_at_symptom_onset",
        "age_at_onset",
    ],
    "age_at_death": ["clinical__age_at_death", "age_at_death"],
}

FRIENDLY = {
    "sex": "Sex",
    "site_of_motor_onset": "Site of motor onset",
    "family_history": "ALS/FTD family history",
    "reported_genomic_mutations": "Reported genomic mutations",
    "c9orf72_status": "C9orf72 repeat expansion",
    "mnd_with_dementia": "MND with dementia",
    "mnd_with_ftd": "MND with FTD",
    "revised_el_escorial": "Revised El Escorial",
    "disease_duration_months": "Disease duration",
    "age_at_symptom_onset": "Age at symptom onset",
    "age_at_death": "Age at death",
}

MUTATION_GENES = [
    "C9ORF72",
    "SOD1",
    "TARDBP",
    "FUS",
    "TBK1",
    "OPTN",
    "VCP",
    "ATXN2",
    "UBQLN2",
    "SQSTM1",
    "NEK1",
    "KIF5A",
    "MATR3",
    "CHCHD10",
    "PFN1",
    "SETX",
    "ANG",
    "DAO",
    "DCTN1",
    "FIG4",
    "HNRNPA1",
    "HNRNPA2B1",
    "VAPB",
    "TIA1",
    "CCNF",
    "ALS2",
    "SPG11",
    "ANXA11",
    "CHMP2B",
    "ERBB4",
]


# General utilities


def norm_name(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def find_column(df: pd.DataFrame, key: str) -> Optional[str]:
    candidates = COLUMN_CANDIDATES.get(key, [])
    exact = {str(c): c for c in df.columns}
    normalized = {norm_name(c): c for c in df.columns}

    for cand in candidates:
        if cand in exact:
            return exact[cand]

    for cand in candidates:
        cand_norm = norm_name(cand)
        if cand_norm in normalized:
            return normalized[cand_norm]

    for cand in candidates:
        toks = [t for t in norm_name(cand).split("_") if t]
        for col in df.columns:
            col_norm = norm_name(col)
            if toks and all(t in col_norm for t in toks):
                return col

    return None


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    return {key: find_column(df, key) for key in COLUMN_CANDIDATES}


def standardize_cluster(x) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s:
        return None
    m = re.search(r"(\d+)", s)
    if m:
        return f"C{int(m.group(1))}"
    return s


def clean_raw(x) -> Optional[str]:
    if pd.isna(x):
        return None
    s = re.sub(r"\s+", " ", str(x).strip())
    if not s or s.lower() in MISSING_STRINGS:
        return None
    return s


def clean_yes_no(x) -> Optional[str]:
    s = clean_raw(x)
    if s is None:
        return None

    low = s.lower().strip()

    if "positive" in low or "expanded" in low or "expansion positive" in low:
        return "Yes"
    if (
        "negative" in low
        or "not detected" in low
        or "no expansion" in low
        or "wildtype" in low
        or "wild-type" in low
    ):
        return "No"

    if low in {"yes", "y", "true", "present", "carrier", "mutation present"}:
        return "Yes"
    if low in {
        "no",
        "n",
        "false",
        "absent",
        "not present",
        "non-carrier",
        "noncarrier",
        "wt",
        "none",
        "none reported",
        "no mutation",
        "no mutations",
    }:
        return "No"

    return s


def clean_sex(x) -> Optional[str]:
    s = clean_raw(x)
    if s is None:
        return None
    low = s.lower().strip()
    if low in {"male", "m"}:
        return "Male"
    if low in {"female", "f"}:
        return "Female"
    return s.title()


def clean_onset_site(x) -> Optional[str]:
    s = clean_raw(x)
    if s is None:
        return None
    low = re.sub(r"\s+", " ", s.lower().replace("_", " ").replace("-", " "))
    if "bulbar" in low:
        return "Bulbar"
    if "lower" in low and "extrem" in low:
        return "Lower extremity"
    if "upper" in low and "extrem" in low:
        return "Upper extremity"
    if "limb" in low:
        return "Limb"
    if "axial" in low:
        return "Axial"
    if "spinal" in low:
        return "Spinal"
    return s


def clean_mutation_field(x) -> Optional[str]:
    s = clean_raw(x)
    if s is None:
        return None

    low = s.lower().strip()
    if low in {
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
    }:
        return "No reported mutation"

    out = s
    for gene in MUTATION_GENES:
        out = re.sub(gene, gene, out, flags=re.IGNORECASE)
    out = re.sub(r"C9\s*ORF\s*72", "C9ORF72", out, flags=re.IGNORECASE)
    return out


def clean_category(x, var: str) -> Optional[str]:
    if var == "sex":
        return clean_sex(x)
    if var == "site_of_motor_onset":
        return clean_onset_site(x)
    if var in {"family_history", "c9orf72_status", "mnd_with_dementia", "mnd_with_ftd"}:
        return clean_yes_no(x)
    if var == "reported_genomic_mutations":
        return clean_mutation_field(x)
    return clean_raw(x)


def clean_numeric(series: pd.Series, var: str) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    if var in {"disease_duration_months", "age_at_symptom_onset", "age_at_death"}:
        x = x.mask(x <= 0)
    if var in {"age_at_symptom_onset", "age_at_death"}:
        x = x.mask((x < 1) | (x > 120))
    if var == "disease_duration_months":
        x = x.mask(x > 600)
    return x


def collapse_rare(s: pd.Series, min_n: int = MIN_CATEGORY_N) -> pd.Series:
    counts = s.value_counts(dropna=True)
    rare = set(counts[counts < min_n].index)
    return s.map(lambda x: "Other/rare" if pd.notna(x) and x in rare else x)


def bh(df: pd.DataFrame, p_col: str, out_col: str = "fdr") -> pd.DataFrame:
    out = df.copy()
    out[out_col] = np.nan
    if p_col in out.columns:
        mask = out[p_col].notna()
        if mask.sum() > 0:
            out.loc[mask, out_col] = multipletests(
                out.loc[mask, p_col], method="fdr_bh"
            )[1]
    return out


def signed_logp(p: float, effect: float) -> float:
    if pd.isna(p) or p <= 0 or pd.isna(effect):
        return np.nan
    sign = 1 if effect > 0 else -1 if effect < 0 else 0
    return sign * -np.log10(max(float(p), 1e-300))


def chi2_stat(table: np.ndarray) -> float:
    table = np.asarray(table, dtype=float)
    n = table.sum()
    if n <= 0:
        return np.nan
    exp = table.sum(axis=1, keepdims=True) @ table.sum(axis=0, keepdims=True) / n
    valid = exp > 0
    return float(((table - exp) ** 2 / np.where(valid, exp, np.nan))[valid].sum())


def perm_chi2_p(
    table: pd.DataFrame, n_perm: int = PERMUTATION_N, seed: int = PERMUTATION_SEED
) -> float:
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan

    observed = chi2_stat(table.to_numpy())
    row_labels, cat_labels = [], []

    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            count = int(table.iloc[i, j])
            row_labels.extend([i] * count)
            cat_labels.extend([j] * count)

    row_labels = np.asarray(row_labels)
    cat_labels = np.asarray(cat_labels)

    if len(row_labels) < MIN_TOTAL_N:
        return np.nan

    rng = np.random.default_rng(seed)
    ge = 0
    shape = table.to_numpy().shape

    for _ in range(n_perm):
        shuf = rng.permutation(cat_labels)
        perm = np.zeros(shape, dtype=int)
        np.add.at(perm, (row_labels, shuf), 1)
        if chi2_stat(perm) >= observed - 1e-12:
            ge += 1

    return (ge + 1) / (n_perm + 1)


def cramers_v_from_table(table: pd.DataFrame) -> float:
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    chi2, _, _, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    denom = n * min(table.shape[0] - 1, table.shape[1] - 1)
    return math.sqrt(chi2 / denom) if denom > 0 else np.nan


# Metadata loading and region definitions


def load_metadata() -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    df = pd.read_csv(METADATA_PATH)
    cols = detect_columns(df)

    if cols["cluster"] is None:
        raise RuntimeError("Could not detect cluster/subtype column.")

    meta = df.copy()
    meta["cluster_str"] = meta[cols["cluster"]].map(standardize_cluster)
    meta = meta[meta["cluster_str"].isin(CLUSTER_ORDER)].copy()

    for key, col in cols.items():
        if col is None or key == "cluster":
            continue
        if key in CLINICAL_VARIABLES_CONTINUOUS:
            meta[key] = clean_numeric(meta[col], key)
        elif key in CLINICAL_VARIABLES_CATEGORICAL:
            meta[key] = meta[col].map(lambda x, v=key: clean_category(x, v))
        else:
            meta[key] = meta[col]

    # Main paper-level broader landscape grouping.
    meta["landscape_region_3group"] = meta["cluster_str"].map(
        {
            "C1": "Upper inflammatory/damage",
            "C3": "Upper inflammatory/damage",
            "C2": "C2 RNA/translation-stress",
            "C4": "Lower neuronal/metabolic/remodeling",
            "C5": "Lower neuronal/metabolic/remodeling",
            "C6": "Lower neuronal/metabolic/remodeling",
            "C7": "Lower neuronal/metabolic/remodeling",
        }
    )

    # Core upper-vs-lower comparison, excluding C2.
    meta["landscape_region_core"] = meta["cluster_str"].map(
        {
            "C1": "Upper inflammatory/damage",
            "C3": "Upper inflammatory/damage",
            "C4": "Lower neuronal/metabolic/remodeling",
            "C5": "Lower neuronal/metabolic/remodeling",
            "C6": "Lower neuronal/metabolic/remodeling",
            "C7": "Lower neuronal/metabolic/remodeling",
        }
    )

    # Lower landscape internal subregions only.
    meta["lower_landscape_subregion"] = meta["cluster_str"].map(
        {
            "C4": "C4 glial/remodeling",
            "C5": "C5 transporter/lysosomal",
            "C6": "C6 mitochondrial/metabolic",
            "C7": "C7 neuronal/synaptic",
        }
    )

    return meta, cols


# Mutation parsing


def gene_negative_in_text(text_upper: str, gene: str) -> bool:
    gene_aliases = [gene]
    if gene == "C9ORF72":
        gene_aliases.extend(["C9 ORF 72", "C9-ORF-72"])
    alias_re = "|".join(re.escape(a) for a in gene_aliases)

    negative_patterns = [
        rf"NEGATIVE\s+FOR\s+({alias_re})",
        rf"NO\s+({alias_re})",
        rf"({alias_re})\s+NEGATIVE",
        rf"({alias_re})\s+WILD\s*TYPE",
        rf"({alias_re})\s+WT",
        rf"WILD\s*TYPE\s+({alias_re})",
        rf"NOT\s+DETECTED.*({alias_re})",
        rf"({alias_re}).*NOT\s+DETECTED",
    ]

    return any(re.search(pat, text_upper) for pat in negative_patterns)


def gene_positive_in_text(text_upper: str, gene: str) -> bool:
    if gene_negative_in_text(text_upper, gene):
        return False

    gene_aliases = [gene]
    if gene == "C9ORF72":
        gene_aliases.extend(["C9 ORF 72", "C9-ORF-72"])
    alias_re = "|".join(re.escape(a) for a in gene_aliases)

    positive_context_patterns = [
        rf"POSITIVE\s+FOR\s+({alias_re})",
        rf"({alias_re})\s+POSITIVE",
        rf"({alias_re}).*EXPANSION",
        rf"EXPANSION.*({alias_re})",
        rf"({alias_re}).*MUTATION",
        rf"MUTATION.*({alias_re})",
        rf"({alias_re}).*VARIANT",
        rf"VARIANT.*({alias_re})",
    ]

    if any(re.search(pat, text_upper) for pat in positive_context_patterns):
        return True

    token_pattern = r"(?<![A-Z0-9])" + re.escape(gene) + r"(?![A-Z0-9])"
    if re.search(token_pattern, text_upper):
        return True

    return False


def parse_mutation_genes(raw) -> List[str]:
    s = clean_mutation_field(raw)
    if s is None or s == "No reported mutation":
        return []

    text_upper = re.sub(r"[^A-Za-z0-9]+", " ", str(s).upper())
    text_upper = re.sub(r"C9\s+ORF\s+72", "C9ORF72", text_upper)

    genes = []
    for gene in MUTATION_GENES:
        if gene_positive_in_text(text_upper, gene):
            genes.append(gene)

    return sorted(set(genes))


def add_mutation_columns(
    meta: pd.DataFrame, cols: Dict[str, Optional[str]]
) -> pd.DataFrame:
    out = meta.copy()
    raw_col = cols.get("reported_genomic_mutations")

    if raw_col is None:
        out["mutation_genes_parsed"] = [[] for _ in range(len(out))]
    else:
        out["mutation_genes_parsed"] = out[raw_col].map(parse_mutation_genes)

    # Dedicated C9 field is treated as authoritative for C9ORF72 positivity.
    if "c9orf72_status" in out.columns:
        for idx, val in out["c9orf72_status"].items():
            if val == "Yes":
                genes = set(out.at[idx, "mutation_genes_parsed"])
                genes.add("C9ORF72")
                out.at[idx, "mutation_genes_parsed"] = sorted(genes)
            elif val == "No":
                genes = [
                    g for g in out.at[idx, "mutation_genes_parsed"] if g != "C9ORF72"
                ]
                out.at[idx, "mutation_genes_parsed"] = sorted(genes)

    for gene in MUTATION_GENES:
        out[f"mutation_{gene}"] = out["mutation_genes_parsed"].map(
            lambda genes, g=gene: g in genes
        )

    counts = []
    for gene in MUTATION_GENES:
        counts.append(
            {
                "gene": gene,
                "n_samples_with_parsed_mutation": int(out[f"mutation_{gene}"].sum()),
            }
        )
    pd.DataFrame(counts).sort_values(
        "n_samples_with_parsed_mutation", ascending=False
    ).to_csv(OUT_DIR / "parsed_mutation_gene_counts.csv", index=False)

    keep_cols = [
        "cluster_str",
        "landscape_region_3group",
        "landscape_region_core",
        "lower_landscape_subregion",
        "mutation_genes_parsed",
    ]
    if "sample_id" in out.columns:
        keep_cols = ["sample_id"] + keep_cols
    if raw_col is not None:
        keep_cols.append(raw_col)
    if "c9orf72_status" in out.columns:
        keep_cols.append("c9orf72_status")

    out[keep_cols].to_csv(
        OUT_DIR / "parsed_reported_genomic_mutations_by_sample.csv", index=False
    )

    return out


# Global association analyses


def analyze_categorical_by_group(
    meta: pd.DataFrame, group_col: str, group_order: List[str]
) -> pd.DataFrame:
    rows = []

    for var in CLINICAL_VARIABLES_CATEGORICAL:
        if var not in meta.columns:
            continue

        d = meta[[group_col, var]].dropna().copy()
        d = d[d[group_col].isin(group_order)].copy()

        if len(d) < MIN_TOTAL_N:
            continue

        d[var] = collapse_rare(d[var])
        table = pd.crosstab(d[group_col], d[var])
        table = (
            table.reindex(index=[g for g in group_order if g in table.index])
            .fillna(0)
            .astype(int)
        )

        if table.shape[0] < 2 or table.shape[1] < 2:
            continue

        chi2, chi_p, dof, expected = stats.chi2_contingency(table)
        min_exp = float(np.nanmin(expected)) if expected.size else np.nan

        if min_exp < MIN_EXPECTED_FOR_ASYMPTOTIC:
            p_value = perm_chi2_p(table)
            p_source = f"permutation_chi_square_{PERMUTATION_N}"
        else:
            p_value = chi_p
            p_source = "asymptotic_chi_square"

        rows.append(
            {
                "grouping": group_col,
                "variable": var,
                "friendly_name": FRIENDLY.get(var, var),
                "test": "chi-square with permutation fallback",
                "n_total": int(len(d)),
                "n_groups": int(table.shape[0]),
                "n_categories": int(table.shape[1]),
                "chi_square": float(chi2),
                "degrees_of_freedom": int(dof),
                "chi_square_p_value": float(chi_p),
                "permutation_p_value": p_value
                if p_source.startswith("permutation")
                else np.nan,
                "p_value": p_value,
                "p_value_source": p_source,
                "cramers_v": cramers_v_from_table(table),
                "minimum_expected_count": min_exp,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = bh(out, "p_value", "fdr")
    out["significant_fdr_0_05"] = out["fdr"] < FDR_ALPHA
    return out.sort_values(["grouping", "fdr", "p_value"])


def analyze_continuous_by_group(
    meta: pd.DataFrame, group_col: str, group_order: List[str]
) -> pd.DataFrame:
    rows = []

    for var in CLINICAL_VARIABLES_CONTINUOUS:
        if var not in meta.columns:
            continue

        d = meta[[group_col, var]].dropna().copy()
        d = d[d[group_col].isin(group_order)].copy()

        groups = []
        group_ns = {}
        group_medians = {}

        for group in group_order:
            vals = d.loc[d[group_col].eq(group), var].dropna()
            if len(vals) >= MIN_GROUP_N:
                groups.append(vals.to_numpy())
                group_ns[group] = int(len(vals))
                group_medians[group] = float(np.median(vals))
            else:
                group_ns[group] = int(len(vals))
                group_medians[group] = np.nan

        if len(groups) < 2 or sum(len(g) for g in groups) < MIN_TOTAL_N:
            continue

        H, p = stats.kruskal(*groups)
        N = sum(len(g) for g in groups)
        K = len(groups)
        eps2 = (H - K + 1) / (N - K) if N > K else np.nan

        rows.append(
            {
                "grouping": group_col,
                "variable": var,
                "friendly_name": FRIENDLY.get(var, var),
                "test": "Kruskal-Wallis",
                "n_total": int(N),
                "n_groups": int(K),
                "statistic": float(H),
                "p_value": float(p),
                "epsilon_squared": float(eps2),
                "group_ns": "; ".join([f"{g}={group_ns[g]}" for g in group_order]),
                "group_medians": "; ".join(
                    [
                        f"{g}={group_medians[g]:.3g}"
                        if not pd.isna(group_medians[g])
                        else f"{g}=NA"
                        for g in group_order
                    ]
                ),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = bh(out, "p_value", "fdr")
    out["significant_fdr_0_05"] = out["fdr"] < FDR_ALPHA
    return out.sort_values(["grouping", "fdr", "p_value"])


# Enrichment analyses


def fisher_group_category_enrichment(
    meta: pd.DataFrame,
    group_col: str,
    group_order: List[str],
    variables: List[str],
) -> pd.DataFrame:
    rows = []

    for var in variables:
        if var not in meta.columns:
            continue

        d = meta[[group_col, var]].dropna().copy()
        d = d[d[group_col].isin(group_order)].copy()
        if len(d) < MIN_TOTAL_N:
            continue

        d[var] = collapse_rare(d[var])
        categories = sorted(d[var].dropna().unique())

        for group in group_order:
            if group not in set(d[group_col]):
                continue

            in_group = d[group_col].eq(group)
            n_group = int(in_group.sum())
            n_rest = int((~in_group).sum())

            if n_group < MIN_GROUP_N or n_rest < MIN_GROUP_N:
                continue

            for category in categories:
                has_cat = d[var].eq(category)

                a = int((in_group & has_cat).sum())
                b = int((in_group & ~has_cat).sum())
                c = int((~in_group & has_cat).sum())
                dd = int((~in_group & ~has_cat).sum())

                if (a + c) < MIN_CATEGORY_N:
                    continue

                table = np.array([[a, b], [c, dd]])
                odds_ratio, p_value = stats.fisher_exact(table, alternative="two-sided")

                if math.isinf(odds_ratio):
                    log2_or = np.inf
                elif odds_ratio == 0:
                    log2_or = -np.inf
                else:
                    log2_or = math.log2(odds_ratio)

                direction = (
                    "enriched"
                    if odds_ratio > 1
                    else "depleted"
                    if odds_ratio < 1
                    else "neutral"
                )

                rows.append(
                    {
                        "grouping": group_col,
                        "variable": var,
                        "friendly_name": FRIENDLY.get(var, var),
                        "category": category,
                        "group_label": group,
                        "is_exploratory_variable": var in EXPLORATORY_VARIABLES,
                        "n_group": n_group,
                        "n_rest": n_rest,
                        "category_in_group": a,
                        "category_in_rest": c,
                        "fraction_group": a / n_group if n_group else np.nan,
                        "fraction_rest": c / n_rest if n_rest else np.nan,
                        "odds_ratio": odds_ratio,
                        "log2_odds_ratio": log2_or,
                        "p_value": p_value,
                        "direction": direction,
                        "signed_neglog10_p": signed_logp(p_value, log2_or),
                    }
                )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = bh(out, "p_value", "fdr")
    out["significant_fdr_0_05"] = out["fdr"] < FDR_ALPHA
    return out.sort_values(["grouping", "fdr", "p_value"])


def fisher_group_mutation_enrichment(
    meta: pd.DataFrame,
    group_col: str,
    group_order: List[str],
) -> pd.DataFrame:
    rows = []

    for gene in MUTATION_GENES:
        col = f"mutation_{gene}"
        if col not in meta.columns:
            continue

        total_gene = int(meta[col].sum())
        if total_gene < MIN_CATEGORY_N:
            continue

        d = meta[[group_col, col]].dropna().copy()
        d = d[d[group_col].isin(group_order)].copy()

        for group in group_order:
            if group not in set(d[group_col]):
                continue

            in_group = d[group_col].eq(group)
            n_group = int(in_group.sum())
            n_rest = int((~in_group).sum())

            if n_group < MIN_GROUP_N or n_rest < MIN_GROUP_N:
                continue

            has_gene = d[col].astype(bool)
            a = int((in_group & has_gene).sum())
            b = int((in_group & ~has_gene).sum())
            c = int((~in_group & has_gene).sum())
            dd = int((~in_group & ~has_gene).sum())

            if (a + c) < MIN_CATEGORY_N:
                continue

            table = np.array([[a, b], [c, dd]])
            odds_ratio, p_value = stats.fisher_exact(table, alternative="two-sided")

            if math.isinf(odds_ratio):
                log2_or = np.inf
            elif odds_ratio == 0:
                log2_or = -np.inf
            else:
                log2_or = math.log2(odds_ratio)

            direction = (
                "enriched"
                if odds_ratio > 1
                else "depleted"
                if odds_ratio < 1
                else "neutral"
            )

            rows.append(
                {
                    "grouping": group_col,
                    "gene": gene,
                    "group_label": group,
                    "n_group": n_group,
                    "n_rest": n_rest,
                    "category_in_group": a,
                    "category_in_rest": c,
                    "fraction_group": a / n_group if n_group else np.nan,
                    "fraction_rest": c / n_rest if n_rest else np.nan,
                    "odds_ratio": odds_ratio,
                    "log2_odds_ratio": log2_or,
                    "p_value": p_value,
                    "direction": direction,
                    "signed_neglog10_p": signed_logp(p_value, log2_or),
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = bh(out, "p_value", "fdr")
    out["significant_fdr_0_05"] = out["fdr"] < FDR_ALPHA
    return out.sort_values(["grouping", "fdr", "p_value"])


# Disease-duration Cox models by landscape region


def run_cox_models(
    meta: pd.DataFrame, group_col: str, group_order: List[str]
) -> pd.DataFrame:
    try:
        from lifelines import CoxPHFitter
    except Exception as e:
        print(f"[WARN] lifelines not available, skipping Cox models: {e}")
        return pd.DataFrame()

    rows = []

    def fit_model(model_name: str, adjust: bool) -> None:
        need = [group_col, "disease_duration_months"]
        if adjust:
            need += ["age_at_symptom_onset", "sex"]

        for col in need:
            if col not in meta.columns:
                return

        d = meta[need].dropna().copy()
        d = d[d[group_col].isin(group_order)].copy()
        if len(d) < MIN_TOTAL_N:
            return

        d["event"] = 1
        d = d.rename(columns={"disease_duration_months": "duration"})

        ref = group_order[0]
        d[group_col] = pd.Categorical(
            d[group_col], categories=group_order, ordered=False
        )
        design = pd.get_dummies(d[[group_col]], drop_first=True, dtype=float)

        if adjust:
            design["age_at_symptom_onset"] = pd.to_numeric(
                d["age_at_symptom_onset"], errors="coerce"
            )
            sex_dummies = pd.get_dummies(
                d["sex"], prefix="sex", drop_first=True, dtype=float
            )
            design = pd.concat([design, sex_dummies], axis=1)

        fit_df = pd.concat(
            [
                d[["duration", "event"]].reset_index(drop=True),
                design.reset_index(drop=True),
            ],
            axis=1,
        )
        fit_df = fit_df.dropna()

        if len(fit_df) < MIN_TOTAL_N:
            return

        # Drop constant or linearly problematic columns.
        keep_cols = ["duration", "event"]
        for col in fit_df.columns:
            if col in keep_cols:
                continue
            if fit_df[col].nunique(dropna=True) > 1:
                keep_cols.append(col)
        fit_df = fit_df[keep_cols].copy()

        try:
            cph = CoxPHFitter()
            cph.fit(fit_df, duration_col="duration", event_col="event")
            summary = cph.summary.reset_index().rename(columns={"covariate": "term"})
        except Exception as e:
            rows.append(
                {
                    "grouping": group_col,
                    "model": model_name,
                    "term": "MODEL_FAILED",
                    "error": str(e),
                }
            )
            return

        for _, r in summary.iterrows():
            term = str(r["term"])
            rows.append(
                {
                    "grouping": group_col,
                    "model": model_name,
                    "reference_group": ref,
                    "term": term,
                    "hazard_ratio": float(r.get("exp(coef)", np.nan)),
                    "ci_lower": float(r.get("exp(coef) lower 95%", np.nan)),
                    "ci_upper": float(r.get("exp(coef) upper 95%", np.nan)),
                    "coef": float(r.get("coef", np.nan)),
                    "p_value": float(r.get("p", np.nan)),
                    "n": int(len(fit_df)),
                }
            )

    fit_model("unadjusted", adjust=False)
    fit_model("age_sex_adjusted", adjust=True)

    out = pd.DataFrame(rows)
    if out.empty or "p_value" not in out.columns:
        return out

    out = bh(out, "p_value", "fdr")
    out["significant_fdr_0_05"] = out["fdr"] < FDR_ALPHA
    return out


# Plotting helpers


def neglog_fdr(x) -> float:
    if pd.isna(x):
        return np.nan
    return -np.log10(max(float(x), 1e-300))


def plot_label(label: str) -> str:
    return DISPLAY_LABELS.get(str(label), str(label))


def wrap_label(text: str, width: int = 44) -> str:
    """Simple word-wrap for long axis labels without requiring textwrap import."""
    words = str(text).split()
    if not words:
        return str(text)
    lines = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return "\n".join(lines)


def _bold_axis_tick_labels(ax: plt.Axes) -> None:
    """Increase and bold axis tick labels without overcrowding dense heatmaps."""
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        current_size = float(tick_label.get_fontsize())

        if current_size <= 8.5:
            target_size = COMPACT_TICK_FONT_SIZE
        else:
            # Keep labels readable but avoid crowding in dense multi-panel figures.
            target_size = max(
                current_size,
                TICK_LABEL_FONT_SIZE,
            )
            target_size = min(
                target_size,
                TICK_LABEL_FONT_SIZE,
            )

        tick_label.set_fontsize(target_size)
        tick_label.set_fontweight(FONT_WEIGHT)


def _format_legend(ax: plt.Axes) -> None:
    legend = ax.get_legend()

    if legend is None:
        return

    for legend_text in legend.get_texts():
        legend_text.set_fontsize(LEGEND_FONT_SIZE)
        legend_text.set_fontweight(FONT_WEIGHT)

    legend_title = legend.get_title()

    if legend_title is not None:
        legend_title.set_fontsize(LEGEND_TITLE_FONT_SIZE)
        legend_title.set_fontweight(FONT_WEIGHT)


def _format_axis_table(ax: plt.Axes) -> None:
    """Make any Matplotlib table easier to read."""
    for table in ax.tables:
        table.auto_set_font_size(False)

        for (row_index, column_index), cell in table.get_celld().items():
            if row_index == 0 or column_index == -1:
                cell.set_text_props(
                    fontsize=TABLE_HEADER_FONT_SIZE,
                    fontweight=FONT_WEIGHT,
                )
            else:
                cell.set_text_props(
                    fontsize=TABLE_BODY_FONT_SIZE,
                    fontweight=FONT_WEIGHT,
                )


def _apply_publication_text_style(fig: plt.Figure) -> None:
    """
    Apply larger, bold, consistent formatting after each figure is assembled.

    Explicitly small heatmap-cell annotations remain compact so they do not
    overlap, but they are still bolded for readability.
    """
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_fontsize(FIGURE_TITLE_FONT_SIZE)
        fig._suptitle.set_fontweight(FONT_WEIGHT)

    for figure_text in fig.texts:
        if figure_text is getattr(fig, "_suptitle", None):
            continue

        figure_text.set_fontweight(FONT_WEIGHT)

        if float(figure_text.get_fontsize()) < 10:
            figure_text.set_fontsize(10)

    for ax in fig.axes:
        title_text = ax.get_title()

        if title_text:
            # Reapply the title through Axes.set_title because the underlying
            # Text object does not provide a set_pad() method.
            ax.set_title(
                title_text,
                fontsize=PANEL_TITLE_FONT_SIZE,
                fontweight=FONT_WEIGHT,
                pad=12,
            )

        if ax.get_xlabel():
            ax.xaxis.label.set_fontsize(AXIS_LABEL_FONT_SIZE)
            ax.xaxis.label.set_fontweight(FONT_WEIGHT)
            ax.xaxis.labelpad = max(ax.xaxis.labelpad, 8)

        if ax.get_ylabel():
            ax.yaxis.label.set_fontsize(AXIS_LABEL_FONT_SIZE)
            ax.yaxis.label.set_fontweight(FONT_WEIGHT)
            ax.yaxis.labelpad = max(ax.yaxis.labelpad, 8)

        ax.tick_params(
            axis="both",
            width=1.1,
        )

        _bold_axis_tick_labels(ax)
        _format_legend(ax)
        _format_axis_table(ax)

        for annotation in ax.texts:
            annotation_text = str(annotation.get_text()).strip()
            current_size = float(annotation.get_fontsize())

            # Panel letters A-F receive prominent formatting.
            if annotation_text in {"A", "B", "C", "D", "E", "F"}:
                annotation.set_fontsize(PANEL_LABEL_FONT_SIZE)
                annotation.set_fontweight(FONT_WEIGHT)
                continue

            annotation.set_fontweight(FONT_WEIGHT)

            # Keep dense heatmap-cell values compact.
            if current_size < ANNOTATION_MIN_FONT_SIZE:
                annotation.set_fontsize(ANNOTATION_MIN_FONT_SIZE)

    # Font changes can affect spacing, so re-run layout before saving.
    try:
        fig.canvas.draw()
        fig.tight_layout()
    except Exception:
        pass


def savefig_clean(fig, filename: str) -> None:
    _apply_publication_text_style(fig)

    fig.savefig(
        OUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_fdr_summary(
    global_cat: pd.DataFrame,
    global_cont: pd.DataFrame,
    grouping: str,
    filename: str,
    title: str,
) -> None:
    rows = []

    if not global_cat.empty:
        tmp = global_cat[global_cat["grouping"].eq(grouping)].copy()
        for _, r in tmp.iterrows():
            rows.append(
                {
                    "variable": r["friendly_name"],
                    "fdr": r["global_fdr"]
                    if "global_fdr" in r.index and pd.notna(r["global_fdr"])
                    else r["fdr"],
                    "source": "categorical",
                }
            )

    if not global_cont.empty:
        tmp = global_cont[global_cont["grouping"].eq(grouping)].copy()
        for _, r in tmp.iterrows():
            rows.append(
                {
                    "variable": r["friendly_name"],
                    "fdr": r["global_fdr"]
                    if "global_fdr" in r.index and pd.notna(r["global_fdr"])
                    else r["fdr"],
                    "source": "continuous",
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return

    df["score"] = df["fdr"].map(neglog_fdr)
    df = df.sort_values("score", ascending=True)

    fig_h = max(4.5, 0.50 * len(df) + 1.8)
    fig, ax = plt.subplots(figsize=(8.2, fig_h))
    ax.barh(df["variable"], df["score"])
    ax.axvline(-np.log10(FDR_ALPHA), linestyle="--", linewidth=1)
    ax.set_xlabel(
        "-log10(global FDR)",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_ylabel("")
    ax.set_title(
        title,
        fontsize=PANEL_TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    xmax = max(df["score"].max() * 1.08, -np.log10(FDR_ALPHA) * 1.2)
    ax.set_xlim(0, xmax)

    fig.tight_layout()
    savefig_clean(fig, filename)


def plot_stacked(
    meta: pd.DataFrame,
    group_col: str,
    group_order: List[str],
    var: str,
    filename: str,
    title: str,
) -> None:
    if var not in meta.columns:
        return

    d = meta[[group_col, var]].dropna().copy()
    d = d[d[group_col].isin(group_order)].copy()
    if d.empty:
        return

    d[var] = collapse_rare(d[var])
    table = pd.crosstab(d[group_col], d[var])
    table = table.reindex(index=[g for g in group_order if g in table.index]).fillna(0)
    if table.empty:
        return

    prop = table.div(table.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    bottom = np.zeros(len(prop))
    x = np.arange(len(prop))

    for cat in prop.columns:
        vals = prop[cat].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=str(cat), width=0.72)
        bottom += vals

    labels = [
        f"{plot_label(idx)}\n(n={int(table.loc[idx].sum())})" for idx in prop.index
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_ylabel(
        "Fraction within region",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_xlabel("")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        title,
        fontsize=PANEL_TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )
    legend = ax.legend(
        frameon=False,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        title=None,
        fontsize=LEGEND_FONT_SIZE,
    )

    for legend_text in legend.get_texts():
        legend_text.set_fontweight(FONT_WEIGHT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    savefig_clean(fig, filename)


def plot_box(
    meta: pd.DataFrame,
    group_col: str,
    group_order: List[str],
    var: str,
    filename: str,
    title: str,
    ylabel: str,
) -> None:
    if var not in meta.columns:
        return

    data = []
    labels = []
    for group in group_order:
        vals = (
            meta.loc[meta[group_col].eq(group), var].dropna().astype(float).to_numpy()
        )
        if len(vals) > 0:
            data.append(vals)
            labels.append(f"{plot_label(group)}\n(n={len(vals)})")

    if len(data) < 2:
        return

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    ax.boxplot(data, labels=labels, showfliers=True, patch_artist=False)
    rng = np.random.default_rng(123)
    for i, vals in enumerate(data, start=1):
        jitter = rng.normal(0, 0.045, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=18, alpha=0.55)

    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.set_title(
        title,
        fontsize=PANEL_TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    savefig_clean(fig, filename)


def make_enrichment_matrix(
    df: pd.DataFrame, grouping: str, group_order: List[str], top_n: int = 14
) -> pd.DataFrame:
    d = df[df["grouping"].eq(grouping)].copy()
    if d.empty:
        return pd.DataFrame()

    d["rank_score"] = d["signed_neglog10_p"].abs()
    top_categories = (
        d.sort_values("rank_score", ascending=False)
        .drop_duplicates(["friendly_name", "category"])
        .head(top_n)
    )

    top_keys = [
        (r["friendly_name"], r["category"]) for _, r in top_categories.iterrows()
    ]
    row_order = [f"{a}: {b}" for a, b in top_keys]
    mat = pd.DataFrame(0.0, index=row_order, columns=group_order)

    for _, r in d.iterrows():
        row_label = f"{r['friendly_name']}: {r['category']}"
        group = r["group_label"]
        if row_label in mat.index and group in mat.columns:
            mat.loc[row_label, group] = r["signed_neglog10_p"]

    return mat


def plot_enrichment_heatmap(
    df: pd.DataFrame,
    grouping: str,
    group_order: List[str],
    filename: str,
    title: str,
    top_n: int = 14,
) -> None:
    if df.empty:
        return

    mat = make_enrichment_matrix(df, grouping, group_order, top_n=top_n)
    if mat.empty:
        return

    fig_w = max(8.5, 1.9 * len(group_order) + 4.8)
    fig_h = max(5.4, 0.45 * len(mat) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(mat.to_numpy(), aspect="auto")

    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels(
        [plot_label(c) for c in mat.columns],
        rotation=0,
        ha="center",
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels(
        [wrap_label(i, width=48) for i in mat.index],
        fontsize=COMPACT_TICK_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        title,
        fontsize=PANEL_TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j, i, f"{mat.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8.5
            )

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(
        "Signed -log10(p)",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=9,
    )
    cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
    for tick_label in cbar.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    fig.tight_layout()
    savefig_clean(fig, filename)


def make_mutation_matrix(
    df: pd.DataFrame, grouping: str, group_order: List[str], top_n: int = 8
) -> pd.DataFrame:
    d = df[df["grouping"].eq(grouping)].copy()
    if d.empty:
        return pd.DataFrame()

    genes = (
        d.groupby("gene")["signed_neglog10_p"]
        .apply(lambda s: float(np.nanmax(np.abs(s))))
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    if not genes:
        return pd.DataFrame()

    mat = pd.DataFrame(0.0, index=genes, columns=group_order)

    for _, r in d.iterrows():
        gene = r["gene"]
        group = r["group_label"]
        if gene in mat.index and group in mat.columns:
            mat.loc[gene, group] = r["signed_neglog10_p"]

    return mat


def plot_mutation_heatmap(
    df: pd.DataFrame, grouping: str, group_order: List[str], filename: str, title: str
) -> None:
    if df.empty:
        return

    mat = make_mutation_matrix(df, grouping, group_order)
    if mat.empty:
        return

    fig_w = max(8.5, 1.9 * len(group_order) + 4.2)
    fig_h = max(3.9, 0.6 * len(mat) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(mat.to_numpy(), aspect="auto")

    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels(
        [plot_label(c) for c in mat.columns],
        rotation=0,
        ha="center",
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels(
        mat.index,
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_xlabel("")
    ax.set_ylabel(
        "Parsed mutation gene",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_title(
        title,
        fontsize=PANEL_TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.iloc[i, j]:.1f}", ha="center", va="center", fontsize=9)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(
        "Signed -log10(p)",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=9,
    )
    cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
    for tick_label in cbar.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    fig.tight_layout()
    savefig_clean(fig, filename)


def make_figures(meta: pd.DataFrame, mut_enrich: pd.DataFrame) -> None:
    plot_box(
        meta,
        "landscape_region_3group",
        REGION_3GROUP_ORDER,
        "disease_duration_months",
        "figure_landscape_region_disease_duration_boxplot.png",
        "Disease duration across landscape regions",
        "Disease duration (months)",
    )
    plot_stacked(
        meta,
        "landscape_region_3group",
        REGION_3GROUP_ORDER,
        "family_history",
        "figure_landscape_region_family_history.png",
        "ALS/FTD family history across landscape regions",
    )
    plot_mutation_heatmap(
        mut_enrich,
        "landscape_region_3group",
        REGION_3GROUP_ORDER,
        "figure_landscape_region_mutation_gene_enrichment_heatmap.png",
        "Parsed mutation-gene enrichment across landscape regions",
    )


# Summary


# Main


def main() -> None:
    meta, cols = load_metadata()
    meta = add_mutation_columns(meta, cols)

    grouping_specs = {
        "landscape_region_3group": REGION_3GROUP_ORDER,
        "landscape_region_core": REGION_CORE_ORDER,
        "lower_landscape_subregion": LOWER_SUBREGION_ORDER,
    }

    global_cat_all = []
    global_cont_all = []
    enrichment_all = []
    mutation_all = []
    cox_all = []

    for grouping, order in grouping_specs.items():
        global_cat_all.append(analyze_categorical_by_group(meta, grouping, order))
        global_cont_all.append(analyze_continuous_by_group(meta, grouping, order))
        enrichment_all.append(
            fisher_group_category_enrichment(
                meta, grouping, order, FOLLOWUP_CATEGORICAL
            )
        )
        mutation_all.append(fisher_group_mutation_enrichment(meta, grouping, order))
        cox_all.append(run_cox_models(meta, grouping, order))

    global_cat = (
        pd.concat([x for x in global_cat_all if not x.empty], ignore_index=True)
        if any(not x.empty for x in global_cat_all)
        else pd.DataFrame()
    )
    global_cont = (
        pd.concat([x for x in global_cont_all if not x.empty], ignore_index=True)
        if any(not x.empty for x in global_cont_all)
        else pd.DataFrame()
    )
    enrich = (
        pd.concat([x for x in enrichment_all if not x.empty], ignore_index=True)
        if any(not x.empty for x in enrichment_all)
        else pd.DataFrame()
    )
    mut_enrich = (
        pd.concat([x for x in mutation_all if not x.empty], ignore_index=True)
        if any(not x.empty for x in mutation_all)
        else pd.DataFrame()
    )
    cox = (
        pd.concat([x for x in cox_all if not x.empty], ignore_index=True)
        if any(not x.empty for x in cox_all)
        else pd.DataFrame()
    )

    if not global_cat.empty:
        global_cat = bh(global_cat, "p_value", "global_fdr")
        global_cat["global_significant_fdr_0_05"] = global_cat["global_fdr"] < FDR_ALPHA
    if not global_cont.empty:
        global_cont = bh(global_cont, "p_value", "global_fdr")
        global_cont["global_significant_fdr_0_05"] = (
            global_cont["global_fdr"] < FDR_ALPHA
        )

    meta.to_csv(OUT_DIR / "region_grouped_metadata.csv", index=False)
    global_cat.to_csv(OUT_DIR / "region_global_categorical_tests.csv", index=False)
    global_cont.to_csv(OUT_DIR / "region_global_continuous_tests.csv", index=False)
    enrich.to_csv(OUT_DIR / "region_category_enrichment.csv", index=False)
    mut_enrich.to_csv(OUT_DIR / "region_mutation_gene_enrichment.csv", index=False)
    cox.to_csv(OUT_DIR / "region_cox_disease_duration_models.csv", index=False)

    make_figures(meta, mut_enrich)

    print("=" * 78)
    print("Broader landscape-region clinical relevance analysis complete.")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 78)

    if not global_cat.empty:
        print("\nTop global categorical tests:")
        print(
            global_cat.sort_values(["global_fdr", "fdr", "p_value"])
            .head(10)
            .to_string(index=False)
        )

    if not enrich.empty:
        print("\nTop category enrichments:")
        print(enrich.sort_values(["fdr", "p_value"]).head(10).to_string(index=False))

    if not mut_enrich.empty:
        print("\nTop parsed mutation-gene enrichments:")
        print(
            mut_enrich.sort_values(["fdr", "p_value"]).head(10).to_string(index=False)
        )


if __name__ == "__main__":
    main()
