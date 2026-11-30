from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

# Allows the script to run on a remote/HPC system without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results_motor_cortex"

LABELS_PATH = RESULTS_ROOT / "labels_k7.csv"

# All tables and figures from this script are written here.
OUT_DIR = RESULTS_ROOT / "published_subtype_overlap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional explicit GSVA/pathway-activity file.
#
# Leave this as None to automatically search RESULTS_ROOT for the matrix.
# To force a particular file, replace None with a Path, for example:
#
# GSVA_PATH = RESULTS_ROOT / "gsva_scores.csv"
#
GSVA_PATH: Path | None = None


# FIGURE FORMATTING

FIGURE_WIDTH = 18.5
FIGURE_HEIGHT = 7.5

TITLE_FONT_SIZE = 17
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 12
COLORBAR_LABEL_FONT_SIZE = 13
COLORBAR_TICK_FONT_SIZE = 11
PANEL_LABEL_FONT_SIZE = 27

FONT_WEIGHT = "bold"
OUTPUT_DPI = 300

COMPOSITION_CMAP = "viridis"
SIMILARITY_CMAP = "viridis"

# Minimum number of matched pathways required for each subtype signature.
MIN_MATCHED_PATHWAYS_PER_SUBTYPE = 3


# PUBLISHED ALS SUBTYPE PATHWAY SIGNATURES

SUBTYPE_SIGNATURES = {
    "ALS-Ox": [
        "Detoxification of Reactive Oxygen Species",
        "Cellular response to mitochondrial stress",
        "Mitochondrial unfolded protein response (UPRmt)",
        "Respiratory electron transport",
        "Aerobic respiration and respiratory electron transport",
        "Formation of ATP by chemiosmotic coupling",
        "Complex I biogenesis",
        "Complex III assembly",
        "Complex IV assembly",
        "Mitochondrial biogenesis",
        "Mitochondrial Fatty Acid Beta-Oxidation",
        "Citric acid cycle (TCA cycle)",
        "PDH complex synthesizes acetyl-CoA from PYR",
        "OGDH complex synthesizes succinyl-CoA from 2-OG",
        "Mitophagy",
    ],
    "ALS-Glia": [
        "Complement cascade",
        "Alternative complement activation",
        "Lectin pathway of complement activation",
        "Terminal pathway of complement",
        "Activation of C3 and C5",
        "Regulation of Complement cascade",
        "Interferon Signaling",
        "Interferon gamma signaling",
        "Cytokine Signaling in Immune system",
        "Interleukin-1 signaling",
        "Interleukin-6 signaling",
        "TNF signaling",
        "MHC class II antigen presentation",
        "Toll-like Receptor Cascades",
        "The NLRP3 inflammasome",
    ],
    "ALS-TE": [
        "Regulation of endogenous retroelements",
        "Regulation of endogenous retroelements by KRAB-ZFP proteins",
        "Regulation of endogenous retroelements by Piwi-interacting RNAs (piRNAs)",
        "Regulation of endogenous retroelements by the Human Silencing Hub (HUSH) complex",
        "PIWI-interacting RNA (piRNA) biogenesis",
        "Gene Silencing by RNA",
        "Small interfering RNA (siRNA) biogenesis",
        "Inhibition of Host mRNA Processing and RNA Silencing",
        "Processing of Capped Intron-Containing Pre-mRNA",
        "Processing of Intronless Pre-mRNAs",
        "Processing of Capped Intronless Pre-mRNA",
        "Transport of Mature Transcript to Cytoplasm",
        "Transport of Mature mRNA derived from an Intron-Containing Transcript",
        "Nuclear RNA decay",
        "Export of Viral Ribonucleoproteins from Nucleus",
    ],
    "ALS-TD": [
        "Nonsense-Mediated Decay (NMD)",
        "Nonsense Mediated Decay (NMD) independent of the Exon Junction Complex (EJC)",
        "Nonsense Mediated Decay (NMD) enhanced by the Exon Junction Complex (EJC)",
        "mRNA Splicing",
        "mRNA Splicing - Major Pathway",
        "mRNA Splicing - Minor Pathway",
        "mRNA Editing",
        "mRNA Editing: A to I Conversion",
        "Formation of editosomes by ADAR proteins",
        "mRNA 3'-end processing",
        "mRNA Capping",
        "Deadenylation-dependent mRNA decay",
        "mRNA decay by 3' to 5' exoribonuclease",
        "mRNA decay by 5' to 3' exoribonuclease",
        "Regulation of mRNA stability by proteins that bind AU-rich elements",
    ],
    "ALS-Neu": [
        "Neuronal System",
        "Neurotransmitter receptors and postsynaptic signal transmission",
        "Transmission across Chemical Synapses",
        "Protein-protein interactions at synapses",
        "Activation of AMPA receptors",
        "Glutamate binding, activation of AMPA receptors and synaptic plasticity",
        "Activation of NMDA receptors and postsynaptic events",
        "GABA synthesis",
        "GABA receptor activation",
        "GABA synthesis, release, reuptake and degradation",
        "Muscarinic acetylcholine receptors",
        "Dopamine receptors",
        "Serotonin receptors",
        "Adenylate cyclase activating pathway",
        "Long-term potentiation",
    ],
}


# RESULT CONTAINER


@dataclass
class KnownSubtypeAssignment:
    sample_scores: pd.DataFrame
    pathway_match_summary: pd.DataFrame


# PATHWAY-NAME MATCHING


def normalize_pathway_name(value: object) -> str:
    """
    Normalize pathway names so that names such as:

        REACTOME_RESPIRATORY_ELECTRON_TRANSPORT
        Respiratory electron transport

    can be matched reliably.
    """
    text = str(value).strip()

    text = re.sub(
        r"^(REACTOME|HALLMARK|KEGG|BIOCARTA|WP|WIKIPATHWAYS)[_:\-\s]+",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = text.replace("_", " ")
    text = text.replace("/", " ")

    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


def all_signature_pathways(
    subtype_signatures: dict[str, list[str]] = SUBTYPE_SIGNATURES,
) -> list[str]:
    pathways: list[str] = []

    for subtype_pathways in subtype_signatures.values():
        pathways.extend(subtype_pathways)

    return list(dict.fromkeys(pathways))


def count_signature_matches(values: Iterable[object]) -> int:
    available = {normalize_pathway_name(value) for value in values}
    wanted = {normalize_pathway_name(pathway) for pathway in all_signature_pathways()}

    return len(available.intersection(wanted))


def match_signatures_to_matrix(
    pathway_activity: pd.DataFrame,
    subtype_signatures: dict[str, list[str]] = SUBTYPE_SIGNATURES,
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """
    Match each requested signature pathway to an actual row in the GSVA matrix.

    Matching is case-insensitive and tolerates underscores, punctuation, and
    common database prefixes such as REACTOME_.
    """
    normalized_to_actual: dict[str, str] = {}

    for actual_name in pathway_activity.index.astype(str):
        normalized = normalize_pathway_name(actual_name)

        if normalized and normalized not in normalized_to_actual:
            normalized_to_actual[normalized] = actual_name

    matched_signatures: dict[str, list[str]] = {}
    summary_rows: list[dict[str, object]] = []

    for subtype, requested_pathways in subtype_signatures.items():
        matched_actual: list[str] = []
        matched_requested: list[str] = []
        missing_requested: list[str] = []

        for requested in requested_pathways:
            actual = normalized_to_actual.get(normalize_pathway_name(requested))

            if actual is None:
                missing_requested.append(requested)
            else:
                matched_requested.append(requested)
                matched_actual.append(actual)

        # Avoid duplicate weighting if multiple requested names map to one row.
        matched_actual = list(dict.fromkeys(matched_actual))

        if len(matched_actual) < MIN_MATCHED_PATHWAYS_PER_SUBTYPE:
            raise ValueError(
                f"{subtype} matched only {len(matched_actual)} pathways in the "
                f"GSVA matrix. At least {MIN_MATCHED_PATHWAYS_PER_SUBTYPE} are "
                "required.\n\n"
                f"Matched pathways:\n{matched_actual}\n\n"
                f"Missing pathways:\n{missing_requested}"
            )

        matched_signatures[subtype] = matched_actual

        summary_rows.append(
            {
                "published_subtype": subtype,
                "n_requested_pathways": len(requested_pathways),
                "n_matched_pathways": len(matched_actual),
                "matched_fraction": (
                    len(matched_actual) / len(requested_pathways)
                    if requested_pathways
                    else np.nan
                ),
                "matched_requested_pathways": ";".join(matched_requested),
                "matched_matrix_rows": ";".join(matched_actual),
                "missing_requested_pathways": ";".join(missing_requested),
            }
        )

    return matched_signatures, pd.DataFrame(summary_rows)


# AUTOMATIC GSVA-MATRIX DISCOVERY AND LOADING

SUPPORTED_MATRIX_SUFFIXES = {
    ".csv",
    ".tsv",
    ".txt",
    ".pkl",
    ".pickle",
    ".parquet",
}


def read_matrix_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        matrix = pd.read_csv(path, index_col=0)
    elif suffix in {".tsv", ".txt"}:
        matrix = pd.read_csv(path, sep="\t", index_col=0)
    elif suffix in {".pkl", ".pickle"}:
        matrix = pd.read_pickle(path)
    elif suffix == ".parquet":
        matrix = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported matrix file type: {path}")

    if not isinstance(matrix, pd.DataFrame):
        raise TypeError(f"Loaded object is not a DataFrame: {path}")

    matrix = matrix.copy()
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)

    matrix = matrix.apply(pd.to_numeric, errors="coerce")
    matrix = matrix.dropna(axis=0, how="all")
    matrix = matrix.dropna(axis=1, how="all")

    if matrix.empty:
        raise ValueError(f"Matrix contained no numeric data: {path}")

    return matrix


def orient_pathway_activity_matrix(
    matrix: pd.DataFrame,
    sample_ids: set[str],
) -> tuple[pd.DataFrame, int, int]:
    """
    Orient a matrix as pathways x samples.

    Returns:
        oriented matrix,
        number of signature pathway matches,
        number of sample-ID matches.
    """
    row_pathway_matches = count_signature_matches(matrix.index)
    col_pathway_matches = count_signature_matches(matrix.columns)

    row_sample_matches = len(set(matrix.index.astype(str)).intersection(sample_ids))
    col_sample_matches = len(set(matrix.columns.astype(str)).intersection(sample_ids))

    keep_score = (row_pathway_matches * 10_000) + col_sample_matches
    transpose_score = (col_pathway_matches * 10_000) + row_sample_matches

    if transpose_score > keep_score:
        oriented = matrix.T.copy()
        pathway_matches = col_pathway_matches
        sample_matches = row_sample_matches
    else:
        oriented = matrix.copy()
        pathway_matches = row_pathway_matches
        sample_matches = col_sample_matches

    oriented.index = oriented.index.astype(str)
    oriented.columns = oriented.columns.astype(str)

    return oriented, pathway_matches, sample_matches


def candidate_gsva_files() -> list[Path]:
    preferred_names = [
        "pathway_activity.csv",
        "pathway_activity_matrix.csv",
        "gsva_scores.csv",
        "gsva_score_matrix.csv",
        "gsva_matrix.csv",
        "gsva_pathway_activity.csv",
        "pathway_scores.csv",
        "pathway_score_matrix.csv",
        "pathway_profiles.csv",
        "pathway_activity.pkl",
        "gsva_scores.pkl",
    ]

    candidates: list[Path] = []

    for name in preferred_names:
        candidate = RESULTS_ROOT / name

        if candidate.exists():
            candidates.append(candidate)

    search_terms = (
        "gsva",
        "pathway",
        "ssgsea",
        "enrichment",
    )

    if RESULTS_ROOT.exists():
        for path in RESULTS_ROOT.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in SUPPORTED_MATRIX_SUFFIXES:
                continue

            # Do not re-read outputs generated by this analysis.
            if OUT_DIR in path.parents:
                continue

            lower_name = path.name.lower()

            if any(term in lower_name for term in search_terms):
                candidates.append(path)

    # Preserve order while removing duplicates.
    return list(dict.fromkeys(candidates))


def load_pathway_activity_matrix(
    labels: pd.DataFrame,
    explicit_path: Path | None = GSVA_PATH,
) -> tuple[pd.DataFrame, Path]:
    """
    Load the GSVA matrix.

    If GSVA_PATH is None, candidate files are evaluated automatically and the
    file with the largest pathway-signature overlap is selected.
    """
    sample_ids = set(labels["sample_id"].astype(str))

    if explicit_path is not None:
        explicit_path = Path(explicit_path)

        if not explicit_path.exists():
            raise FileNotFoundError(
                f"The explicitly configured GSVA_PATH does not exist:\n{explicit_path}"
            )

        matrix = read_matrix_file(explicit_path)
        oriented, pathway_matches, sample_matches = orient_pathway_activity_matrix(
            matrix,
            sample_ids,
        )

        print(
            f"Loaded explicit pathway matrix: {explicit_path}\n"
            f"  signature pathway matches: {pathway_matches}\n"
            f"  cluster-label sample matches: {sample_matches}"
        )

        return oriented, explicit_path

    candidates = candidate_gsva_files()

    if not candidates:
        raise FileNotFoundError(
            "Could not find a GSVA/pathway-activity matrix automatically under:\n"
            f"{RESULTS_ROOT}\n\n"
            "Set GSVA_PATH near the top of this script to the correct file."
        )

    evaluated: list[tuple[int, int, int, Path, pd.DataFrame]] = []
    failures: list[str] = []

    for candidate in candidates:
        try:
            matrix = read_matrix_file(candidate)

            oriented, pathway_matches, sample_matches = orient_pathway_activity_matrix(
                matrix,
                sample_ids,
            )

            # Prefer pathway overlap first, then sample overlap, then matrix size.
            evaluated.append(
                (
                    pathway_matches,
                    sample_matches,
                    oriented.shape[0] * oriented.shape[1],
                    candidate,
                    oriented,
                )
            )

        except Exception as exc:
            failures.append(f"{candidate}: {exc}")

    if not evaluated:
        failure_text = "\n".join(failures[:20])

        raise RuntimeError(
            "Candidate pathway files were found, but none could be loaded.\n\n"
            f"{failure_text}"
        )

    evaluated.sort(
        key=lambda item: (item[0], item[1], item[2]),
        reverse=True,
    )

    pathway_matches, sample_matches, _, selected_path, selected_matrix = evaluated[0]

    if pathway_matches < MIN_MATCHED_PATHWAYS_PER_SUBTYPE:
        ranked = "\n".join(
            (
                f"- {path}: pathway matches={pm}, sample matches={sm}, "
                f"shape={matrix.shape}"
            )
            for pm, sm, _, path, matrix in evaluated[:15]
        )

        raise ValueError(
            "Automatic discovery did not find a matrix with enough published-"
            "subtype pathway matches.\n\n"
            f"Top candidates:\n{ranked}\n\n"
            "Set GSVA_PATH near the top of the script to the correct pathway "
            "activity matrix."
        )

    print("Automatically selected pathway-activity matrix:")
    print(f"  {selected_path}")
    print(f"  shape: {selected_matrix.shape}")
    print(f"  signature pathway matches: {pathway_matches}")
    print(f"  cluster-label sample matches: {sample_matches}")

    return selected_matrix, selected_path


# LABEL LOADING


def load_cluster_labels(labels_path: Path) -> pd.DataFrame:
    if not labels_path.exists():
        raise FileNotFoundError(f"Could not find cluster-label file:\n{labels_path}")

    df = pd.read_csv(labels_path)

    if df.empty or df.shape[1] < 2:
        raise ValueError(
            f"Cluster-label file must contain at least two columns:\n{labels_path}"
        )

    sample_candidates = [
        column for column in df.columns if "sample" in str(column).lower()
    ]

    cluster_candidates = [
        column for column in df.columns if "cluster" in str(column).lower()
    ]

    if sample_candidates and cluster_candidates:
        sample_column = sample_candidates[0]
        cluster_column = cluster_candidates[0]
    else:
        sample_column = df.columns[0]
        cluster_column = df.columns[1]

    labels = pd.DataFrame(
        {
            "sample_id": df[sample_column].astype(str),
            "cluster": pd.to_numeric(df[cluster_column], errors="coerce"),
        }
    )

    labels = labels.dropna(subset=["sample_id", "cluster"]).copy()

    if np.all(np.isclose(labels["cluster"], np.round(labels["cluster"]))):
        labels["cluster"] = labels["cluster"].astype(int)

    labels = labels.drop_duplicates(subset=["sample_id"], keep="first")

    return labels


# PATHWAY-SCORE CALCULATION


def zscore_pathways_across_samples(
    pathway_activity: pd.DataFrame,
) -> pd.DataFrame:
    """
    Z-score each pathway across samples.

    Input orientation:
        rows = pathways
        columns = samples
    """
    means = pathway_activity.mean(axis=1)
    stds = pathway_activity.std(axis=1, ddof=0).replace(0, np.nan)

    z_scores = pathway_activity.sub(means, axis=0).div(stds, axis=0)

    return z_scores.fillna(0.0)


def compute_sample_subtype_scores(
    pathway_activity: pd.DataFrame,
) -> KnownSubtypeAssignment:
    """
    Calculate a relative pathway-signature score for every sample.

    For subtype S:

        score(S) =
            mean(z-scored pathways belonging to S)
            -
            mean(z-scored pathways belonging to all other subtype signatures)
    """
    pathway_activity = pathway_activity.copy()
    pathway_activity.index = pathway_activity.index.astype(str)
    pathway_activity.columns = pathway_activity.columns.astype(str)

    matched_signatures, match_summary = match_signatures_to_matrix(
        pathway_activity,
        SUBTYPE_SIGNATURES,
    )

    z_pathways = zscore_pathways_across_samples(pathway_activity)

    subtype_scores: dict[str, pd.Series] = {}

    for subtype, subtype_pathways in matched_signatures.items():
        other_pathways: list[str] = []

        for other_subtype, other_subtype_pathways in matched_signatures.items():
            if other_subtype != subtype:
                other_pathways.extend(other_subtype_pathways)

        other_pathways = list(dict.fromkeys(other_pathways))

        subtype_mean = z_pathways.loc[subtype_pathways].mean(axis=0)
        other_mean = z_pathways.loc[other_pathways].mean(axis=0)

        subtype_scores[subtype] = subtype_mean - other_mean

    sample_scores = pd.DataFrame(subtype_scores)
    sample_scores.index.name = "sample_id"

    subtype_columns = list(SUBTYPE_SIGNATURES.keys())

    sample_scores["best_known_subtype"] = sample_scores[subtype_columns].idxmax(axis=1)

    sample_scores["best_score"] = sample_scores[subtype_columns].max(axis=1)

    ordered_values = np.sort(
        sample_scores[subtype_columns].to_numpy(dtype=float),
        axis=1,
    )

    sample_scores["second_best_score"] = ordered_values[:, -2]

    def second_best_subtype(row: pd.Series) -> str:
        ordered = row[subtype_columns].sort_values(ascending=False)
        return str(ordered.index[1])

    sample_scores["second_best_known_subtype"] = sample_scores.apply(
        second_best_subtype,
        axis=1,
    )

    sample_scores["assignment_confidence"] = (
        sample_scores["best_score"] - sample_scores["second_best_score"]
    )

    return KnownSubtypeAssignment(
        sample_scores=sample_scores.reset_index(),
        pathway_match_summary=match_summary,
    )


# CLUSTER-LEVEL TABLES


def build_cluster_level_tables(
    sample_scores: pd.DataFrame,
    cluster_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores = sample_scores.copy()
    scores["sample_id"] = scores["sample_id"].astype(str)

    labels = cluster_labels.copy()
    labels["sample_id"] = labels["sample_id"].astype(str)

    merged = labels.merge(scores, on="sample_id", how="inner")

    if merged.empty:
        raise ValueError(
            "No overlapping sample IDs were found between labels_k7.csv and "
            "the GSVA pathway-activity matrix."
        )

    subtype_order = list(SUBTYPE_SIGNATURES.keys())
    cluster_order = sorted(merged["cluster"].unique().tolist())

    composition = pd.crosstab(
        merged["cluster"],
        merged["best_known_subtype"],
        normalize="index",
    )

    composition = composition.reindex(
        index=cluster_order,
        columns=subtype_order,
        fill_value=0.0,
    )

    mean_scores = (
        merged.groupby("cluster")[subtype_order]
        .mean()
        .reindex(index=cluster_order, columns=subtype_order)
    )

    composition.index.name = "cluster"
    mean_scores.index.name = "cluster"

    return merged, composition, mean_scores


# FIGURE HELPERS


def cluster_tick_labels(index: pd.Index) -> list[str]:
    labels: list[str] = []

    for value in index:
        text = str(value)

        if text.lower().startswith("cluster"):
            labels.append(text)
        elif text.upper().startswith("C") and text[1:].isdigit():
            labels.append(f"Cluster {text[1:]}")
        else:
            labels.append(f"Cluster {text}")

    return labels


def format_heatmap_axis(
    ax: plt.Axes,
    xlabels: list[str],
    ylabels: list[str],
    xlabel: str,
    ylabel: str,
    title: str,
) -> None:
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_yticks(np.arange(len(ylabels)))

    ax.set_xticklabels(
        xlabels,
        rotation=45,
        ha="right",
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_yticklabels(
        ylabels,
        fontsize=TICK_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
    )

    ax.set_xlabel(
        xlabel,
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=10,
    )

    ax.set_ylabel(
        ylabel,
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=10,
    )

    ax.set_title(
        title,
        fontsize=TITLE_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        pad=14,
    )

    ax.tick_params(
        axis="both",
        width=1.2,
        length=4,
    )


def format_colorbar(
    colorbar,
    label: str,
) -> None:
    colorbar.set_label(
        label,
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=10,
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FONT_SIZE,
        width=1.1,
    )

    for tick_label in colorbar.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)


# FIGURE GENERATION


def plot_panel_a(
    composition: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 7.0))

    image = ax.imshow(
        composition.to_numpy(dtype=float),
        aspect="auto",
        interpolation="nearest",
        cmap=COMPOSITION_CMAP,
        vmin=0.0,
        vmax=1.0,
    )

    format_heatmap_axis(
        ax=ax,
        xlabels=list(composition.columns),
        ylabels=cluster_tick_labels(composition.index),
        xlabel="Published subtype",
        ylabel="Clusters",
        title="Published Subtype Composition Within Each Cluster",
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    format_colorbar(
        colorbar,
        "Proportion of samples",
    )

    fig.tight_layout()

    fig.savefig(
        out_path,
        dpi=OUTPUT_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_panel_b(
    mean_scores: pd.DataFrame,
    out_path: Path,
) -> None:
    values = mean_scores.to_numpy(dtype=float)
    max_abs = np.nanmax(np.abs(values))

    if not np.isfinite(max_abs) or max_abs == 0:
        max_abs = 1.0

    fig, ax = plt.subplots(figsize=(9.2, 7.0))

    image = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap=SIMILARITY_CMAP,
        vmin=-max_abs,
        vmax=max_abs,
    )

    format_heatmap_axis(
        ax=ax,
        xlabels=list(mean_scores.columns),
        ylabels=cluster_tick_labels(mean_scores.index),
        xlabel="Published subtype",
        ylabel="Clusters",
        title=(
            f"Similarity of {mean_scores.shape[0]} Clusters "
            "to Published ALS Subtypes"
        ),
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    format_colorbar(
        colorbar,
        "Mean published subtype score",
    )

    fig.tight_layout()

    fig.savefig(
        out_path,
        dpi=OUTPUT_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_combined_figure(
    composition: pd.DataFrame,
    mean_scores: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> None:
    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        constrained_layout=True,
    )

    ax_a, ax_b = axes

    # -------------------------------------------------------------------------
    # Panel A
    # -------------------------------------------------------------------------
    image_a = ax_a.imshow(
        composition.to_numpy(dtype=float),
        aspect="auto",
        interpolation="nearest",
        cmap=COMPOSITION_CMAP,
        vmin=0.0,
        vmax=1.0,
    )

    format_heatmap_axis(
        ax=ax_a,
        xlabels=list(composition.columns),
        ylabels=cluster_tick_labels(composition.index),
        xlabel="Published subtype",
        ylabel="Clusters",
        title="Published Subtype Composition Within Each Cluster",
    )

    colorbar_a = fig.colorbar(
        image_a,
        ax=ax_a,
        fraction=0.046,
        pad=0.04,
    )

    format_colorbar(
        colorbar_a,
        "Proportion of samples",
    )

    ax_a.text(
        -0.16,
        1.12,
        "A",
        transform=ax_a.transAxes,
        fontsize=PANEL_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        ha="left",
        va="top",
    )

    # -------------------------------------------------------------------------
    # Panel B
    # -------------------------------------------------------------------------
    score_values = mean_scores.to_numpy(dtype=float)
    max_abs = np.nanmax(np.abs(score_values))

    if not np.isfinite(max_abs) or max_abs == 0:
        max_abs = 1.0

    image_b = ax_b.imshow(
        score_values,
        aspect="auto",
        interpolation="nearest",
        cmap=SIMILARITY_CMAP,
        vmin=-max_abs,
        vmax=max_abs,
    )

    format_heatmap_axis(
        ax=ax_b,
        xlabels=list(mean_scores.columns),
        ylabels=cluster_tick_labels(mean_scores.index),
        xlabel="Published subtype",
        ylabel="Clusters",
        title=(
            f"Similarity of {mean_scores.shape[0]} Clusters "
            "to Published ALS Subtypes"
        ),
    )

    colorbar_b = fig.colorbar(
        image_b,
        ax=ax_b,
        fraction=0.046,
        pad=0.04,
    )

    format_colorbar(
        colorbar_b,
        "Mean published subtype score",
    )

    ax_b.text(
        -0.16,
        1.12,
        "B",
        transform=ax_b.transAxes,
        fontsize=PANEL_LABEL_FONT_SIZE,
        fontweight=FONT_WEIGHT,
        ha="left",
        va="top",
    )

    fig.savefig(
        png_path,
        dpi=OUTPUT_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


# SAVE OUTPUTS


def save_outputs(
    assignment: KnownSubtypeAssignment,
    cluster_labels: pd.DataFrame,
    selected_matrix_path: Path,
) -> dict[str, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    merged, composition, mean_scores = build_cluster_level_tables(
        assignment.sample_scores,
        cluster_labels,
    )

    outputs = {
        "sample_scores": OUT_DIR / "sample_known_subtype_pathway_scores.csv",
        "sample_scores_with_clusters": (
            OUT_DIR / "sample_known_subtype_pathway_scores_with_clusters.csv"
        ),
        "pathway_match_summary": (
            OUT_DIR / "published_subtype_pathway_match_summary.csv"
        ),
        "cluster_composition": (
            OUT_DIR / "cluster_published_subtype_pathway_composition.csv"
        ),
        "cluster_mean_scores": (
            OUT_DIR / "cluster_mean_published_subtype_pathway_scores.csv"
        ),
        "panel_a": (
            OUT_DIR / "figure_published_subtype_pathway_composition_heatmap.png"
        ),
        "panel_b": (OUT_DIR / "figure_published_subtype_pathway_score_heatmap.png"),
        "combined_png": (
            OUT_DIR / "figure_published_subtype_pathway_comparison_AB.png"
        ),
        "combined_pdf": (
            OUT_DIR / "figure_published_subtype_pathway_comparison_AB.pdf"
        ),
        "run_information": (
            OUT_DIR / "published_subtype_pathway_comparison_run_information.txt"
        ),
    }

    assignment.sample_scores.to_csv(
        outputs["sample_scores"],
        index=False,
    )

    merged.to_csv(
        outputs["sample_scores_with_clusters"],
        index=False,
    )

    assignment.pathway_match_summary.to_csv(
        outputs["pathway_match_summary"],
        index=False,
    )

    composition.to_csv(
        outputs["cluster_composition"],
    )

    mean_scores.to_csv(
        outputs["cluster_mean_scores"],
    )

    plot_panel_a(
        composition,
        outputs["panel_a"],
    )

    plot_panel_b(
        mean_scores,
        outputs["panel_b"],
    )

    plot_combined_figure(
        composition,
        mean_scores,
        outputs["combined_png"],
        outputs["combined_pdf"],
    )

    run_lines = [
        "PUBLISHED ALS SUBTYPE PATHWAY-LEVEL COMPARISON",
        "=" * 58,
        "",
        f"Selected GSVA/pathway matrix: {selected_matrix_path}",
        f"Cluster-label file: {LABELS_PATH}",
        f"Output directory: {OUT_DIR}",
        f"Samples with matched cluster labels: {len(merged)}",
        f"Clusters included: {sorted(merged['cluster'].unique().tolist())}",
        "",
        "Output files:",
    ]

    for name, path in outputs.items():
        if name != "run_information":
            run_lines.append(f"- {name}: {path}")

    outputs["run_information"].write_text(
        "\n".join(run_lines),
        encoding="utf-8",
    )

    return outputs


# MAIN


def main() -> None:
    print("=" * 82)
    print("Published ALS subtype pathway-level comparison")
    print("=" * 82)

    print(f"\nLoading cluster labels:\n{LABELS_PATH}")
    cluster_labels = load_cluster_labels(LABELS_PATH)

    print(f"\nLoaded {len(cluster_labels)} labeled samples.")
    print("Cluster counts:")
    print(cluster_labels["cluster"].value_counts().sort_index().to_string())

    print("\nLocating and loading the GSVA/pathway-activity matrix...")
    pathway_activity, selected_matrix_path = load_pathway_activity_matrix(
        labels=cluster_labels,
        explicit_path=GSVA_PATH,
    )

    print("\nComputing sample-level published-subtype pathway scores...")
    assignment = compute_sample_subtype_scores(pathway_activity)

    print("\nPathway matching summary:")
    print(
        assignment.pathway_match_summary[
            [
                "published_subtype",
                "n_requested_pathways",
                "n_matched_pathways",
                "matched_fraction",
            ]
        ].to_string(index=False)
    )

    print("\nSaving tables and figures...")
    outputs = save_outputs(
        assignment=assignment,
        cluster_labels=cluster_labels,
        selected_matrix_path=selected_matrix_path,
    )

    print("\nDone. Outputs were saved to:")
    print(OUT_DIR.resolve())

    print("\nMain combined figure:")
    print(outputs["combined_png"].resolve())

    print("\nSeparate panels:")
    print(outputs["panel_a"].resolve())
    print(outputs["panel_b"].resolve())


if __name__ == "__main__":
    main()
