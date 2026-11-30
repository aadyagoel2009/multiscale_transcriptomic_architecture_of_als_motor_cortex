"""Plot the upper and lower family network results for Figure 6A–B."""

from __future__ import annotations

from pathlib import Path
import textwrap
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project paths

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results_motor_cortex"
FIG_DIR = RESULTS_DIR / "network_analysis_figures_v2"

C1C3_BACKBONE_DIR = RESULTS_DIR / "results_c1_c3_backbone"
C1C3_REFINEMENT_DIR = RESULTS_DIR / "results_c1_c3_refinement"
C1C3_BRIDGE_DIR = RESULTS_DIR / "results_c1_c3_bridge"

LOWER_BACKBONE_DIR = RESULTS_DIR / "results_c5_c6_c7_backbone"
LOWER_REFINEMENT_DIR = RESULTS_DIR / "results_c5_c6_c7_refinement"
LOWER_BRIDGE_DIR = RESULTS_DIR / "results_c5_c6_c7_bridge"

FIG_DIR.mkdir(parents=True, exist_ok=True)


# Style settings

COLORS = {
    "C1": "#D95F02",
    "C3": "#E7298A",
    "C5": "#1B9E77",
    "C6": "#E6AB02",
    "C7": "#1F78B4",
    "bridge": "#7A7A7A",
    "C5_C7_bridge": "#55A868",
    "C6_C7_bridge": "#C9A227",
    "blue": "#2F6FB0",
    "teal": "#159895",
    "dark": "#222222",
    "light_gray": "#F4F4F4",
    "mid_gray": "#BDBDBD",
}

MODULE_COLORS = [
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14F",
    "#EDC948",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
]

# Centralized figure-text settings.
BASE_FONT_SIZE = 10.5
AXES_TITLE_SIZE = 14
AXIS_LABEL_SIZE = 12
TICK_LABEL_SIZE = 10
FIGURE_TITLE_SIZE = 18
PANEL_LABEL_SIZE = 16
COLORBAR_LABEL_SIZE = 11
COLORBAR_TICK_SIZE = 9.5

FONT_WEIGHT = "bold"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": BASE_FONT_SIZE,
        "axes.titlesize": AXES_TITLE_SIZE,
        "axes.titleweight": FONT_WEIGHT,
        "axes.labelsize": AXIS_LABEL_SIZE,
        "axes.labelweight": FONT_WEIGHT,
        "xtick.labelsize": TICK_LABEL_SIZE,
        "ytick.labelsize": TICK_LABEL_SIZE,
        "figure.titlesize": FIGURE_TITLE_SIZE,
        "figure.titleweight": FONT_WEIGHT,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# Hard-coded biological labels from your interpretation

C1C3_BACKBONE_LABELS = {
    1: "intracellular trafficking /\nimmune-vesicle regulation",
    2: "Rho GTPase /\ncytoskeletal remodeling",
    3: "neuronal / synaptic\ntrafficking + stress",
    4: "ribosomal translation /\nsynaptic response",
    5: "mitochondrial-encoded\ntranslation / respiration",
    6: "nuclear mitochondrial\nmetabolism",
    7: "protocadherin\ncell adhesion",
    8: "oligodendrocyte / myelin /\nglial lipid",
}

LOWER_BACKBONE_LABELS = {
    1: "synaptic vesicle /\nneuronal signaling",
    2: "vacuolar / immune /\nprotein handling",
    3: "membrane trafficking /\nglial-lipid / Rho",
    4: "stress / RNA-chromatin /\ncytoskeletal regulation",
    5: "ribosomal translation /\nprotein synthesis",
    6: "endocytosis /\nvesicle transport",
    7: "NMDA / postsynaptic\nsignaling",
}

GROUP_LABELS = {
    "C1_core": "C1 core\nlipid-inflammatory /\nmembrane remodeling",
    "C3_core": "C3 core\napoptosis / damage /\nstress response",
    "C1_C3_bridge": "C1/C3 bridge\norganized upper-family\nintermediate",
    "C5_core": "C5 core\nglial / lipid /\ntransport",
    "C6_core": "C6 core\nmetabolic /\nvacuolar",
    "C7_core": "C7 core\nneuronal /\nsynaptic",
    "C5_C7_bridge": "C5/C7 bridge\nneuronal /\nglial-membrane",
    "C6_C7_bridge": "C6/C7 bridge\nneuronal /\nmetabolic-translation",
}


# General file helpers


def save_fig(fig: plt.Figure, name: str) -> None:
    png = FIG_DIR / f"{name}.png"
    pdf = FIG_DIR / f"{name}.pdf"
    fig.savefig(png, bbox_inches="tight", dpi=300)
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        warnings.warn(f"Missing file: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def find_file(
    folder: Path, names: list[str], patterns: list[str] | None = None
) -> Path | None:
    for name in names:
        p = folder / name
        if p.exists():
            return p

    if patterns:
        for pattern in patterns:
            matches = sorted(folder.glob(pattern))
            if matches:
                return matches[0]

    return None


def wrap(s: str, width: int = 24) -> str:
    return "\n".join(textwrap.wrap(str(s), width=width))


def clean_symbol(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x)
    if s.lower() == "nan":
        return ""
    return s


def get_symbol_col(df: pd.DataFrame) -> str | None:
    for c in ["gene_symbol", "symbol", "ensembl_id", "gene"]:
        if c in df.columns:
            return c
    return None


def get_module_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if "module" in str(c).lower():
            return c
    return None


def get_weight_col(df: pd.DataFrame) -> str | None:
    for c in ["weighted_degree", "weighted_degree_diff"]:
        if c in df.columns:
            return c
    for c in df.columns:
        if "weighted" in str(c).lower():
            return c
    return None


# Load module and hub outputs robustly


def load_run_summary(folder: Path) -> dict[str, str]:
    p = find_file(
        folder,
        names=["run_summary.csv", "combined_run_summary.csv"],
        patterns=["*summary.csv"],
    )
    if p is None:
        return {}

    df = safe_read_csv(p)
    if df.empty:
        return {}

    if {"metric", "value"}.issubset(df.columns):
        return dict(zip(df["metric"].astype(str), df["value"].astype(str)))

    return {}


def load_module_sizes(folder: Path) -> pd.DataFrame:
    p = find_file(
        folder,
        names=["module_sizes.csv"],
        patterns=["*_module_sizes.csv"],
    )
    if p is None:
        return pd.DataFrame(columns=["module", "size"])

    df = safe_read_csv(p)
    if df.empty:
        return pd.DataFrame(columns=["module", "size"])

    cols = list(df.columns)
    module_col = None
    size_col = None

    for c in cols:
        if "module" in str(c).lower():
            module_col = c
            break

    for c in cols:
        low = str(c).lower()
        if "size" in low or "n_genes" in low or "count" in low:
            size_col = c
            break

    if module_col is None:
        module_col = cols[0]
    if size_col is None:
        # use second column if possible
        size_col = cols[1] if len(cols) > 1 else cols[0]

    out = df[[module_col, size_col]].copy()
    out.columns = ["module", "size"]
    out["module"] = pd.to_numeric(out["module"], errors="coerce")
    out["size"] = pd.to_numeric(out["size"], errors="coerce")
    out = out.dropna().sort_values("module")
    out["module"] = out["module"].astype(int)
    out["size"] = out["size"].astype(int)

    return out


def load_top_hubs(folder: Path) -> pd.DataFrame:
    p = find_file(
        folder,
        names=[
            "top_hubs_per_module_with_symbols.csv",
            "top_hubs_per_module.csv",
        ],
        patterns=[
            "*_top_hubs_with_symbols.csv",
            "*_top_hubs.csv",
            "*hub_scores.csv",
        ],
    )

    if p is None:
        return pd.DataFrame()

    return safe_read_csv(p)


def top_hub_symbols_by_module(folder: Path, top_n: int = 3) -> dict[int, str]:
    hubs = load_top_hubs(folder)
    if hubs.empty:
        return {}

    module_col = get_module_col(hubs)
    symbol_col = get_symbol_col(hubs)
    weight_col = get_weight_col(hubs)

    if module_col is None or symbol_col is None:
        return {}

    hubs = hubs.copy()
    hubs[module_col] = pd.to_numeric(hubs[module_col], errors="coerce")
    hubs = hubs.dropna(subset=[module_col])
    hubs[module_col] = hubs[module_col].astype(int)

    if weight_col is not None:
        hubs[weight_col] = pd.to_numeric(hubs[weight_col], errors="coerce").fillna(0)
        hubs = hubs.sort_values([module_col, weight_col], ascending=[True, False])

    out = {}
    for module, sub in hubs.groupby(module_col):
        symbols = [clean_symbol(x) for x in sub[symbol_col].tolist()]
        symbols = [s for s in symbols if s]
        out[int(module)] = ", ".join(symbols[:top_n])

    return out


def summary_metric(summary: dict[str, str], key: str, default: str = "NA") -> str:
    return str(summary.get(key, default))


# Plot helpers


def bold_tick_labels(ax: plt.Axes) -> None:
    """Make all visible x- and y-axis tick labels bold."""
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.07,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE,
        fontweight=FONT_WEIGHT,
        va="top",
        ha="left",
    )


def plot_module_size_bars(
    ax: plt.Axes,
    folder: Path,
    title: str,
    module_labels: dict[int, str],
    color: str = "#4E79A7",
) -> None:
    sizes = load_module_sizes(folder)
    hub_map = top_hub_symbols_by_module(folder, top_n=3)

    if sizes.empty:
        ax.text(0.5, 0.5, "module_sizes.csv not found", ha="center", va="center")
        ax.axis("off")
        return

    sizes = sizes.sort_values("module")
    x = np.arange(len(sizes))
    bar_colors = [MODULE_COLORS[i % len(MODULE_COLORS)] for i in range(len(sizes))]

    ax.bar(x, sizes["size"], color=bar_colors, edgecolor="white", linewidth=0.7)

    ax.set_title(
        title,
        fontsize=AXES_TITLE_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )
    ax.set_ylabel(
        "Genes per module",
        fontsize=AXIS_LABEL_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_xticks(x)

    xticklabels = []
    for m in sizes["module"]:
        label = module_labels.get(int(m), f"Module {int(m)}")
        xticklabels.append(f"M{int(m)}\n{label}")

    ax.set_xticklabels(
        xticklabels,
        rotation=45,
        ha="right",
        fontsize=9,
        fontweight=FONT_WEIGHT,
    )

    for i, row in sizes.iterrows():
        module = int(row["module"])
        size = int(row["size"])
        hubs = hub_map.get(module, "")
        ax.text(
            np.where(sizes["module"].values == module)[0][0],
            size + max(sizes["size"]) * 0.025,
            f"{size}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight=FONT_WEIGHT,
        )
        if hubs:
            ax.text(
                np.where(sizes["module"].values == module)[0][0],
                size * 0.50,
                wrap(hubs, width=14),
                ha="center",
                va="center",
                fontsize=7,
                fontweight=FONT_WEIGHT,
                color="black",
                bbox=dict(
                    boxstyle="round,pad=0.15",
                    facecolor="white",
                    alpha=0.70,
                    edgecolor="none",
                ),
            )

    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=1.1)
    bold_tick_labels(ax)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def plot_summary_table(
    ax: plt.Axes,
    rows: list[dict[str, str]],
    title: str,
    col_widths: list[float] | None = None,
) -> None:
    """
    Plot a clean wrapped table that does not overflow.
    """
    ax.axis("off")
    ax.set_title(
        title,
        fontsize=AXES_TITLE_SIZE,
        fontweight=FONT_WEIGHT,
        loc="left",
        pad=10,
    )

    df = pd.DataFrame(rows)
    if df.empty:
        ax.text(0.5, 0.5, "No table data", ha="center", va="center")
        return

    # Wrap long text fields so they stay inside cells.
    wrap_widths = {
        "Subset": 14,
        "Interpretation": 28,
        "Representative genes": 34,
    }

    df_wrapped = df.copy()
    for col in df_wrapped.columns:
        if col in wrap_widths:
            df_wrapped[col] = (
                df_wrapped[col]
                .astype(str)
                .apply(lambda x: "\n".join(textwrap.wrap(x, width=wrap_widths[col])))
            )

    if col_widths is None:
        col_widths = [0.13, 0.08, 0.08, 0.08, 0.08, 0.27, 0.28]

    table = ax.table(
        cellText=df_wrapped.values,
        colLabels=df_wrapped.columns,
        loc="center",
        cellLoc="left",
        colLoc="left",
        colWidths=col_widths,
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8.0)
    table.scale(1.0, 2.45)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#D7D7D7")
        cell.set_linewidth(0.6)

        if r == 0:
            cell.set_facecolor("#E9E9E9")
            cell.set_text_props(fontweight=FONT_WEIGHT, fontsize=8.4)
        else:
            cell.set_facecolor("white")
            cell.set_text_props(fontsize=7.8)

        # Makes wrapped text align better.
        cell.get_text().set_va("center")
        cell.get_text().set_ha("left")


def load_comparison(
    path: Path, label: str, top_n: int = 8, positive_only: bool = True
) -> pd.DataFrame:
    df = safe_read_csv(path)
    if df.empty or "weighted_degree_diff" not in df.columns:
        return pd.DataFrame()

    symbol_col = get_symbol_col(df)
    if symbol_col is None:
        return pd.DataFrame()

    out = df.copy()
    out["weighted_degree_diff"] = pd.to_numeric(
        out["weighted_degree_diff"], errors="coerce"
    )
    out = out.dropna(subset=["weighted_degree_diff"])

    if positive_only:
        out = out[out["weighted_degree_diff"] > 0]

    out = out.sort_values("weighted_degree_diff", ascending=False).head(top_n)

    return pd.DataFrame(
        {
            "gene": out[symbol_col].astype(str),
            "comparison": label,
            "weighted_degree_diff": out["weighted_degree_diff"].astype(float),
        }
    )


def plot_lollipop(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
    color: str,
    max_labels: int | None = None,
) -> None:
    if df.empty:
        ax.text(0.5, 0.5, "No comparison data found", ha="center", va="center")
        ax.axis("off")
        return

    df = df.copy()
    if max_labels is not None:
        df = df.head(max_labels)

    df["display"] = df["gene"] + " (" + df["comparison"] + ")"
    df = df.sort_values("weighted_degree_diff", ascending=True)

    y = np.arange(len(df))

    ax.hlines(
        y,
        0,
        df["weighted_degree_diff"],
        color="#999999",
        lw=1.0,
        alpha=0.8,
    )
    ax.scatter(
        df["weighted_degree_diff"],
        y,
        s=30,
        color=color,
        zorder=3,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        df["display"],
        fontsize=9,
        fontweight=FONT_WEIGHT,
    )
    ax.set_xlabel(
        "Weighted-degree difference",
        fontsize=AXIS_LABEL_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_title(
        title,
        fontsize=AXES_TITLE_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=1.1)
    bold_tick_labels(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def build_comparison_matrix(
    files: list[tuple[Path, str]], top_n_per_file: int = 10
) -> pd.DataFrame:
    all_rows = []

    for path, label in files:
        df = safe_read_csv(path)
        if df.empty or "weighted_degree_diff" not in df.columns:
            continue

        symbol_col = get_symbol_col(df)
        if symbol_col is None:
            continue

        df = df.copy()
        df["weighted_degree_diff"] = pd.to_numeric(
            df["weighted_degree_diff"], errors="coerce"
        )
        df = df.dropna(subset=["weighted_degree_diff"])
        df = df[df["weighted_degree_diff"] > 0]
        df = df.sort_values("weighted_degree_diff", ascending=False).head(
            top_n_per_file
        )

        for _, row in df.iterrows():
            all_rows.append(
                {
                    "gene": str(row[symbol_col]),
                    "comparison": label,
                    "weighted_degree_diff": float(row["weighted_degree_diff"]),
                }
            )

    if not all_rows:
        return pd.DataFrame()

    long_df = pd.DataFrame(all_rows)

    # Keep genes with strongest maximum centrality difference.
    gene_order = (
        long_df.groupby("gene")["weighted_degree_diff"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    mat = long_df.pivot_table(
        index="gene",
        columns="comparison",
        values="weighted_degree_diff",
        aggfunc="max",
        fill_value=0,
    )

    mat = mat.loc[gene_order]

    return mat


def plot_comparison_heatmap(
    ax: plt.Axes,
    mat: pd.DataFrame,
    title: str,
    max_genes: int = 22,
) -> None:
    if mat.empty:
        ax.text(0.5, 0.5, "No comparison data found", ha="center", va="center")
        ax.axis("off")
        return

    mat = mat.head(max_genes)

    im = ax.imshow(mat.values, aspect="auto", cmap="YlGnBu")

    ax.set_title(
        title,
        fontsize=AXES_TITLE_SIZE,
        fontweight=FONT_WEIGHT,
        pad=12,
    )
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels(
        mat.index,
        fontsize=9,
        fontweight=FONT_WEIGHT,
    )

    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(
        mat.columns,
        rotation=35,
        ha="right",
        fontsize=9,
        fontweight=FONT_WEIGHT,
    )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            if val > 0:
                ax.text(
                    j,
                    i,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    fontweight=FONT_WEIGHT,
                    color="black",
                )

    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(
        "Weighted-degree difference",
        fontsize=COLORBAR_LABEL_SIZE,
        fontweight=FONT_WEIGHT,
        labelpad=9,
    )
    cb.ax.tick_params(labelsize=COLORBAR_TICK_SIZE)
    for tick_label in cb.ax.get_yticklabels():
        tick_label.set_fontweight(FONT_WEIGHT)

    ax.tick_params(length=0, labelsize=TICK_LABEL_SIZE)
    bold_tick_labels(ax)


# Figure 2: upper family results


def make_figure_2_upper_family() -> None:
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.2, 1.0])

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "Upper-Family Network Results: C1/C3 Inflammatory–Damage Domain",
        fontsize=FIGURE_TITLE_SIZE,
        fontweight=FONT_WEIGHT,
        y=0.985,
    )

    add_panel_label(ax_a, "A")
    plot_module_size_bars(
        ax_a,
        C1C3_BACKBONE_DIR,
        "C1/C3 backbone network modules",
        C1C3_BACKBONE_LABELS,
        color=COLORS["C1"],
    )

    # Endpoint summary table.
    add_panel_label(ax_b, "B")

    c1_summary = load_run_summary(C1C3_REFINEMENT_DIR / "C1_core")
    c3_summary = load_run_summary(C1C3_REFINEMENT_DIR / "C3_core")
    bridge_summary = load_run_summary(C1C3_BRIDGE_DIR / "bridge")

    rows = [
        {
            "Subset": "C1 core",
            "Samples": summary_metric(c1_summary, "n_samples"),
            "Nodes": summary_metric(c1_summary, "n_graph_nodes"),
            "Edges": summary_metric(c1_summary, "n_graph_edges"),
            "Modules": summary_metric(c1_summary, "n_modules"),
            "Interpretation": "lipid-inflammatory / membrane-remodeling pole",
            "Representative genes": "ADAR, PRKDC, ARID4B, PSIP1, CLASP1, LRP4",
        },
        {
            "Subset": "C3 core",
            "Samples": summary_metric(c3_summary, "n_samples"),
            "Nodes": summary_metric(c3_summary, "n_graph_nodes"),
            "Edges": summary_metric(c3_summary, "n_graph_edges"),
            "Modules": summary_metric(c3_summary, "n_modules"),
            "Interpretation": "apoptosis / damage / stress-response pole",
            "Representative genes": "AP2M1, RAB6A, ARHGEF12, TP53BP1, XRCC5, OPA1",
        },
        {
            "Subset": "C1/C3 bridge",
            "Samples": summary_metric(bridge_summary, "n_samples"),
            "Nodes": summary_metric(bridge_summary, "n_graph_nodes"),
            "Edges": summary_metric(bridge_summary, "n_graph_edges"),
            "Modules": summary_metric(bridge_summary, "n_modules"),
            "Interpretation": "organized intermediate upper-family state",
            "Representative genes": "Rho, RNA editing, synaptic, mitochondrial, glial/lipid modules",
        },
    ]

    plot_summary_table(
        ax_b,
        rows,
        "Endpoint and bridge network summaries",
        col_widths=[0.16, 0.10, 0.09, 0.09, 0.10, 0.25, 0.35],
    )

    # Bridge comparison lollipop.
    add_panel_label(ax_c, "C")

    upper_comps = [
        (
            C1C3_BRIDGE_DIR / "bridge_vs_C1_hub_comparison_with_symbols.csv",
            "bridge vs C1",
        ),
        (
            C1C3_BRIDGE_DIR / "bridge_vs_C3_hub_comparison_with_symbols.csv",
            "bridge vs C3",
        ),
    ]

    upper_df = pd.concat(
        [load_comparison(p, label, top_n=7) for p, label in upper_comps],
        ignore_index=True,
    )

    plot_lollipop(
        ax_c,
        upper_df,
        "Bridge-central genes in the upper family",
        color=COLORS["C3"],
        max_labels=14,
    )

    fig.text(
        0.5,
        0.015,
        "Positive values indicate genes more central in the bridge network relative to the endpoint named in the comparison.",
        ha="center",
        fontsize=10,
        fontweight=FONT_WEIGHT,
    )

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_fig(fig, "figure_2_upper_family_network_results")


# Figure 3: lower family results


def make_figure_3_lower_family() -> None:
    # Slightly taller overall figure and a taller lower row so the heatmap gene
    # labels have more vertical space.
    fig = plt.figure(figsize=(16, 10.6))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 1.22],
        width_ratios=[1.1, 1.1],
    )

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "Lower-Family Network Results: C5/C6/C7 Neighborhood",
        fontsize=FIGURE_TITLE_SIZE,
        fontweight=FONT_WEIGHT,
        y=0.988,
    )

    add_panel_label(ax_a, "A")
    plot_module_size_bars(
        ax_a,
        LOWER_BACKBONE_DIR,
        "C5/C6/C7 backbone network modules",
        LOWER_BACKBONE_LABELS,
        color=COLORS["C7"],
    )

    # Lower-family core and bridge summary table.
    add_panel_label(ax_b, "B")

    summary_folders = {
        "C5_core": LOWER_BRIDGE_DIR / "C5_core",
        "C6_core": LOWER_BRIDGE_DIR / "C6_core",
        "C7_core": LOWER_BRIDGE_DIR / "C7_core",
        "C5_C7_bridge": LOWER_BRIDGE_DIR / "C5_C7_bridge",
        "C6_C7_bridge": LOWER_BRIDGE_DIR / "C6_C7_bridge",
    }

    # fallback to refinement folder if bridge folder is missing any groups
    for group in list(summary_folders.keys()):
        if not summary_folders[group].exists():
            summary_folders[group] = LOWER_REFINEMENT_DIR / group

    rows = []
    for group, folder in summary_folders.items():
        s = load_run_summary(folder)
        rows.append(
            {
                "Subset": group.replace("_", " "),
                "Samples": summary_metric(s, "n_samples"),
                "Nodes": summary_metric(s, "n_graph_nodes"),
                "Edges": summary_metric(s, "n_graph_edges"),
                "Modules": summary_metric(s, "n_modules"),
                "Interpretation": GROUP_LABELS.get(group, group).replace("\n", " "),
            }
        )

    plot_summary_table(
        ax_b,
        rows,
        "Core and bridge network summaries",
        col_widths=[0.20, 0.10, 0.10, 0.10, 0.10, 0.42],
    )

    # Lower-family hub centrality heatmap.
    add_panel_label(ax_c, "C")

    lower_comp_dir = LOWER_BRIDGE_DIR / "hub_comparisons"
    if not lower_comp_dir.exists():
        lower_comp_dir = LOWER_REFINEMENT_DIR / "hub_comparisons"

    lower_files = [
        (
            lower_comp_dir / "C5_C7_bridge_vs_C5_core_hub_comparison_with_symbols.csv",
            "C5/C7 bridge vs C5",
        ),
        (
            lower_comp_dir / "C5_C7_bridge_vs_C7_core_hub_comparison_with_symbols.csv",
            "C5/C7 bridge vs C7",
        ),
        (
            lower_comp_dir / "C6_C7_bridge_vs_C6_core_hub_comparison_with_symbols.csv",
            "C6/C7 bridge vs C6",
        ),
        (
            lower_comp_dir / "C6_C7_bridge_vs_C7_core_hub_comparison_with_symbols.csv",
            "C6/C7 bridge vs C7",
        ),
    ]

    lower_mat = build_comparison_matrix(lower_files, top_n_per_file=8)

    plot_comparison_heatmap(
        ax_c,
        lower_mat,
        "Bridge-central genes across lower-family comparisons",
        max_genes=22,
    )

    fig.text(
        0.5,
        0.012,
        "The lower-family bridge comparisons support a C5 ↔ C7 ↔ C6 topology, with no direct C5/C6 bridge detected.",
        ha="center",
        fontsize=10,
        fontweight=FONT_WEIGHT,
    )

    # Leave extra room at the bottom so the rotated heatmap labels do not
    # collide with the caption.
    fig.tight_layout(rect=[0, 0.07, 1, 0.955])
    save_fig(fig, "figure_3_lower_family_network_results")


# Main


def main() -> None:
    """Render the upper and lower family-network source panels."""
    make_figure_2_upper_family()
    make_figure_3_lower_family()


if __name__ == "__main__":
    main()
