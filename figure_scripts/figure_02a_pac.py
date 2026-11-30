"""Render Figure 2A from the consensus-clustering metrics."""

from pathlib import Path

import pandas as pd

from clustering import plot_k_curve


def plot_pac(metrics: pd.DataFrame, output: Path) -> None:
    plot_k_curve(metrics, "k", "PAC_0.1_0.9", output, "PAC vs k (lower is better)")


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results_motor_cortex"
    plot_pac(pd.read_csv(results / "k_metrics.csv"), results / "pac_vs_k.png")
