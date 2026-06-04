"""Visualization helpers for experiment outputs."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_policy_comparison(comparison: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing selected operational metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["sla_violation_rate", "avg_hourly_cost", "avg_energy_kwh", "avg_co2_kg"]
    subset = comparison[comparison["metric"].isin(metrics)].copy()
    labels = subset["metric"].tolist()
    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([v - width / 2 for v in x], subset["baseline"], width, label="Baseline")
    ax.bar([v + width / 2 for v in x], subset["improved"], width, label="Improved")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title("Capacity-planning policy comparison")
    ax.set_ylabel("Metric value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
