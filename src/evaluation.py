"""Evaluation metrics for capacity-planning policies."""
from __future__ import annotations

import pandas as pd


def policy_metrics(selected: pd.DataFrame) -> dict[str, float]:
    """Compute operational metrics for selected serving configurations."""
    return {
        "num_workloads": float(len(selected)),
        "sla_violation_rate": float(selected["sla_violation"].mean()),
        "avg_p95_latency_ms": float(selected["p95_latency_ms"].mean()),
        "avg_tokens_per_second": float(selected["tokens_per_second"].mean()),
        "avg_hourly_cost": float(selected["hourly_cost"].mean()),
        "avg_energy_kwh": float(selected["energy_kwh"].mean()),
        "avg_co2_kg": float(selected["co2_kg"].mean()),
    }


def compare_policies(baseline_selected: pd.DataFrame, improved_selected: pd.DataFrame) -> pd.DataFrame:
    """Return a side-by-side metric table and relative improvement column."""
    base = policy_metrics(baseline_selected)
    improved = policy_metrics(improved_selected)
    rows = []
    for metric in base:
        b = base[metric]
        i = improved[metric]
        rel = None if b == 0 else (b - i) / b
        rows.append({"metric": metric, "baseline": b, "improved": i, "relative_reduction": rel})
    return pd.DataFrame(rows)
