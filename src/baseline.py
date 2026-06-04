"""Baseline capacity-planning policy.

The baseline is intentionally simple: it uses a coarse hand-written capacity
formula and fixed safety margins. Unlike the improved method, it does not learn
from simulated performance observations.
"""
from __future__ import annotations

import pandas as pd

HW_CAPACITY = {
    "A10G": 9000,
    "L4": 7600,
    "A100_40GB": 22000,
    "H100_80GB": 52000,
}
HW_LATENCY_FACTOR = {
    "A10G": 1.45,
    "L4": 1.25,
    "A100_40GB": 0.85,
    "H100_80GB": 0.55,
}


def static_rule_baseline(candidates: pd.DataFrame) -> pd.DataFrame:
    """Select one candidate per workload using a coarse analytic heuristic.

    The heuristic estimates capacity from hardware class, replicas, batch size,
    and model size. It intentionally ignores learned interactions among prompt
    length, KV-cache pressure, burstiness, and hardware behavior.
    """
    required = {"workload_id", "hardware", "model_size_b", "batch_size", "replicas", "target_tokens_per_second", "sla_latency_ms", "hourly_cost"}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    scored = candidates.copy()
    scored["rule_capacity"] = scored.apply(
        lambda r: HW_CAPACITY[r["hardware"]] * r["replicas"] * (r["batch_size"] ** 0.35) / (r["model_size_b"] / 7.0),
        axis=1,
    )
    scored["rule_latency"] = scored.apply(
        lambda r: 300 + 0.018 * (r["prompt_tokens"] + r["output_tokens"]) * (r["model_size_b"] / 7.0) * HW_LATENCY_FACTOR[r["hardware"]],
        axis=1,
    )
    scored["rule_feasible"] = (scored["rule_capacity"] >= 1.10 * scored["target_tokens_per_second"]) & (
        scored["rule_latency"] <= scored["sla_latency_ms"]
    )

    selected_rows = []
    for _, group in scored.groupby("workload_id"):
        feasible = group[group["rule_feasible"]]
        if feasible.empty:
            choice = group.sort_values(["rule_latency", "hourly_cost"]).iloc[0]
        else:
            choice = feasible.sort_values("hourly_cost").iloc[0]
        selected_rows.append(choice)
    return pd.DataFrame(selected_rows).reset_index(drop=True)
