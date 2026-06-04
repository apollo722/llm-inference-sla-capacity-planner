"""Synthetic workload generator for LLM inference capacity-planning research.

The generator intentionally avoids proprietary traces. It creates structured,
realistic-enough samples that resemble common LLM serving variables: request
rate, prompt length, output length, model size, batching, KV-cache pressure,
hardware class, and regional carbon intensity.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    memory_gb: float
    tensor_tflops: float
    hourly_cost: float
    watts: float


HARDWARE: tuple[HardwareProfile, ...] = (
    HardwareProfile("A10G", 24, 125, 1.05, 300),
    HardwareProfile("L4", 24, 121, 0.80, 72),
    HardwareProfile("A100_40GB", 40, 312, 3.40, 400),
    HardwareProfile("H100_80GB", 80, 989, 5.60, 700),
)

MODEL_SIZES_B = np.array([7, 13, 34, 70], dtype=float)
REGIONS = ["west", "central", "east"]


def _hardware_lookup(name: str) -> HardwareProfile:
    for hw in HARDWARE:
        if hw.name == name:
            return hw
    raise ValueError(f"Unknown hardware profile: {name}")


def generate_synthetic_inference_data(
    n_samples: int = 6000,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate a synthetic LLM inference planning dataset.

    Returns rows representing candidate serving configurations. The target
    columns are simulated p95 latency, throughput, energy, and SLA violation.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    hw_names = [h.name for h in HARDWARE]

    for _ in range(n_samples):
        hour = int(rng.integers(0, 24))
        day_of_week = int(rng.integers(0, 7))
        region = str(rng.choice(REGIONS, p=[0.38, 0.30, 0.32]))
        hardware = str(rng.choice(hw_names, p=[0.25, 0.25, 0.30, 0.20]))
        hw = _hardware_lookup(hardware)

        model_size_b = float(rng.choice(MODEL_SIZES_B, p=[0.40, 0.25, 0.20, 0.15]))
        prompt_tokens = int(np.clip(rng.lognormal(mean=6.3, sigma=0.65), 64, 8192))
        output_tokens = int(np.clip(rng.lognormal(mean=5.2, sigma=0.55), 16, 2048))
        request_rate = float(np.clip(rng.gamma(shape=4.5, scale=18.0), 5, 450))
        batch_size = int(rng.choice([1, 2, 4, 8, 16, 32], p=[0.06, 0.10, 0.18, 0.26, 0.25, 0.15]))
        replicas = int(rng.integers(1, 13))
        kv_cache_gb = (model_size_b * (prompt_tokens + output_tokens) * batch_size) / 23000
        memory_pressure = kv_cache_gb / max(hw.memory_gb, 1)
        compute_pressure = (model_size_b * (prompt_tokens + 2.2 * output_tokens) * request_rate) / (
            hw.tensor_tflops * replicas * 1000
        )
        burstiness = float(np.clip(rng.beta(2.0, 6.0) + (0.22 if hour in [9, 10, 11, 13, 14, 15, 20] else 0), 0.02, 1.0))
        queue_pressure = compute_pressure * (1 + 1.7 * burstiness) / np.sqrt(batch_size)

        region_base_carbon = {"west": 0.22, "central": 0.44, "east": 0.36}[region]
        carbon_intensity = float(np.clip(region_base_carbon + rng.normal(0, 0.05), 0.10, 0.65))

        ttft_ms = (
            95
            + 0.016 * prompt_tokens * model_size_b / (hw.tensor_tflops / 120)
            + 175 * max(memory_pressure - 0.75, 0) ** 2
            + 260 * max(queue_pressure - 0.75, 0) ** 2
            + rng.normal(0, 20)
        )
        tpot_ms = (
            4.0
            + 0.020 * model_size_b * (1 + memory_pressure)
            + 5.5 * max(queue_pressure - 0.60, 0)
            + rng.normal(0, 0.7)
        )
        p95_latency_ms = float(np.clip(ttft_ms + output_tokens * tpot_ms, 100, 60000))
        tokens_per_second = float(
            np.clip(
                (hw.tensor_tflops * replicas * batch_size * 7.0)
                / (model_size_b * (1 + 1.4 * memory_pressure) * (1 + 2.2 * queue_pressure)),
                5,
                250000,
            )
        )
        energy_kwh = float((hw.watts * replicas / 1000) * (request_rate / 3600) * (prompt_tokens + output_tokens) / max(tokens_per_second, 1))
        hourly_cost = float(hw.hourly_cost * replicas)
        co2_kg = energy_kwh * carbon_intensity
        sla_latency_ms = 2200 if model_size_b <= 13 else 4500 if model_size_b <= 34 else 7500
        target_tps = request_rate * (prompt_tokens + output_tokens)
        sla_violation = int((p95_latency_ms > sla_latency_ms) or (tokens_per_second < target_tps))

        rows.append(
            {
                "hour": hour,
                "day_of_week": day_of_week,
                "region": region,
                "hardware": hardware,
                "model_size_b": model_size_b,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "request_rate": request_rate,
                "batch_size": batch_size,
                "replicas": replicas,
                "burstiness": burstiness,
                "kv_cache_gb": kv_cache_gb,
                "memory_pressure": memory_pressure,
                "compute_pressure": compute_pressure,
                "carbon_intensity_kg_per_kwh": carbon_intensity,
                "p95_latency_ms": p95_latency_ms,
                "tokens_per_second": tokens_per_second,
                "energy_kwh": energy_kwh,
                "hourly_cost": hourly_cost,
                "co2_kg": co2_kg,
                "sla_latency_ms": sla_latency_ms,
                "target_tokens_per_second": target_tps,
                "sla_violation": sla_violation,
            }
        )

    df = pd.DataFrame(rows)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "synthetic_inference_data.csv"
    generate_synthetic_inference_data(save_path=out)
    print(f"Wrote {out}")
