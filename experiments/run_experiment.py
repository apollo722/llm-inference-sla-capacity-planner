"""Run the complete reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_generator import generate_synthetic_inference_data  # noqa: E402
from src.preprocessing import split_dataset  # noqa: E402
from src.baseline import static_rule_baseline  # noqa: E402
from src.model import train_prediction_models, evaluate_predictors, learned_risk_aware_planner  # noqa: E402
from src.evaluation import compare_policies  # noqa: E402
from src.visualization import plot_policy_comparison  # noqa: E402


def make_candidate_set(df: pd.DataFrame, n_workloads: int = 450) -> pd.DataFrame:
    """Create candidate configurations grouped by workload_id.

    Workloads are abstracted by model/request properties. For each workload, the
    generated rows provide alternate hardware, batch, and replica choices.
    """
    candidate_rows = []
    grouped = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    for wid in range(n_workloads):
        base = grouped.iloc[wid]
        similar = grouped[
            (grouped["model_size_b"] == base["model_size_b"])
            & (grouped["request_rate"].between(base["request_rate"] * 0.75, base["request_rate"] * 1.25))
        ].head(20)
        if len(similar) < 8:
            similar = grouped.sample(12, random_state=wid)
        block = similar.copy()
        block["workload_id"] = wid
        for col in ["hour", "day_of_week", "region", "model_size_b", "prompt_tokens", "output_tokens", "request_rate", "burstiness", "sla_latency_ms", "target_tokens_per_second"]:
            block[col] = base[col]
        candidate_rows.append(block)
    return pd.concat(candidate_rows, ignore_index=True)


def main() -> None:
    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs"
    data_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)

    df = generate_synthetic_inference_data(n_samples=7000, seed=42, save_path=data_dir / "synthetic_inference_data.csv")
    split = split_dataset(df)
    models = train_prediction_models(split.X_train, split.y_train)
    predictor_metrics = evaluate_predictors(models, split.X_test, split.y_test)

    candidates = make_candidate_set(df, n_workloads=450)
    baseline_selected = static_rule_baseline(candidates)
    improved_selected = learned_risk_aware_planner(candidates, models=models)
    comparison = compare_policies(baseline_selected, improved_selected)

    pd.DataFrame([predictor_metrics]).to_csv(out_dir / "predictor_metrics.csv", index=False)
    comparison.to_csv(out_dir / "policy_comparison.csv", index=False)
    plot_policy_comparison(comparison, out_dir / "policy_comparison.png")

    print("Predictor metrics")
    for key, value in predictor_metrics.items():
        print(f"  {key}: {value:.4f}")
    print("\nPolicy comparison")
    print(comparison.to_string(index=False))
    print(f"\nSaved outputs to {out_dir}")


if __name__ == "__main__":
    main()
