import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_generator import generate_synthetic_inference_data
from src.preprocessing import FEATURE_COLUMNS, split_dataset
from src.baseline import static_rule_baseline


def test_data_generation_schema():
    df = generate_synthetic_inference_data(n_samples=80, seed=1)
    assert len(df) == 80
    for col in FEATURE_COLUMNS + ["sla_violation", "p95_latency_ms", "tokens_per_second"]:
        assert col in df.columns
    assert df["p95_latency_ms"].min() > 0


def test_split_and_baseline_selection():
    df = generate_synthetic_inference_data(n_samples=120, seed=2)
    split = split_dataset(df)
    assert len(split.X_train) > len(split.X_test)
    candidates = df.head(30).copy()
    candidates["workload_id"] = [i // 5 for i in range(30)]
    selected = static_rule_baseline(candidates)
    assert selected["workload_id"].nunique() == 6
