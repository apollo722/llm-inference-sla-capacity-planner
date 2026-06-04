"""Improved learned planner for SLA-aware LLM inference capacity allocation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor, FEATURE_COLUMNS


@dataclass
class PredictionModels:
    latency_model: Pipeline
    tps_model: Pipeline
    violation_model: Pipeline


def train_prediction_models(X_train: pd.DataFrame, y_train: pd.DataFrame, random_state: int = 42) -> PredictionModels:
    """Train lightweight models for latency, throughput, and violation risk."""
    latency_model = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=120, min_samples_leaf=4, random_state=random_state, n_jobs=-1)),
        ]
    )
    tps_model = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=120, min_samples_leaf=4, random_state=random_state + 1, n_jobs=-1)),
        ]
    )
    violation_model = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=160,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=random_state + 2,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    latency_model.fit(X_train[FEATURE_COLUMNS], y_train["p95_latency_ms"])
    tps_model.fit(X_train[FEATURE_COLUMNS], y_train["tokens_per_second"])
    violation_model.fit(X_train[FEATURE_COLUMNS], y_train["sla_violation"])
    return PredictionModels(latency_model, tps_model, violation_model)


def evaluate_predictors(models: PredictionModels, X_test: pd.DataFrame, y_test: pd.DataFrame) -> dict[str, float]:
    """Evaluate predictive components used by the planner."""
    pred_latency = models.latency_model.predict(X_test[FEATURE_COLUMNS])
    pred_tps = models.tps_model.predict(X_test[FEATURE_COLUMNS])
    pred_prob = models.violation_model.predict_proba(X_test[FEATURE_COLUMNS])[:, 1]
    return {
        "latency_mae_ms": float(mean_absolute_error(y_test["p95_latency_ms"], pred_latency)),
        "throughput_mae_tokens_per_sec": float(mean_absolute_error(y_test["tokens_per_second"], pred_tps)),
        "violation_auc": float(roc_auc_score(y_test["sla_violation"], pred_prob)),
    }


def learned_risk_aware_planner(
    candidates: pd.DataFrame,
    models: PredictionModels,
    violation_threshold: float = 0.12,
    carbon_weight: float = 0.10,
) -> pd.DataFrame:
    """Select a configuration per workload using learned performance-risk maps.

    Objective: minimize predicted hourly cost plus a carbon penalty while keeping
    predicted violation probability under a threshold where possible.
    """
    scored = candidates.copy()
    scored["pred_latency_ms"] = models.latency_model.predict(scored[FEATURE_COLUMNS])
    scored["pred_tokens_per_second"] = models.tps_model.predict(scored[FEATURE_COLUMNS])
    scored["pred_violation_prob"] = models.violation_model.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
    scored["pred_feasible"] = (
        (scored["pred_violation_prob"] <= violation_threshold)
        & (scored["pred_latency_ms"] <= scored["sla_latency_ms"])
        & (scored["pred_tokens_per_second"] >= scored["target_tokens_per_second"])
    )
    scored["objective"] = scored["hourly_cost"] + carbon_weight * scored["co2_kg"] + 100.0 * scored["pred_violation_prob"]

    selected_rows = []
    for _, group in scored.groupby("workload_id"):
        feasible = group[group["pred_feasible"]]
        pool = feasible if not feasible.empty else group
        selected_rows.append(pool.sort_values(["objective", "hourly_cost"]).iloc[0])
    return pd.DataFrame(selected_rows).reset_index(drop=True)
