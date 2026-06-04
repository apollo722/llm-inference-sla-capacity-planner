"""Preprocessing utilities for model training and policy evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMNS = [
    "p95_latency_ms",
    "tokens_per_second",
    "energy_kwh",
    "hourly_cost",
    "co2_kg",
    "sla_violation",
]

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "region",
    "hardware",
    "model_size_b",
    "prompt_tokens",
    "output_tokens",
    "request_rate",
    "batch_size",
    "replicas",
    "burstiness",
    "kv_cache_gb",
    "memory_pressure",
    "compute_pressure",
    "carbon_intensity_kg_per_kwh",
    "sla_latency_ms",
    "target_tokens_per_second",
]

NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in {"region", "hardware"}]
CATEGORICAL_FEATURES = ["region", "hardware"]


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.DataFrame
    y_test: pd.DataFrame
    preprocessor: ColumnTransformer


def build_preprocessor() -> ColumnTransformer:
    """Build a scikit-learn transformer for mixed numerical/categorical features."""
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", encoder, CATEGORICAL_FEATURES),
        ]
    )


def split_dataset(df: pd.DataFrame, random_state: int = 42) -> DatasetSplit:
    """Split rows into train/test sets using deterministic random state."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMNS].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=df["sla_violation"]
    )
    return DatasetSplit(X_train, X_test, y_train, y_test, build_preprocessor())
