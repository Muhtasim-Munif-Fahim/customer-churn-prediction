"""Class imbalance handling."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_class_weights(y: pd.Series) -> dict:
    classes = y.unique()
    n = len(y)
    return {c: n / (len(classes) * (y == c).sum()) for c in classes}


def downsample_majority(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    df = X.copy()
    df["_target"] = y
    min_count = df["_target"].value_counts().min()
    sampled = df.groupby("_target").sample(n=min_count, random_state=random_state)
    return sampled.drop(columns=["_target"]), sampled["_target"]


def imbalance_ratio(y: pd.Series) -> float:
    counts = y.value_counts()
    return round(float(counts.max() / counts.min()), 2)
