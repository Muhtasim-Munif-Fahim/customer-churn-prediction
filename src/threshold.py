"""Threshold tuning for churn decision."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return round(float(best_t), 4)


def threshold_curve(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    precision, recall, f1 = [], [], []
    thresholds = np.linspace(0.0, 1.0, 21)
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        precision.append(tp / max(tp + fp, 1))
        recall.append(tp / max(tp + fn, 1))
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {"thresholds": thresholds.tolist(), "precision": precision, "recall": recall, "f1": f1}


def risk_segments(y_prob: np.ndarray, n_segments: int = 5) -> pd.Series:
    labels = [f"Seg {i+1}" for i in range(n_segments)]
    result = pd.qcut(y_prob, q=n_segments, labels=labels, duplicates="drop")
    return pd.Series(result, name="segment")
