"""Evaluation metrics for churn prediction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score,
    confusion_matrix, precision_score, recall_score, f1_score,
)


def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "threshold": threshold,
    }


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    total_good = (y_true == 0).sum()
    total_bad = (y_true == 1).sum()
    bins = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))
    cum_good, cum_bad, max_diff = 0.0, 0.0, 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1]) if i < n_bins - 1 else (y_prob >= bins[i])
        cum_good += (mask & (y_true == 0)).sum() / max(total_good, 1)
        cum_bad += (mask & (y_true == 1)).sum() / max(total_bad, 1)
        max_diff = max(max_diff, abs(cum_good - cum_bad))
    return round(float(max_diff), 4)


def confusion_counts(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def roc_data(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
