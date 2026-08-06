"""Feature importance and interpretation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def feature_importance(model, feature_names: list[str], top_n: int = 10) -> dict:
    if hasattr(model, "feature_importances_"):
        scores = dict(zip(feature_names, model.feature_importances_))
    elif hasattr(model, "coef_"):
        coefs = model.coef_.flatten()
        scores = dict(zip(feature_names, np.abs(coefs)))
    else:
        return {}
    ranked = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n])
    return ranked


def permutation_importance_simple(model, X, y, n_repeats: int = 3) -> dict:
    baseline = float(np.mean((model.predict(X) == y.values)))
    importance = {}
    for col in X.columns:
        scores = []
        for _ in range(n_repeats):
            original = X[col].values
            X[col] = X[col].sample(frac=1).values
            acc = float(np.mean((model.predict(X) == y.values)))
            scores.append(baseline - acc)
            X[col] = original
        importance[col] = round(float(np.mean(scores)), 4)
    return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
