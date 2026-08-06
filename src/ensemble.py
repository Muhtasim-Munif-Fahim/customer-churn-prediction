"""Ensemble methods: voting and stacking."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier, StackingClassifier


def build_voting(models: list[tuple[str, object]], voting: str = "soft"):
    return VotingClassifier(estimators=models, voting=voting, n_jobs=-1)


def build_stacking(models: list[tuple[str, object]], meta_model, cv: int = 5):
    return StackingClassifier(estimators=models, final_estimator=meta_model, cv=cv, n_jobs=-1)


def hard_vote(preds: list[np.ndarray]) -> np.ndarray:
    votes = np.stack([p for p in preds])
    return (votes.mean(axis=0) >= 0.5).astype(int)
