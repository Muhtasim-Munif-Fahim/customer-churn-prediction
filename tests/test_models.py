"""Tests for models, ensemble, and evaluation."""

from __future__ import annotations

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_generation import generate_churn_data
from features import add_features
from preprocessing import prepare_for_modeling
from models import get_models, train_model, predict_proba_safely
from ensemble import build_voting
from evaluation import evaluate_binary, ks_statistic, confusion_counts
from sklearn.model_selection import train_test_split


def _train_test():
    df = generate_churn_data(n_samples=400)
    df = add_features(df)
    X, y, _ = prepare_for_modeling(df)
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


class TestModels:
    def test_all_models_train(self):
        X_train, X_test, y_train, y_test = _train_test()
        for name, model in get_models().items():
            model = train_model(model, X_train, y_train)
            assert len(predict_proba_safely(model, X_test)) == len(X_test)

    def test_models_key(self):
        assert len(get_models()) >= 4


class TestEnsemble:
    def test_voting_builds(self):
        X_train, X_test, y_train, y_test = _train_test()
        models = [("lr", get_models()["logistic_regression"]),
                  ("rf", get_models()["random_forest"])]
        models = [(n, train_model(m, X_train, y_train)) for n, m in models]
        voting = build_voting(models, voting="soft")
        voting.fit(X_train, y_train)
        assert len(voting.predict(X_test)) == len(X_test)


class TestEvaluation:
    def test_evaluate_binary(self):
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8])
        metrics = evaluate_binary(y_true, y_prob)
        assert "auc" in metrics
        assert 0 <= metrics["auc"] <= 1

    def test_ks_bounds(self):
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
        assert 0 <= ks_statistic(y_true, y_prob) <= 1

    def test_confusion_counts(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.6, 0.4, 0.9])
        counts = confusion_counts(y_true, y_prob, threshold=0.5)
        assert set(counts.keys()) == {"tn", "fp", "fn", "tp"}
