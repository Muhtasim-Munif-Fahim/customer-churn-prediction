"""Tests for threshold, interpretation, and pipeline."""

from __future__ import annotations

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from threshold import find_optimal_threshold, threshold_curve, risk_segments
from interpretation import feature_importance
from data_generation import generate_churn_data
from features import add_features
from preprocessing import prepare_for_modeling
from models import get_models, train_model
from sklearn.model_selection import train_test_split


class TestThreshold:
    def test_optimal_threshold_in_range(self):
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.15, 0.85, 0.25, 0.75])
        assert 0.05 <= find_optimal_threshold(y_true, y_prob) <= 0.95

    def test_threshold_curve_keys(self):
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8])
        curve = threshold_curve(y_true, y_prob)
        assert set(curve.keys()) == {"thresholds", "precision", "recall", "f1"}

    def test_risk_segments(self):
        probs = np.linspace(0.05, 0.95, 100)
        segments = risk_segments(probs, n_segments=5)
        assert segments.nunique() == 5


class TestInterpretation:
    def test_feature_importance(self):
        df = generate_churn_data(n_samples=200)
        df = add_features(df)
        X, y, _ = prepare_for_modeling(df)
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=42)
        model = train_model(get_models()["random_forest"], X_train, y_train)
        imp = feature_importance(model, list(X.columns), top_n=5)
        assert len(imp) == 5
        assert all(v >= 0 for v in imp.values())


class TestPipeline:
    def test_runs_end_to_end(self, tmp_path):
        from pipeline import run_pipeline
        results = run_pipeline(output_dir=tmp_path, n_samples=200)
        assert "best_model" in results
        assert "results" in results
        assert "optimal_threshold" in results

    def test_best_model_in_results(self, tmp_path):
        from pipeline import run_pipeline
        results = run_pipeline(output_dir=tmp_path, n_samples=200)
        assert results["best_model"] in results["results"]
