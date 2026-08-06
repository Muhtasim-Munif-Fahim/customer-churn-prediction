"""Tests for preprocessing, features, and imbalance."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_generation import generate_churn_data
from preprocessing import clean_data, encode_categorical, prepare_for_modeling
from features import add_features
from imbalance import compute_class_weights, imbalance_ratio, downsample_majority


class TestPreprocessing:
    def test_clean_removes_missing(self):
        df = generate_churn_data(n_samples=200)
        df.loc[0, "monthly_charges"] = None
        cleaned = clean_data(df)
        assert cleaned["monthly_charges"].isna().sum() == 0

    def test_encode_categorical(self):
        df = generate_churn_data(n_samples=200)
        encoded = encode_categorical(df)
        assert encoded["contract_type"].dtype.kind in ("i", "f")

    def test_prepare_for_modeling(self):
        df = generate_churn_data(n_samples=200)
        X, y, _ = prepare_for_modeling(df)
        assert "churn" not in X.columns
        assert len(y) == len(X)


class TestFeatures:
    def test_add_features(self):
        df = generate_churn_data(n_samples=200)
        result = add_features(df)
        assert "avg_monthly_charge" in result.columns
        assert "has_contract" in result.columns
        assert "long_term" in result.columns


class TestImbalance:
    def test_class_weights(self):
        df = generate_churn_data(n_samples=500)
        y = df["churn"]
        weights = compute_class_weights(y)
        assert set(weights.keys()) == {0, 1}

    def test_imbalance_ratio(self):
        df = generate_churn_data(n_samples=500)
        assert imbalance_ratio(df["churn"]) >= 1.0

    def test_downsample(self):
        X = generate_churn_data(n_samples=500).drop(columns=["churn"])
        y = generate_churn_data(n_samples=500)["churn"]
        X_res, y_res = downsample_majority(X, y)
        assert y_res.value_counts().min() == y_res.value_counts().max()
