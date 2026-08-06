"""Tests for data generation and EDA."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_generation import generate_churn_data
from eda import profile_data, churn_by_category


class TestDataGeneration:
    def test_shape(self):
        df = generate_churn_data(n_samples=500)
        assert len(df) == 500
        assert "churn" in df.columns

    def test_churn_is_binary(self):
        df = generate_churn_data(n_samples=500)
        assert set(df["churn"].unique()) == {0, 1}

    def test_expected_columns(self):
        df = generate_churn_data(n_samples=100)
        expected = {"tenure", "monthly_charges", "contract_type", "churn"}
        assert expected.issubset(set(df.columns))


class TestEDA:
    def test_profile(self):
        df = generate_churn_data(n_samples=200)
        profile = profile_data(df)
        assert "shape" in profile
        assert "churn_rate" in profile

    def test_churn_by_category(self):
        df = generate_churn_data(n_samples=500)
        result = churn_by_category(df, "contract_type")
        assert "churn_rate" in result.columns
