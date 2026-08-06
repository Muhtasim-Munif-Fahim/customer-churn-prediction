"""Feature engineering for churn prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["avg_monthly_charge"] = df["total_charges"] / np.maximum(df["tenure"], 1)
    df["service_per_dollar"] = df["num_services"] / np.maximum(df["monthly_charges"], 1)
    df["monthly_charge_per_service"] = df["monthly_charges"] / np.maximum(df["num_services"], 1)
    df["complaint_per_tenure"] = df["complaints"] / np.maximum(df["tenure"], 1)
    df["has_contract"] = (df["contract_type"] != "month-to-month").astype(int)
    df["long_term"] = (df["tenure"] >= 24).astype(int)
    df["high_value"] = ((df["monthly_charges"] > 70) & (df["num_services"] >= 3)).astype(int)
    df["late_payment_ratio"] = df["late_payments"] / np.maximum(df["tenure"] / 12, 1)
    return df


def select_features(df: pd.DataFrame, drop_cols: list[str] | None = None) -> pd.DataFrame:
    drop = drop_cols or []
    return df.drop(columns=[c for c in drop if c in df.columns])
