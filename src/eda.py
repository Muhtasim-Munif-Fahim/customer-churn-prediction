"""Exploratory data analysis for churn data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def profile_data(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "churn_rate": round(float(df["churn"].mean()), 4),
        "missing": df.isna().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "numeric_stats": df.describe().to_dict(),
    }


def churn_by_category(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    return df.groupby(feature)["churn"].agg(["count", "mean"]).rename(
        columns={"mean": "churn_rate"}
    ).sort_values("churn_rate", ascending=False).round(4)


def churn_by_numeric(df: pd.DataFrame, feature: str, bins: int = 10) -> pd.DataFrame:
    binned = pd.cut(df[feature], bins=bins)
    return df.groupby(binned, observed=True)["churn"].agg(["count", "mean"]).rename(
        columns={"mean": "churn_rate"}
    ).round(4)


def correlation_with_churn(df: pd.DataFrame, top_n: int = 8) -> pd.Series:
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()["churn"].drop("churn")
    return corr.abs().sort_values(ascending=False).head(top_n)
