"""Data preprocessing: cleaning, encoding, scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def clean_data(df: pd.DataFrame, target: str = "churn") -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object", "bool"]).columns:
        df[col] = df[col].fillna("unknown")
    return df


def encode_categorical(df: pd.DataFrame, target: str = "churn") -> pd.DataFrame:
    df = df.copy()
    bool_cols = df.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        df[col] = df[col].astype(int)
    for col in df.select_dtypes(include=["object"]).columns:
        if col == target:
            continue
        df[col] = pd.Categorical(df[col]).codes
    return df


def scale_features(X: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    numeric = X.select_dtypes(include=[np.number]).columns
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X[numeric])
    return pd.DataFrame(scaled, columns=numeric, index=X.index), scaler


def prepare_for_modeling(
    df: pd.DataFrame, target: str = "churn"
) -> tuple[pd.DataFrame, pd.Series, StandardScaler]:
    df = clean_data(df, target)
    df = encode_categorical(df, target)
    y = df[target]
    X = df.drop(columns=[target])
    X, scaler = scale_features(X)
    return X, y, scaler
