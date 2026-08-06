"""Synthetic telecom customer churn data generation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_churn_data(
    n_samples: int = 3000, random_state: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    n = n_samples

    tenure = np.clip(rng.exponential(24, n), 1, 72)
    monthly_charges = np.clip(rng.normal(60, 25, n), 10, 120)
    total_charges = monthly_charges * tenure + rng.normal(0, 50, n)
    contract_type = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20])
    payment_method = rng.choice(["electronic-check", "mailed-check", "bank-transfer", "credit-card"], n)
    internet_service = rng.choice(["dsl", "fiber-optic", "none"], n, p=[0.35, 0.45, 0.20])
    tech_support = rng.binomial(1, 0.3, n).astype(bool)
    online_security = rng.binomial(1, 0.4, n).astype(bool)
    streaming_tv = rng.binomial(1, 0.45, n).astype(bool)
    num_services = rng.integers(1, 5, n)
    complaints = rng.poisson(0.4, n)
    avg_call_minutes = rng.lognormal(mean=4.5, sigma=0.5, size=n)
    late_payments = rng.poisson(0.3, n)

    # Churn probability driven by tenure, contract, charges, complaints
    logit = (
        -0.05 * tenure
        + 0.03 * (monthly_charges - 60)
        + 1.2 * (contract_type == "month-to-month")
        + 1.5 * complaints
        - 0.8 * tech_support
        + 0.4 * (internet_service == "fiber-optic")
        + 0.6 * late_payments
        - 0.3
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n) < churn_prob).astype(int)

    df = pd.DataFrame({
        "tenure": tenure.round(0),
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.round(2),
        "contract_type": contract_type,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "online_security": online_security,
        "streaming_tv": streaming_tv,
        "num_services": num_services,
        "complaints": complaints,
        "avg_call_minutes": avg_call_minutes.round(1),
        "late_payments": late_payments,
        "churn": churn,
    })
    return df
