"""Main pipeline: end-to-end churn prediction."""

from __future__ import annotations

import json
from pathlib import Path

from data_generation import generate_churn_data
from features import add_features
from preprocessing import prepare_for_modeling
from models import get_models, train_model, predict_proba_safely
from evaluation import evaluate_binary, ks_statistic
from threshold import find_optimal_threshold, risk_segments
from ensemble import build_voting
from sklearn.model_selection import train_test_split


def run_pipeline(output_dir: str | Path = "output", n_samples: int = 3000) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = generate_churn_data(n_samples=n_samples)
    df = add_features(df)
    X, y, _ = prepare_for_modeling(df, target="churn")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    results = {}
    best_score = -1.0
    best_model_name = ""

    for name, model in get_models().items():
        model = train_model(model, X_train, y_train)
        y_prob = predict_proba_safely(model, X_test)
        metrics = evaluate_binary(y_test.values, y_prob)
        metrics["ks"] = ks_statistic(y_test.values, y_prob)
        results[name] = metrics
        if metrics["auc"] > best_score:
            best_score = metrics["auc"]
            best_model_name = name

    # Build a soft-voting ensemble from the top performers
    top_models = [("logistic_regression", get_models()["logistic_regression"]),
                  ("random_forest", get_models()["random_forest"]),
                  ("gradient_boosting", get_models()["gradient_boosting"])]
    top_models = [(name, train_model(m, X_train, y_train)) for name, m in top_models]
    voting = build_voting(top_models, voting="soft")
    voting.fit(X_train, y_train)
    voting_prob = predict_proba_safely(voting, X_test)
    results["voting_ensemble"] = evaluate_binary(y_test.values, voting_prob)
    results["voting_ensemble"]["ks"] = ks_statistic(y_test.values, voting_prob)

    if results["voting_ensemble"]["auc"] > best_score:
        best_model_name = "voting_ensemble"
        best_prob = voting_prob
        best_score = results["voting_ensemble"]["auc"]
    else:
        best_model = train_model(get_models()[best_model_name], X_train, y_train)
        best_prob = predict_proba_safely(best_model, X_test)

    opt_threshold = find_optimal_threshold(y_test.values, best_prob)
    best_metrics = evaluate_binary(y_test.values, best_prob, opt_threshold)
    segments = risk_segments(best_prob, n_segments=5)

    summary = {
        "n_samples": n_samples,
        "churn_rate": round(float(y.mean()), 4),
        "results": results,
        "best_model": best_model_name,
        "best_auc": round(best_score, 4),
        "optimal_threshold": opt_threshold,
        "best_thresholded": best_metrics,
        "segments": segments.value_counts().to_dict(),
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    df.to_csv(output / "churn_data.csv", index=False)
    return summary
