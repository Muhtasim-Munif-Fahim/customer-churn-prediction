#!/usr/bin/env python3
"""Run customer churn prediction pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import run_pipeline


def main() -> int:
    print("=" * 60)
    print("Customer Churn Prediction Pipeline")
    print("=" * 60)

    results = run_pipeline(output_dir="output", n_samples=3000)

    print(f"\nSamples: {results['n_samples']}, Churn rate: {results['churn_rate']:.2%}\n")
    print(f"{'Model':<22} {'AUC':<8} {'KS':<8} {'F1':<8} {'Recall':<8}")
    print("-" * 54)
    for name, metrics in results["results"].items():
        print(f"{name:<22} {metrics['auc']:<8.4f} {metrics['ks']:<8.4f} {metrics['f1']:<8.4f} {metrics['recall']:<8.4f}")

    print(f"\nBest model: {results['best_model']} (AUC={results['best_auc']:.4f})")
    print(f"Optimal threshold: {results['optimal_threshold']}")
    print(f"\nRisk segments (test set):")
    for seg, count in results["segments"].items():
        print(f"  {seg}: {count} customers")

    print(f"\nResults saved to output/results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
