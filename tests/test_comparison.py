import numpy as np
from src.evaluation import compare_baseline_and_gated


def test_compare_baseline_and_gated():
    y = np.array([0, 1, 0, 1, 1, 0, 0, 0])
    intervals = np.zeros(8, dtype=int)
    baseline_scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    gated_scores = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.4, 0.5])

    result = compare_baseline_and_gated(
        y, intervals, baseline_scores, gated_scores, budget=0.5
    )

    assert result["baseline"]["captured_fraud"] == 2
    assert result["gated"]["captured_fraud"] == 3
    assert result["additional_fraud_captured"] == 1
