import numpy as np
from src.evaluation import generate_evaluation_report


def test_generate_evaluation_report():
    y = np.array([0, 1, 0, 1, 1, 0, 0, 0])
    intervals = np.zeros(8, dtype=int)
    baseline_scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    gated_scores = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.4, 0.5])

    report = generate_evaluation_report(
        y, intervals, baseline_scores, gated_scores, budget=0.5
    )

    assert "review" in report["baseline"]
    assert "ranking" in report["baseline"]
    assert "calibration" in report["baseline"]
    assert report["comparison"]["additional_fraud_captured"] == 1
