import numpy as np
from src.evaluation import evaluate_review_budget


def test_evaluate_review_budget():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    intervals = np.zeros(8, dtype=int)

    result = evaluate_review_budget(y, scores, intervals, budget=0.5)

    assert result["reviewed_transactions"] == 4
    assert result["captured_fraud"] == 2
    assert result["total_fraud"] == 3
    assert result["precision"] == 0.5
    assert abs(result["recall"] - 2 / 3) < 1e-9
