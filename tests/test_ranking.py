import numpy as np
from src.evaluation import evaluate_ranking


def test_evaluate_ranking():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    result = evaluate_ranking(y, scores)

    assert result["ROC_AUC"] == 1.0
    assert result["PR_AUC"] == 1.0
