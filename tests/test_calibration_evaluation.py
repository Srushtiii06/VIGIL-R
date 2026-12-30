import numpy as np
from src.evaluation import evaluate_calibration


def test_evaluate_calibration():
    y = np.array([0, 0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])

    result = evaluate_calibration(y, probabilities)

    assert "Brier" in result
    assert "NLL" in result
    assert "ECE_fixed" in result
    assert "ECE_adaptive" in result
    assert 0.0 <= result["Brier"] <= 1.0
    assert result["NLL"] >= 0.0
