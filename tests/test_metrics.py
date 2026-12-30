import numpy as np
from src.metrics import safe_auc, safe_ap, ece_fixed, nll


def test_basic_metrics():
    y = [0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.8, 0.9]

    assert safe_auc(y, probabilities) == 1.0
    assert safe_ap(y, probabilities) == 1.0
    assert np.isclose(ece_fixed(y, probabilities), 0.15)
    assert nll(y, probabilities) > 0.0
