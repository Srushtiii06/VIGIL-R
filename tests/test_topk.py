import numpy as np
from src.metrics import select_topk


def test_select_topk_per_interval():
    scores = np.array([0.2, 0.9, 0.4, 0.8, 0.1])
    intervals = np.array([1, 1, 1, 1, 1])

    result = select_topk(scores, intervals, budget=0.4)

    assert result.dtype == bool
    assert result.sum() == 2
    assert np.array_equal(result, np.array([False, True, False, True, False]))
