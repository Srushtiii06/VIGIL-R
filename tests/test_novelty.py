import numpy as np
from src.novelty import calculate_novelty


def test_calculate_novelty_ranks_outlier_highest():
    reference_data = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
        [6, 7],
    ])
    current_data = np.array([
        [2, 3],
        [4, 5],
        [20, 25],
    ])

    scores = calculate_novelty(reference_data, current_data, n_neighbors=2)

    assert len(scores) == 3
    assert scores[2] > scores[0]
    assert scores[2] > scores[1]
    assert np.all(scores >= 0.0)
