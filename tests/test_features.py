import numpy as np
from src.features import causal_group_feats


def test_causal_group_feats_past_only():
    codes = np.array(["A", "B", "A", "B"])
    times = np.array([1, 1, 2, 2])
    amounts = np.array([10, 20, 30, 40])

    features = causal_group_feats(codes, times, amounts)

    assert features.shape == (4, 4)
    assert features[0, 0] == 0
    assert features[0, 1] == 0

    assert features[0, 2] == 1
    assert features[1, 2] == 1
    assert features[2, 2] == 10
    assert features[3, 2] == 3

    assert features[0, 3] == 1
    assert features[1, 3] == 1
    assert features[2, 3] == 20
    assert features[3, 3] == 2
