import numpy as np
from src.gate import block_delta, lower_confidence_bound, gated_score


def test_block_delta_and_lcb():
    y = np.array([1, 0, 1, 1, 0, 1])
    intervals = np.array([0, 0, 1, 1, 2, 2])
    base_mask = np.array([1, 0, 1, 0, 0, 0], dtype=bool)
    new_mask = np.array([1, 1, 0, 1, 0, 1], dtype=bool)

    delta = block_delta(y, intervals, new_mask, base_mask)
    assert np.array_equal(delta, [0, 0, 1])

    lcb1 = lower_confidence_bound(delta, seed=42)
    lcb2 = lower_confidence_bound(delta, seed=42)
    assert np.isfinite(lcb1)
    assert lcb1 == lcb2


def test_gated_score_closed_and_open():
    sig = {
        "p": np.array([0.2, 0.5]),
        "nres": {"knn": np.array([0.5, 0.25])},
        "n": {"knn": np.array([0.4, 0.2])},
        "u_pct": np.array([0.1, 0.2]),
        "d": np.array([0.2, 0.4]),
    }

    closed_config = {"g": 0, "wn": 0.3, "wu": 0.2, "wd": 0.1, "use_resid": True}
    assert np.allclose(gated_score(sig, "knn", closed_config), sig["p"])

    open_config = {"g": 1, "wn": 0.3, "wu": 0.2, "wd": 0.1, "use_resid": True}
    expected = (
        sig["p"]
        + 0.3 * sig["nres"]["knn"] * (1 - sig["p"])
        + 0.2 * sig["u_pct"] * sig["nres"]["knn"]
        + 0.1 * sig["d"] * sig["nres"]["knn"]
    )
    assert np.allclose(gated_score(sig, "knn", open_config), expected)
