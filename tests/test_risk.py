import numpy as np
from src.risk import calculate_risk


def test_calculate_risk_closed_and_open_gate():
    sig = {
        "p": np.array([0.2, 0.5]),
        "nres": {"knn": np.array([0.5, 0.25])},
        "n": {"knn": np.array([0.4, 0.2])},
        "u_pct": np.array([0.1, 0.2]),
        "d": np.array([0.2, 0.4]),
    }

    closed_config = {"g": 0, "wn": 0.3, "wu": 0.2, "wd": 0.1, "use_resid": True}
    assert np.allclose(calculate_risk(sig, "knn", closed_config), sig["p"])

    open_config = {"g": 1, "wn": 0.3, "wu": 0.2, "wd": 0.1, "use_resid": True}
    expected = (
        sig["p"]
        + 0.3 * sig["nres"]["knn"] * (1 - sig["p"])
        + 0.2 * sig["u_pct"] * sig["nres"]["knn"]
        + 0.1 * sig["d"] * sig["nres"]["knn"]
    )
    assert np.allclose(calculate_risk(sig, "knn", open_config), expected)
