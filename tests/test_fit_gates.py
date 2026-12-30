from types import SimpleNamespace
import numpy as np
from src.gate import fit_gates, REVIEW_BUDGETS


def test_fit_gates_with_ablations():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    intervals = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    p = np.array([0.9, 0.1] * 4)
    novelty = np.array([0, 10] * 4)

    sig = {
        "p": p,
        "n": {"AE": novelty},
        "nres": {"AE": novelty},
        "u_pct": np.zeros(8),
        "d": np.zeros(8),
    }

    S = SimpleNamespace(
        y=y,
        interval=intervals,
        gate_windows=[np.array([0, 1]), np.array([2, 3]), np.array([4, 5])],
        idx={"audit": np.array([6, 7])},
    )

    G = fit_gates(S, sig, do_ablations=True)

    expected_keys = [
        "gated_AE",
        "abl_no_residual",
        "abl_no_gate",
        "abl_no_uncertainty_term",
        "abl_no_drift_term",
    ]
    for key in expected_keys:
        assert key in G, f"Missing configuration: {key}"
        assert len(G[key]) == len(REVIEW_BUDGETS)
