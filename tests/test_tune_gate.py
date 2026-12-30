from types import SimpleNamespace
import numpy as np
from src.gate import tune_gate


def test_tune_gate_stays_closed_when_no_gain():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    intervals = np.tile([0, 0, 1, 1], 4)
    p = np.tile([0.9, 0.1, 0.8, 0.2], 4)
    zero = np.zeros(16)

    sig = {"p": p, "n": {"AE": zero}, "nres": {"AE": zero}, "u_pct": zero, "d": zero}
    S = SimpleNamespace(
        y=y,
        interval=intervals,
        gate_windows=[np.arange(0, 4), np.arange(4, 8), np.arange(8, 12)],
        idx={"audit": np.arange(12, 16)},
    )

    config = tune_gate(S, sig, nm="AE", B=0.5)
    assert config["g"] == 0
    assert config["reason"] == "validation criteria not met"


def test_tune_gate_opens_when_novelty_improves_capture():
    y2 = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    intervals2 = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    p2 = np.array([0.9, 0.1] * 4)
    novelty2 = np.array([0, 10] * 4)

    sig2 = {
        "p": p2,
        "n": {"AE": novelty2},
        "nres": {"AE": novelty2},
        "u_pct": np.zeros(8),
        "d": np.zeros(8),
    }
    S2 = SimpleNamespace(
        y=y2,
        interval=intervals2,
        gate_windows=[np.array([0, 1]), np.array([2, 3]), np.array([4, 5])],
        idx={"audit": np.array([6, 7])},
    )

    config2 = tune_gate(S2, sig2, nm="AE", B=0.5)
    assert config2["g"] == 1
    assert config2["audit_delta"] > 0
