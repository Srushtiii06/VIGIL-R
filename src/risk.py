
import numpy as np


def calculate_risk(sig, novelty_name, gate_config):
    """
    Calculate VIGIL-R gated risk scores.

    Uses the original notebook's gated_score logic.
    """

    p = np.asarray(sig["p"], dtype=float)

    # If the novelty gate is closed, use fraud probability only.
    if gate_config["g"] == 0:
        return p.copy()

    # Select residual novelty or ordinary novelty.
    if gate_config.get("use_resid", True):
        novelty = sig["nres"][novelty_name]
    else:
        novelty = sig["n"][novelty_name]

    # Original VIGIL-R risk-scoring equation.
    risk = (
        p
        + gate_config["wn"] * novelty * (1 - p)
        + gate_config["wu"] * sig["u_pct"] * novelty
        + gate_config["wd"] * sig["d"] * novelty
    )

    return risk
