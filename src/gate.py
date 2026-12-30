
import numpy as np
import pandas as pd

from src.metrics import block_codes, select_topk


# Original VIGIL-R gate configuration
GRID_WN = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
GRID_WU = [0, 0.1, 0.3]
GRID_WD = [0, 0.1]

MIN_GAIN = 1.0
FALSE_REVIEW_CAP = 0.02
GATE_CI = 0.90
GATE_MIN_LCB = 0.0

REVIEW_BUDGETS = [0.005, 0.01, 0.02, 0.05]


def block_delta(y, intervals, new_mask, base_mask):
    """Calculate additional fraud captured in each review interval."""

    codes = block_codes(intervals)
    n_blocks = int(codes.max()) + 1

    new_fraud = np.bincount(
        codes[new_mask & (y == 1)],
        minlength=n_blocks
    )

    base_fraud = np.bincount(
        codes[base_mask & (y == 1)],
        minlength=n_blocks
    )

    return new_fraud - base_fraud


def lower_confidence_bound(
    blocks,
    level=GATE_CI,
    n_boot=400,
    seed=0
):
    """One-sided bootstrap lower confidence bound."""

    differences = np.asarray(blocks, dtype=float)

    if len(differences) == 0:
        return -np.inf

    rng = np.random.default_rng(seed)

    sampled = rng.integers(
        0,
        len(differences),
        size=(n_boot, len(differences))
    )

    bootstrap_totals = differences[sampled].sum(axis=1)

    return float(
        np.percentile(
            bootstrap_totals,
            100 * (1 - level)
        )
    )


def gated_score(sig, novelty_name, config):
    """Calculate the original VIGIL-R gated risk score."""

    p = sig["p"]

    if config["g"] == 0:
        return p

    novelty = (
        sig["nres"] if config.get("use_resid", True)
        else sig["n"]
    )[novelty_name]

    return (
        p
        + config["wn"] * novelty * (1 - p)
        + config["wu"] * sig["u_pct"] * novelty
        + config["wd"] * sig["d"] * novelty
    )


def tune_gate(
    S,
    sig,
    nm,
    B,
    use_resid=True,
    allow_u=True,
    allow_d=True,
    force_open=False
):
    """
    Select gate weights using validation data.
    Apply a final audit check before opening the gate.
    """

    y = S.y
    intervals = S.interval

    novelty_source = sig["nres"] if use_resid else sig["n"]
    novelty = novelty_source[nm]

    # Step 1: Calculate baseline performance
    baseline = []

    for window in S.gate_windows:
        mask = select_topk(sig["p"][window], intervals[window], B)

        fraud_count = int(y[window][mask].sum())

        precision = (
            float(y[window][mask].mean())
            if mask.any() else 0.0
        )

        baseline.append((mask, fraud_count, precision))

    # Step 2: Test different weight combinations
    rows = []

    for wn in GRID_WN:
        for wu in (GRID_WU if allow_u else [0]):
            for wd in (GRID_WD if allow_d else [0]):

                if wn == 0 and wu == 0 and wd == 0:
                    continue

                deltas = []
                precision_drops = []
                block_differences = []

                for window, base in zip(S.gate_windows, baseline):

                    base_mask, base_fraud, base_precision = base

                    p = sig["p"][window]
                    n = novelty[window]

                    scores = (
                        p
                        + wn * n * (1 - p)
                        + wu * sig["u_pct"][window] * n
                        + wd * sig["d"][window] * n
                    )

                    new_mask = select_topk(
                        scores,
                        intervals[window],
                        B
                    )

                    new_fraud = int(y[window][new_mask].sum())

                    new_precision = (
                        float(y[window][new_mask].mean())
                        if new_mask.any() else 0.0
                    )

                    deltas.append(new_fraud - base_fraud)

                    precision_drops.append(
                        base_precision - new_precision
                    )

                    block_differences.append(
                        block_delta(
                            y[window],
                            intervals[window],
                            new_mask,
                            base_mask
                        )
                    )

                deltas = np.asarray(deltas)

                rows.append({
                    "wn": wn,
                    "wu": wu,
                    "wd": wd,
                    "mean_delta": float(deltas.mean()),
                    "pos": int((deltas > 0).sum()),
                    "neg": int((deltas < 0).sum()),
                    "prec_drop": float(np.mean(precision_drops)),
                    "lcb": lower_confidence_bound(
                        np.concatenate(block_differences)
                    )
                })

    # Step 3: Default configuration = closed gate
    closed = {
        "g": 0,
        "wn": 0.0,
        "wu": 0.0,
        "wd": 0.0,
        "use_resid": use_resid,
        "val_mean_delta": 0.0,
        "val_pos_windows": 0,
        "val_prec_drop": 0.0,
        "audit_delta": np.nan,
        "audit_prec_drop": np.nan
    }

    candidates = pd.DataFrame(rows)

    if force_open:
        valid = candidates
    else:
        valid = candidates[
            (candidates.mean_delta >= MIN_GAIN)
            & (candidates.pos >= 2)
            & (candidates.prec_drop <= FALSE_REVIEW_CAP)
            & (candidates.lcb > GATE_MIN_LCB)
        ]

    if valid.empty:
        closed["reason"] = "validation criteria not met"
        return closed

    # Step 4: Select the best qualifying configuration
    valid = valid.assign(
        ws=valid.wn + valid.wu + valid.wd
    )

    best = valid.sort_values(
        ["lcb", "mean_delta", "ws"],
        ascending=[False, False, True]
    ).iloc[0]

    config = {
        "g": 1,
        "wn": float(best.wn),
        "wu": float(best.wu),
        "wd": float(best.wd),
        "use_resid": use_resid,
        "val_mean_delta": float(best.mean_delta),
        "val_pos_windows": int(best.pos),
        "val_prec_drop": float(best.prec_drop),
        "reason": "open"
    }

    # Step 5: Final audit check
    audit = S.idx["audit"]

    baseline_mask = select_topk(
        sig["p"][audit],
        intervals[audit],
        B
    )

    new_scores = gated_score(sig, nm, config)[audit]

    new_mask = select_topk(
        new_scores,
        intervals[audit],
        B
    )

    config["audit_delta"] = (
        int(y[audit][new_mask].sum())
        - int(y[audit][baseline_mask].sum())
    )

    config["audit_prec_drop"] = (
        float(y[audit][baseline_mask].mean())
        - float(y[audit][new_mask].mean())
    )

    if not force_open and (
        config["audit_delta"] <= 0
        or config["audit_prec_drop"] > FALSE_REVIEW_CAP
    ):
        closed.update({
            "reason": "failed last pre-test audit",
            "audit_delta": config["audit_delta"],
            "audit_prec_drop": config["audit_prec_drop"]
        })

        return closed

    return config


def fit_gates(S, sig, do_ablations=True):
    """
    Fit gate configurations for all novelty methods
    and review budgets.
    """

    G = {}

    # Main novelty-based gate configurations
    for nm in sig["n"]:
        G[f"gated_{nm}"] = {
            B: tune_gate(S, sig, nm, B)
            for B in REVIEW_BUDGETS
        }

    # Ablation experiments
    if do_ablations:

        G["abl_no_residual"] = {
            B: tune_gate(
                S, sig, "AE", B,
                use_resid=False
            )
            for B in REVIEW_BUDGETS
        }

        G["abl_no_gate"] = {
            B: tune_gate(
                S, sig, "AE", B,
                force_open=True
            )
            for B in REVIEW_BUDGETS
        }

        G["abl_no_uncertainty_term"] = {
            B: tune_gate(
                S, sig, "AE", B,
                allow_u=False
            )
            for B in REVIEW_BUDGETS
        }

        G["abl_no_drift_term"] = {
            B: tune_gate(
                S, sig, "AE", B,
                allow_d=False
            )
            for B in REVIEW_BUDGETS
        }

    return G

