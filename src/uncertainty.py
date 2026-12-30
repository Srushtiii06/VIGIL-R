import numpy as np
import pandas as pd

from src.calibration import logit
from src.metrics import safe_ap, safe_auc


def uncertainty_signals(p_raw, u_ens, mc_var, thr: float, p_cal=None):
    """Build separate uncertainty proxy signals without conflating model families."""
    p_raw = np.asarray(p_raw, dtype=float)
    signals = {
        "uncertainty_only_margin": (1.0 - np.abs(2.0 * p_raw - 1.0)).astype(np.float32),
        "uncertainty_only_threshold_dist": (-np.abs(logit(p_raw) - logit(thr))).astype(np.float32),
        "uncertainty_only_ensemble": np.asarray(u_ens, dtype=np.float32),
        "uncertainty_only_mc_dropout": np.asarray(mc_var, dtype=np.float32) if mc_var is not None else None,
    }
    if p_cal is not None:
        p_cal = np.asarray(p_cal, dtype=float)
        signals["uncertainty_only_margin_cal"] = (1.0 - np.abs(2.0 * p_cal - 1.0)).astype(np.float32)
    return signals


def risk_coverage_curve(u, err, y, coverages=(0.5, 0.7, 0.8, 0.9, 0.95)):
    """Accept lowest-uncertainty cases first; return selective error and fraud coverage."""
    u = np.asarray(u, dtype=float)
    err = np.asarray(err, dtype=float)
    y = np.asarray(y, dtype=int)
    order = np.argsort(u, kind="mergesort")
    n = len(u)
    rows = []
    for c in coverages:
        acc = order[: max(1, int(round(c * n)))]
        rows.append(
            {
                "coverage": float(c),
                "selective_error": float(err[acc].mean()),
                "fraud_share_covered": float(y[acc].sum() / max(1, y.sum())),
            }
        )
    return pd.DataFrame(rows)


def evaluate_uncertainty_proxies(
    y_test,
    p_raw_test,
    p_cal_test,
    thr_primary,
    u_ens_test,
    mc_plain_test,
    mc_var_test,
    thr_mlp,
):
    """Evaluate error-detection AUPRC/AUROC and risk-coverage curves for each uncertainty proxy."""
    y_test = np.asarray(y_test, dtype=int)
    err_primary = (np.asarray(p_raw_test) >= thr_primary) != (y_test == 1)
    targets = [("XGBoost_errors", err_primary)]

    proxies = {
        "margin_raw": 1.0 - np.abs(2.0 * np.asarray(p_raw_test) - 1.0),
        "margin_calibrated": 1.0 - np.abs(2.0 * np.asarray(p_cal_test) - 1.0),
        "threshold_distance": -np.abs(logit(p_raw_test) - logit(thr_primary)),
        "ensemble_disagreement": np.asarray(u_ens_test),
    }

    if mc_plain_test is not None and mc_var_test is not None:
        err_mlp = (np.asarray(mc_plain_test) >= thr_mlp) != (y_test == 1)
        targets.append(("MLP_errors", err_mlp))
        proxies["mc_dropout_MLP"] = np.asarray(mc_var_test)

    slices = [("all", np.arange(len(y_test)))] + [
        (f"slice{i + 1}", r) for i, r in enumerate(np.array_split(np.arange(len(y_test)), 3))
    ]

    err_rows = []
    for sig_name, sig_vals in proxies.items():
        for tgt_name, err in targets:
            for reg_name, rr in slices:
                err_rows.append(
                    {
                        "signal": sig_name,
                        "target": tgt_name,
                        "region": reg_name,
                        "error_rate": float(err[rr].mean()),
                        "error_detection_AUPRC": safe_ap(err[rr], sig_vals[rr]),
                        "error_detection_AUROC": safe_auc(err[rr], sig_vals[rr]),
                    }
                )

    rc_frames = []
    for sig_name, sig_vals in proxies.items():
        df_rc = risk_coverage_curve(sig_vals, err_primary, y_test)
        df_rc["signal"] = sig_name
        rc_frames.append(df_rc)

    return pd.DataFrame(err_rows), pd.concat(rc_frames, ignore_index=True)
