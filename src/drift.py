import numpy as np
import pandas as pd

from src.calibration import drift_flags
from src.gate import gated_score
from src.metrics import psi, select_topk


def calculate_drift(reference_data, current_data):
    """Calculate distribution drift using PSI."""
    return psi(reference_data, current_data)


def interpret_drift(psi_value):
    """Provide a basic interpretation of PSI."""
    if psi_value < 0.10:
        return "Low drift"
    elif psi_value < 0.20:
        return "Moderate drift"
    else:
        return "High drift"


def monitor_drift(reference_data, current_data):
    """Calculate PSI and return a drift report."""
    drift_value = calculate_drift(reference_data, current_data)
    return {
        "PSI": drift_value,
        "drift_status": interpret_drift(drift_value),
    }


def evaluate_interval_drift(
    raw_cal,
    raw_test,
    y_test,
    interval_test,
    threshold: float = 0.10,
    min_rows: int = 100,
) -> pd.DataFrame:
    """Compute PSI per test review interval vs historical `cal` score distribution."""
    raw_cal = np.asarray(raw_cal, dtype=float)
    raw_test = np.asarray(raw_test, dtype=float)
    y_test = np.asarray(y_test, dtype=int)
    interval_test = np.asarray(interval_test)

    rows = []
    for iv in np.unique(interval_test):
        m = interval_test == iv
        psi_val = psi(raw_cal, raw_test[m]) if m.sum() >= min_rows else np.nan
        rows.append(
            {
                "interval": int(iv),
                "n": int(m.sum()),
                "PSI": psi_val,
                "drift_flag": bool(np.isfinite(psi_val) and psi_val >= threshold),
                "drift_status": interpret_drift(psi_val) if np.isfinite(psi_val) else "Insufficient rows",
                "fraud_rate": float(y_test[m].mean()),
                "mean_risk": float(raw_test[m].mean()),
            }
        )
    return pd.DataFrame(rows)


def benign_shift_stress_test(
    S,
    ens_models,
    nov_fns,
    sig,
    gates,
    builder,
    pred_fn,
    review_budgets,
    delta: float = 0.5,
    frac: float = 0.15,
    seed: int = 0,
    drift_psi_threshold: float = 0.10,
) -> pd.DataFrame:
    """
    Apply a synthetic label-preserving shift (+delta * std on `frac` numeric columns)
    to test rows and compare novelty alarm rates and false reviews with vs without gate.
    """
    test = S.idx["test"]
    rng = np.random.default_rng(seed)
    nnum = len(S.enc.num_cols)
    if nnum == 0:
        return pd.DataFrame()

    cols = rng.choice(np.arange(nnum), max(1, int(frac * nnum)), replace=False)
    with np.errstate(all="ignore"):
        sd = np.nanstd(S.Xt[S.legit_tr][:, cols], axis=0)
    sd[~np.isfinite(sd)] = 0.0

    Xs = S.Xt[test].copy()
    Xs[:, cols] = Xs[:, cols] + delta * sd
    Xds = S.enc.transform_dense(Xs)

    raws_s = [pred_fn(m, Xs) for m in ens_models]
    u_s = np.std(raws_s, axis=0)
    nv_s = {k: fn(Xds) for k, fn in nov_fns.items()}
    t_s = builder.transform(raws_s[0], nv_s, u_s)
    d_s = drift_flags(raws_s[0], S.interval[test], builder.p_ref, threshold=drift_psi_threshold)

    yt = S.y[test]
    ivt = S.interval[test]

    def full(a):
        out = np.full(S.n, np.nan, dtype=np.float32)
        out[test] = a
        return out

    sig_s = {
        "p": full(t_s["p"]),
        "u_pct": full(t_s["u_pct"]),
        "d": full(d_s),
        "n": {k: full(v) for k, v in t_s["n"].items()},
        "nres": {k: full(v) for k, v in t_s["nres"].items()},
    }

    rows = []
    for cond, sg in [("original", sig), ("benign_shifted", sig_s)]:
        legit = yt == 0
        for k in nov_fns:
            rows.append(
                {
                    "condition": cond,
                    "metric": f"legit_share_novelty_pct>=0.99 ({k})",
                    "value": float((sg["n"][k][test][legit] >= 0.99).mean()),
                }
            )
            rows.append(
                {
                    "condition": cond,
                    "metric": f"legit_share_residual_n*>=0.5 ({k})",
                    "value": float((sg["nres"][k][test][legit] >= 0.5).mean()),
                }
            )
        for B in review_budgets:
            for pol, sc in [
                ("risk_only", sg["p"]),
                ("gated_AE", gated_score(sg, "AE", gates["gated_AE"][B])),
                ("novelty_only_AE", sg["n"]["AE"]),
            ]:
                mk = select_topk(sc[test], ivt, B)
                rows.append(
                    {
                        "condition": cond,
                        "metric": f"{pol} @B={B}: false_reviews_per_10k",
                        "value": float((mk & ~(yt == 1)).sum() / len(yt) * 1e4),
                    }
                )
                rows.append(
                    {
                        "condition": cond,
                        "metric": f"{pol} @B={B}: fraud_captured",
                        "value": float((mk & (yt == 1)).sum()),
                    }
                )
    return pd.DataFrame(rows).pivot_table(index="metric", columns="condition", values="value").reset_index()
