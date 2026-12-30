import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.metrics import calibration_metrics, psi


def calibrate_model(model, X_train, y_train, method="sigmoid"):
    """Calibrate a trained classification model using cross-validation."""
    calibrated_model = CalibratedClassifierCV(
        model,
        method=method,
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)
    return calibrated_model


def get_calibrated_probabilities(model, X):
    """Return calibrated fraud probabilities."""
    probabilities = model.predict_proba(X)[:, 1]
    return np.clip(probabilities, 0, 1)


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class PlattCalibrator:
    """Picklable Platt scaling calibrator fitted on logits."""

    def __init__(self):
        self.model = LogisticRegression(C=1e4, max_iter=500)
        self._fallback = False

    def fit(self, raw_scores, y):
        y_arr = np.asarray(y, dtype=int)
        if len(np.unique(y_arr)) < 2:
            self._fallback = True
            return self
        self._fallback = False
        x = logit(raw_scores)[:, None]
        self.model.fit(x, y_arr)
        return self

    def __call__(self, scores):
        scores_arr = np.asarray(scores, dtype=float)
        if self._fallback:
            return np.clip(scores_arr, 0.0, 1.0)
        return self.model.predict_proba(logit(scores_arr)[:, None])[:, 1]


class IsotonicCalibrator:
    """Picklable isotonic regression calibrator."""

    def __init__(self):
        self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, raw_scores, y):
        self.model.fit(np.asarray(raw_scores, dtype=float), np.asarray(y, dtype=float))
        return self

    def __call__(self, scores):
        return self.model.predict(np.asarray(scores, dtype=float))


def fit_platt(raw_scores, y):
    """Fit Platt scaling (logistic regression on logits) on calibration data."""
    return PlattCalibrator().fit(raw_scores, y)


def fit_isotonic(raw_scores, y):
    """Fit isotonic regression calibrator on calibration data."""
    return IsotonicCalibrator().fit(raw_scores, y)


def percentile_from_reference(reference, values):
    """Compute empirical cumulative percentile relative to a historical reference array."""
    ref = np.sort(np.asarray(reference, dtype=float))
    vals = np.asarray(values, dtype=float)
    return np.searchsorted(ref, vals, side="right") / max(1, len(ref))


def drift_flags(score_ev, interval_ev, ref, window=3, min_rows=300, threshold=0.10):
    """
    Flag review intervals where the trailing-window unlabeled score distribution
    has PSI >= threshold compared against the historical calibration reference.
    """
    score_ev = np.asarray(score_ev, dtype=float)
    interval_ev = np.asarray(interval_ev)
    d = np.zeros(len(score_ev), dtype=np.float32)
    uniq = np.unique(interval_ev)
    for k, u in enumerate(uniq):
        trailing = uniq[max(0, k - window + 1) : k + 1]
        m = np.isin(interval_ev, trailing)
        if m.sum() >= min_rows and psi(ref, score_ev[m]) >= threshold:
            d[interval_ev == u] = 1.0
    return d


class SignalBuilder:
    """
    Fits calibrators, historical novelty/uncertainty references, and risk-conditional
    novelty medians strictly on `cal` (using `gate` only for calibrator selection).
    Never accesses `audit` or `test`.
    """

    def fit(self, S, p_raw, nov, u):
        idx = S.idx
        y = S.y
        cal = idx["cal"]
        sel = idx["gate"]

        self.cals = {
            "platt": fit_platt(p_raw[cal], y[cal]),
            "isotonic": fit_isotonic(p_raw[cal], y[cal]),
        }
        self.cal_name = min(
            self.cals,
            key=lambda k: brier_score_loss(
                y[sel], np.clip(self.cals[k](p_raw[sel]), 0.0, 1.0)
            ),
        )

        self.ref = cal[y[cal] == 0]
        if len(self.ref) == 0:
            self.ref = cal
        self.p_ref = np.asarray(p_raw[cal], dtype=float)
        self.edges = np.unique(np.quantile(p_raw[cal], [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]))
        self.nov_ref = {k: np.sort(np.asarray(v[self.ref], dtype=float)) for k, v in nov.items()}
        self.u_ref = np.sort(np.asarray(u[cal], dtype=float))

        bins_ref = np.searchsorted(self.edges, p_raw[self.ref], side="right")
        self.mb = {}
        for k, v in nov.items():
            n_ref = percentile_from_reference(self.nov_ref[k], v[self.ref])
            meds = np.full(len(self.edges) + 1, float(np.median(n_ref)))
            for b in range(len(meds)):
                mm = bins_ref == b
                if mm.sum() >= 20:
                    meds[b] = float(np.median(n_ref[mm]))
            self.mb[k] = meds
        return self

    def transform(self, p_raw, nov, u):
        p_raw = np.asarray(p_raw, dtype=float)
        pc = np.clip(self.cals[self.cal_name](p_raw) + 1e-7 * p_raw, 0.0, 1.0)
        out = {
            "p": pc.astype(np.float32),
            "p_raw": p_raw.astype(np.float32),
            "p_pct": percentile_from_reference(self.p_ref, p_raw).astype(np.float32),
            "n": {},
            "nres": {},
        }
        bins = np.searchsorted(self.edges, p_raw, side="right")
        for k, v in nov.items():
            n_pct = percentile_from_reference(self.nov_ref[k], v)
            base = self.mb[k][bins]
            n_res = np.clip((n_pct - base) / np.maximum(1.0 - base, 1e-3), 0.0, 1.0)
            out["n"][k] = n_pct.astype(np.float32)
            out["nres"][k] = n_res.astype(np.float32)
        out["u_pct"] = percentile_from_reference(self.u_ref, u).astype(np.float32)
        return out


def expand_eval_array(n_total: int, ev_idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.full(n_total, np.nan, dtype=np.float32)
    out[ev_idx] = np.asarray(values, dtype=np.float32)
    return out


def build_signals(S, builder: SignalBuilder, p_raw, nov, u, drift_psi_threshold=0.10):
    ev = S.ev
    t = builder.transform(p_raw[ev], {k: v[ev] for k, v in nov.items()}, u[ev])
    sig = {
        "p": expand_eval_array(S.n, ev, t["p"]),
        "p_raw": expand_eval_array(S.n, ev, t["p_raw"]),
        "p_pct": expand_eval_array(S.n, ev, t["p_pct"]),
        "u_pct": expand_eval_array(S.n, ev, t["u_pct"]),
        "n": {k: expand_eval_array(S.n, ev, v) for k, v in t["n"].items()},
        "nres": {k: expand_eval_array(S.n, ev, v) for k, v in t["nres"].items()},
        "cal_name": builder.cal_name,
    }
    sig["d"] = expand_eval_array(
        S.n,
        ev,
        drift_flags(p_raw[ev], S.interval[ev], builder.p_ref, threshold=drift_psi_threshold),
    )
    return sig


def delayed_calibration_replay(
    S,
    raw,
    y_used,
    delay,
    strategy: str,
    seed: int,
    refit_days: int = 1,
    drift_psi: float = 0.10,
    window_size: int = 100_000,
    min_pos: int = 30,
):
    """
    Simulate delayed label maturity r_i = t_i + delay and verify only labels
    with r_i <= scoring_time are used to refit calibration.
    """
    idx = S.idx
    test = idx["test"]
    t = S.t
    n = S.n

    if delay == "mixed":
        rng = np.random.default_rng(seed)
        delays_sec = rng.choice([0, 1, 7, 14], size=n, p=[0.4, 0.3, 0.2, 0.1]) * 86400.0
    else:
        delays_sec = np.full(n, float(delay) * 86400.0)

    rel = t + delays_sec
    pool_base = np.r_[idx["cal"], idx["gate"], idx["audit"]]
    t_dep = t[test[0]]

    def fit_on(ix):
        if len(ix) == 0 or y_used[ix].sum() < min_pos or (len(ix) - y_used[ix].sum()) < min_pos:
            return None
        return fit_platt(raw[ix], y_used[ix])

    static_cal = fit_on(idx["cal"][rel[idx["cal"]] <= t_dep]) or fit_platt(raw[idx["cal"]], y_used[idx["cal"]])
    cur = static_cal
    last_fit = -1e18
    p_out = np.empty(len(test), dtype=np.float64)
    days = S.interval[test]
    uniq = np.unique(days)
    log = []

    for k, d in enumerate(uniq):
        rows = np.flatnonzero(days == d)
        now = t[test[rows[0]]]
        if strategy == "rolling_matured":
            trigger = (now - last_fit) >= refit_days * 86400.0
        elif strategy == "drift_triggered":
            w = np.isin(days, uniq[max(0, k - 2) : k + 1])
            trigger = bool(
                w.sum() >= 300
                and psi(raw[idx["cal"]], raw[test][w]) >= drift_psi
                and (now - last_fit) >= 86400.0
            )
        else:
            trigger = False

        if trigger:
            cand = np.r_[pool_base, test[: rows[0]]]
            mature = cand[rel[cand] <= now]
            assert mature.size == 0 or rel[mature].max() <= now, "Label leakage: immature label used"
            f = fit_on(mature[-window_size:])
            if f is not None:
                cur = f
                last_fit = now
                log.append((float(now), int(len(mature[-window_size:])), int(y_used[mature[-window_size:]].sum())))

        p_out[rows] = np.clip(cur(raw[test[rows]]), 0.0, 1.0)

    return p_out, log


def run_delay_experiment(S, raw, label_delays, seed: int = 42, refit_days: int = 1, drift_psi: float = 0.10):
    y = S.y
    test = S.idx["test"]
    yt = y[test]
    rr_all = np.arange(len(test))
    regs = [("all", rr_all)] + [(f"slice{i + 1}", r) for i, r in enumerate(np.array_split(rr_all, 3))]

    rows = []
    preds = {}
    for delay in label_delays:
        for strat in ["static", "rolling_matured", "drift_triggered"]:
            p, log = delayed_calibration_replay(
                S, raw, y, delay, strat, seed, refit_days=refit_days, drift_psi=drift_psi
            )
            preds[(delay, strat)] = p
            for rn, rr in regs:
                m = calibration_metrics(yt[rr], p[rr])
                m.update(
                    delay_days=str(delay),
                    strategy=strat,
                    region=rn,
                    n_refits=len(log),
                    mean_matured_labels=float(np.mean([l[1] for l in log])) if log else 0.0,
                    mean_matured_fraud=float(np.mean([l[2] for l in log])) if log else 0.0,
                )
                rows.append(m)
    return pd.DataFrame(rows), preds


def check_delay_leakage_invariance(S, raw, delay_days: int = 7, seed: int = 42, refit_days: int = 1) -> bool:
    """
    G4 leakage-invariance test: flip all labels that do not mature before the end
    of the test window and assert predictions are bit-identical.
    """
    y = S.y
    test = S.idx["test"]
    y_flipped = y.copy()
    late = test[S.t[test] > S.t[test[-1]] - delay_days * 86400.0]
    y_flipped[late] = 1 - y_flipped[late]

    pa, _ = delayed_calibration_replay(S, raw, y, delay_days, "rolling_matured", seed, refit_days=refit_days)
    pb, _ = delayed_calibration_replay(S, raw, y_flipped, delay_days, "rolling_matured", seed, refit_days=refit_days)
    return bool(np.array_equal(pa, pb))
