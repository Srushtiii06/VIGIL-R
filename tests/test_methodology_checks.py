from types import SimpleNamespace
import numpy as np

from src.calibration import SignalBuilder, check_delay_leakage_invariance
from src.drift import evaluate_interval_drift
from src.evaluation import holm_correction, paired_block_bootstrap


def test_signal_builder_and_leakage_separation():
    rng = np.random.default_rng(7)
    n = 400
    y = (rng.uniform(size=n) < 0.15).astype(int)
    p_raw = np.clip(0.1 + 0.6 * y + rng.normal(0, 0.15, size=n), 0.01, 0.99)
    nov = {"AE": rng.uniform(0, 1, size=n)}
    u = rng.uniform(0, 0.2, size=n)

    idx = {
        "train": np.arange(0, 200),
        "es": np.arange(200, 240),
        "cal": np.arange(240, 280),
        "gate": np.arange(280, 320),
        "audit": np.arange(320, 350),
        "test": np.arange(350, 400),
    }
    S = SimpleNamespace(idx=idx, y=y)
    # Poison test labels: SignalBuilder.fit must ignore audit/test completely
    y_poisoned = y.copy()
    y_poisoned[idx["test"]] = 1 - y_poisoned[idx["test"]]
    S_poison = SimpleNamespace(idx=idx, y=y_poisoned)

    b1 = SignalBuilder().fit(S, p_raw, nov, u)
    b2 = SignalBuilder().fit(S_poison, p_raw, nov, u)

    t1 = b1.transform(p_raw[idx["test"]], {"AE": nov["AE"][idx["test"]]}, u[idx["test"]])
    t2 = b2.transform(p_raw[idx["test"]], {"AE": nov["AE"][idx["test"]]}, u[idx["test"]])
    assert b1.cal_name == b2.cal_name
    assert np.allclose(t1["p"], t2["p"])
    assert np.allclose(t1["nres"]["AE"], t2["nres"]["AE"])


def test_delay_leakage_invariance_g4():
    rng = np.random.default_rng(12)
    n = 1200
    t = np.arange(n, dtype=float) * 3600.0  # 1 hour per row -> 50 days
    interval = (t // 86400.0).astype(int)
    y = (rng.uniform(size=n) < 0.12).astype(int)
    raw = np.clip(0.1 + 0.5 * y + rng.normal(0, 0.15, size=n), 0.01, 0.99)
    idx = {
        "train": np.arange(0, 600),
        "es": np.arange(600, 660),
        "cal": np.arange(660, 780),
        "gate": np.arange(780, 900),
        "audit": np.arange(900, 960),
        "test": np.arange(960, 1200),
    }
    S = SimpleNamespace(n=n, y=y, t=t, interval=interval, idx=idx)
    assert check_delay_leakage_invariance(S, raw, delay_days=7, seed=42, refit_days=1)


def test_paired_block_bootstrap_holm_and_drift():
    a = np.array([5, 6, 4, 7, 5])
    b = np.array([2, 3, 2, 3, 2])
    total_d, lo, hi, p = paired_block_bootstrap(a, b, n_boot=300, seed=42)
    assert total_d == 15.0
    assert lo > 0.0
    assert hi >= lo
    assert 0.0 <= p <= 1.0

    adj = holm_correction([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])

    rng = np.random.default_rng(0)
    df = evaluate_interval_drift(
        raw_cal=rng.uniform(0, 0.3, size=500),
        raw_test=rng.uniform(0.5, 0.9, size=300),
        y_test=np.zeros(300, dtype=int),
        interval_test=np.repeat([10, 11], 150),
        threshold=0.10,
        min_rows=100,
    )
    assert len(df) == 2
    assert df["drift_flag"].all()
