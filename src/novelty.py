import logging
import time
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

from src.models import benchmark_inference, model_size_bytes
from src.training import train_ae, ae_score, train_svdd, svdd_score, n_params

logger = logging.getLogger(__name__)


def calculate_novelty(reference_data, current_data, n_neighbors=5):
    """Calculate novelty using distance from reference samples."""
    reference_data = np.asarray(reference_data)
    current_data = np.asarray(current_data)

    neighbors = NearestNeighbors(n_neighbors=n_neighbors)
    neighbors.fit(reference_data)
    distances, _ = neighbors.kneighbors(current_data)
    return distances.mean(axis=1)


def _subsample_rows(X, max_rows, seed):
    if max_rows is None or len(X) <= max_rows:
        return X
    idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
    return X[idx]


def train_novelty_suite(
    Xd_legit_train,
    Xd_eval,
    Xd_test,
    seed: int = 42,
    ae_epochs: int = 10,
    svdd_epochs: int = 10,
    ae_rows: int = 60_000,
    if_rows: int = 60_000,
    if_trees: int = 100,
):
    """
    Train Autoencoder, Deep SVDD, and Isolation Forest strictly on legitimate
    training rows (`Xd_legit_train`), score `Xd_eval`, and benchmark inference on `Xd_test`.
    """
    logger.info("Training novelty suite (seed=%d, legit_train_rows=%d)", seed, len(Xd_legit_train))
    models = {}
    fit_s = {}
    inf_ms = {}
    sizes_bytes = {}

    t0 = time.perf_counter()
    models["AE"] = train_ae(Xd_legit_train, seed=seed, epochs=ae_epochs, max_rows=ae_rows)
    fit_s["AE"] = time.perf_counter() - t0
    sizes_bytes["AE"] = 4 * n_params(models["AE"])

    t0 = time.perf_counter()
    models["SVDD"] = train_svdd(Xd_legit_train, seed=seed, epochs=svdd_epochs, max_rows=ae_rows)
    fit_s["SVDD"] = time.perf_counter() - t0
    sizes_bytes["SVDD"] = 4 * n_params(models["SVDD"])

    t0 = time.perf_counter()
    if_sample = _subsample_rows(Xd_legit_train, if_rows, seed)
    models["IF"] = IsolationForest(
        n_estimators=if_trees,
        random_state=seed,
        n_jobs=-1,
    ).fit(if_sample)
    fit_s["IF"] = time.perf_counter() - t0
    sizes_bytes["IF"] = model_size_bytes(models["IF"])

    fns = {
        "AE": lambda X: ae_score(models["AE"], X),
        "SVDD": lambda X: svdd_score(models["SVDD"], X),
        "IF": lambda X: -models["IF"].score_samples(X).astype(np.float32),
    }

    raw_eval = {}
    for name, fn in fns.items():
        raw_eval[name] = fn(Xd_eval)
        inf_ms[name] = benchmark_inference(fn, Xd_test)
        logger.info("Novelty %s: fit=%.2fs, infer=%.2f ms/10k", name, fit_s[name], inf_ms[name])

    return {
        "models": models,
        "fns": fns,
        "raw_eval": raw_eval,
        "fit_s": fit_s,
        "inf_ms": inf_ms,
        "sizes_bytes": sizes_bytes,
    }
