
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve
)


def safe_auc(y, scores):
    y = np.asarray(y)

    if 0 < y.sum() < len(y):
        return float(roc_auc_score(y, scores))

    return np.nan


def safe_ap(y, scores):
    y = np.asarray(y)

    if y.sum() > 0:
        return float(average_precision_score(y, scores))

    return np.nan


def ece_fixed(y, p, bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    bin_ids = np.minimum((p * bins).astype(int), bins - 1)
    error = 0.0

    for i in range(bins):
        mask = bin_ids == i

        if mask.any():
            error += mask.mean() * abs(
                y[mask].mean() - p[mask].mean()
            )

    return float(error)


def ece_adaptive(y, p, bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    order = np.argsort(p)
    y = y[order]
    p = p[order]

    error = 0.0

    for chunk in np.array_split(np.arange(len(p)), bins):
        if len(chunk):
            error += len(chunk) / len(p) * abs(
                y[chunk].mean() - p[chunk].mean()
            )

    return float(error)


def nll(y, p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)

    return float(-np.mean(
        y * np.log(p) + (1 - y) * np.log(1 - p)
    ))


def calibration_metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)

    return {
        "Brier": float(brier_score_loss(y, p)),
        "NLL": nll(y, p),
        "ECE_fixed": ece_fixed(y, p),
        "ECE_adaptive": ece_adaptive(y, p),
        "mean_probability": float(p.mean()),
        "fraud_rate": float(y.mean())
    }


def psi(expected, actual, bins=10):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    edges = np.unique(
        np.quantile(expected, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)

    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)

    return float(np.sum((a - e) * np.log(a / e)))


def select_topk(scores, intervals, budget):
    scores = np.nan_to_num(
        np.asarray(scores, dtype=float),
        nan=-np.inf,
        posinf=1e18
    )

    intervals = np.asarray(intervals)
    n = len(scores)

    if n == 0:
        return np.zeros(0, dtype=bool)

    order = np.lexsort((-scores, intervals))
    sorted_intervals = intervals[order]

    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = sorted_intervals[1:] != sorted_intervals[:-1]

    starts = np.flatnonzero(new)
    sizes = np.diff(np.r_[starts, n])
    group_ids = np.cumsum(new) - 1

    rank = np.arange(n) - starts[group_ids]
    k = np.ceil(np.round(budget * sizes, 9)).astype(int)

    mask = np.zeros(n, dtype=bool)
    mask[order[rank < k[group_ids]]] = True

    return mask


def block_codes(intervals):
    return np.unique(
        np.asarray(intervals),
        return_inverse=True
    )[1]


def f1_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )

    return float(thresholds[np.argmax(f1)]) if len(thresholds) else 0.5
