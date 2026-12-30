import numpy as np


def causal_group_feats(codes, t, amt, valid=None):
    """
    Generate entity-based features using past transactions only.

    Returns:
    1. Past transaction count
    2. Time since previous transaction
    3. Average past transaction amount
    4. Current amount / average past amount
    """

    n = len(codes)

    if n == 0:
        return np.empty((4, 0), dtype=np.float32)

    order = np.argsort(codes, kind="stable")

    c = codes[order]
    ts = np.asarray(t)[order]
    am = np.asarray(amt, dtype=float)[order]

    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = c[1:] != c[:-1]

    start = np.maximum.accumulate(
        np.where(new, np.arange(n), 0)
    )

    cnt = np.arange(n) - start

    cs = np.cumsum(am)
    prev_sum = cs - am - (cs[start] - am[start])

    with np.errstate(all="ignore"):
        mean_past = np.where(
            cnt > 0,
            prev_sum / np.maximum(cnt, 1),
            np.nan
        )

        prev_t = np.r_[np.nan, ts[:-1]]

        since = np.where(
            cnt > 0,
            ts - prev_t,
            np.nan
        )

        ratio = np.where(
            cnt > 0,
            am / np.maximum(mean_past, 1e-6),
            np.nan
        )

    out = np.empty((4, n), dtype=np.float32)

    for k, v in enumerate(
        (cnt.astype(float), since, mean_past, ratio)
    ):
        out[k][order] = v

    if valid is not None:
        out[:, ~np.asarray(valid)] = np.nan

    return out