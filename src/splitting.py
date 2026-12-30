
import numpy as np


def chronological_split(time_values):
    """
    Reproduce the original VIGIL-R chronological split.
    """

    t = np.asarray(time_values)
    n = len(t)

    if n < 10:
        raise ValueError("At least 10 rows are required.")

    if not np.all(np.diff(t) >= 0):
        raise ValueError("Data must be sorted chronologically.")

    i1 = int(0.6 * n)
    i2 = int(0.8 * n)

    train = np.arange(0, i1)
    validation = np.arange(i1, i2)
    test = np.arange(i2, n)

    nv = len(validation)

    c = [
        0,
        int(0.2 * nv),
        int(0.5 * nv),
        int(0.85 * nv),
        nv
    ]

    splits = {
        "train": train,
        "es": validation[c[0]:c[1]],
        "cal": validation[c[1]:c[2]],
        "gate": validation[c[2]:c[3]],
        "audit": validation[c[3]:c[4]],
        "test": test
    }

    splits["gate_windows"] = np.array_split(
        splits["gate"], 3
    )

    splits["test_slices"] = np.array_split(
        splits["test"], 3
    )

    # Verify chronological order and no overlap
    keys = ["train", "es", "cal", "gate", "audit", "test"]

    for previous, current in zip(keys[:-1], keys[1:]):
        assert splits[previous][-1] < splits[current][0]

    return splits
