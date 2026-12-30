import numpy as np
from src.splitting import chronological_split


def test_chronological_split_sizes():
    time_values = np.arange(1000)
    splits = chronological_split(time_values)

    assert len(splits["train"]) == 600
    assert len(splits["test"]) == 200
    assert len(splits["es"]) == 40
    assert len(splits["cal"]) == 60
    assert len(splits["gate"]) == 70
    assert len(splits["audit"]) == 30
    assert len(splits["gate_windows"]) == 3
    assert len(splits["test_slices"]) == 3
