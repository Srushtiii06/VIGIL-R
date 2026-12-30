import numpy as np
from src.splitting import chronological_split


def test_chronological_splits_coverage_and_windows():
    times = np.arange(5000)
    splits = chronological_split(times)

    main_parts = [
        splits[name]
        for name in ["train", "es", "cal", "gate", "audit", "test"]
    ]
    combined = np.concatenate(main_parts)

    assert len(combined) == 5000
    assert len(np.unique(combined)) == 5000
    assert np.array_equal(np.sort(combined), np.arange(5000))
    assert [len(x) for x in splits["gate_windows"]] == [117, 117, 116]
    assert [len(x) for x in splits["test_slices"]] == [334, 333, 333]
