from pathlib import Path
from src.datasets import load_ulb_data, build_ulb_dataset

ROOT = Path(__file__).resolve().parent.parent


def test_ulb_pipeline_sample():
    path = ROOT / "data" / "raw" / "ulb" / "creditcard.csv"
    df = load_ulb_data(path, max_rows=5000)
    X, y, t, amount, interval = build_ulb_dataset(df)

    assert len(X) == len(y) == len(t) == len(amount) == len(interval) == 5000
    assert (t[1:] >= t[:-1]).all()
    assert "Time" not in X.columns
    assert "Class" not in X.columns
    assert all(f"V{i}" in X.columns for i in range(1, 29))
