from pathlib import Path
from src.datasets import load_paysim_data, build_paysim_dataset

ROOT = Path(__file__).resolve().parent.parent


def test_paysim_pipeline_sample():
    path = ROOT / "data" / "raw" / "paysim" / "PS_20174392719_1491204439457_log.csv"
    df = load_paysim_data(path, max_rows=5000)
    X, y, t, amount, interval = build_paysim_dataset(df)

    assert len(X) == len(y) == len(t) == len(amount) == len(interval) == 5000
    assert (t[1:] >= t[:-1]).all()
    assert "isFraud" not in X.columns
    assert "isFlaggedFraud" not in X.columns
    assert not any("balance" in col.lower() for col in X.columns)
