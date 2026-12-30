from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_ulb_sample_schema():
    path = ROOT / "data" / "raw" / "ulb" / "creditcard.csv"
    df = pd.read_csv(path, nrows=5000)

    assert df.shape[0] == 5000
    assert "Time" in df.columns
    assert "Amount" in df.columns
    assert "Class" in df.columns
    assert set(df["Class"].unique()).issubset({0, 1})
    assert df["Time"].min() <= df["Time"].max()
