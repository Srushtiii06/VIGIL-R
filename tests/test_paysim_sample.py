from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_paysim_sample_schema():
    path = ROOT / "data" / "raw" / "paysim" / "PS_20174392719_1491204439457_log.csv"
    df = pd.read_csv(path, nrows=5000)

    assert df.shape[0] == 5000
    for col in ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]:
        assert col in df.columns
    assert set(df["isFraud"].unique()).issubset({0, 1})
    assert df["step"].min() <= df["step"].max()
