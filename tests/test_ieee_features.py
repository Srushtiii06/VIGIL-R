import pandas as pd
from src.datasets import build_ieee_dataset


def test_build_ieee_dataset_features():
    df = pd.DataFrame({
        "TransactionID": [101, 102, 103],
        "TransactionDT": [3600, 7200, 90000],
        "TransactionAmt": [100.50, 200.25, 300.75],
        "isFraud": [0, 1, 0],
        "ProductCD": ["W", "H", "C"],
        "DeviceInfo": ["A", "B", "C"],
    })

    result = build_ieee_dataset(df)

    assert len(result["X"]) == 3
    assert result["y"].tolist() == [0, 1, 0]
    assert result["amount"].tolist() == [100.50, 200.25, 300.75]
    assert result["interval"].tolist() == [0, 0, 1]

    assert "TransactionID" not in result["X"].columns
    assert "TransactionDT" not in result["X"].columns
    assert "isFraud" not in result["X"].columns
    assert "ProductCD" in result["X"].columns

    assert "hour" in result["X"].columns
    assert "day_of_week" in result["X"].columns
    assert "amt_log" in result["X"].columns
    assert "amt_fraction" in result["X"].columns
