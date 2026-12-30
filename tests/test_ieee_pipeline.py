import pandas as pd
from src.datasets import build_ieee_dataset


def test_ieee_pipeline_integration():
    df = pd.DataFrame({
        "TransactionID": [101, 102, 103],
        "TransactionDT": [100, 200, 300],
        "TransactionAmt": [10, 20, 30],
        "isFraud": [0, 1, 0],
        "ProductCD": ["W", "W", "H"],
        "card1": [111, 111, 222],
        "addr1": [1, 1, 2],
        "card2": [10, 10, 20],
        "card3": [5, 5, 6],
        "card5": [7, 7, 8],
        "P_emaildomain": ["a.com", "a.com", "b.com"],
        "DeviceInfo": ["A", "A", "B"],
    })

    result = build_ieee_dataset(df)
    X = result["X"]

    assert len(X) == 3
    assert "card1_past_count" in X.columns
    assert "card1_past_average_amount" in X.columns
    assert X["card1_past_count"].tolist() == [0, 1, 0]
    assert result["y"].tolist() == [0, 1, 0]
    assert result["meta"].tolist() == ["W", "W", "H"]
