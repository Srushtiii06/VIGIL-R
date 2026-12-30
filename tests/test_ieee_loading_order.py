import pandas as pd
from src.datasets import prepare_ieee_data


def test_ieee_loading_order():
    transactions = pd.DataFrame({
        "TransactionID": [3, 1, 2, 4],
        "TransactionDT": [300, 100, 200, 400],
        "TransactionAmt": [30, 10, 20, 40],
    })
    identity = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "DeviceInfo": ["A", "B", "C", "D"],
    })

    result = prepare_ieee_data(transactions, identity, max_rows=2)

    assert result["TransactionDT"].tolist() == [100, 200]
    assert result["TransactionID"].tolist() == [1, 2]
    assert result["DeviceInfo"].tolist() == ["A", "B"]
