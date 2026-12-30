import pandas as pd
from src.datasets import prepare_ieee_data


def test_prepare_ieee_data_chronological_and_max_rows():
    transactions = pd.DataFrame({
        "TransactionID": [103, 101, 102],
        "TransactionDT": [300, 100, 200],
        "TransactionAmt": [300, 100, 200],
        "isFraud": [1, 0, 0],
    })
    identity = pd.DataFrame({
        "TransactionID": [101, 102, 103],
        "DeviceInfo": ["Device A", "Device B", "Device C"],
    })

    df = prepare_ieee_data(transactions, identity, max_rows=2)

    assert len(df) == 2
    assert df["TransactionDT"].tolist() == [100, 200]
    assert df["TransactionID"].tolist() == [101, 102]
    assert df["DeviceInfo"].tolist() == ["Device A", "Device B"]
