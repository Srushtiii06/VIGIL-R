import pandas as pd
from src.datasets import add_ieee_history_features


def test_add_ieee_history_features_causal():
    df = pd.DataFrame({
        "TransactionDT": [100, 200, 300, 400],
        "TransactionAmt": [10, 20, 30, 40],
        "card1": [111, 111, 222, 111],
        "addr1": [1, 1, 2, 1],
        "card2": [10, 10, 20, 10],
        "card3": [5, 5, 6, 5],
        "card5": [7, 7, 8, 7],
        "P_emaildomain": ["a.com", "a.com", "b.com", "a.com"],
        "DeviceInfo": ["A", "A", "B", "A"],
    })

    result = add_ieee_history_features(df)

    assert result.loc[0, "card1_past_count"] == 0
    assert result.loc[1, "card1_past_count"] == 1
    assert result.loc[3, "card1_past_count"] == 2
    assert result.loc[3, "card1_past_average_amount"] == 15
    assert abs(result.loc[3, "card1_amount_ratio"] - (40 / 15)) < 1e-5
