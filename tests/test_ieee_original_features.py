import numpy as np
import pandas as pd
from src.datasets import build_ieee_dataset, add_ieee_history_features


def test_ieee_original_features_and_missing_entity():
    df = pd.DataFrame({
        "TransactionID": [101, 102, 103],
        "TransactionDT": [100, 200, 300],
        "TransactionAmt": [10, 20, 30],
        "isFraud": [0, 1, 0],
        "ProductCD": ["W", "W", "H"],
        "P_emaildomain": ["a.com", "b.com", None],
        "R_emaildomain": ["a.com", "c.com", "d.com"],
        "card1": [111, 111, 222],
        "DeviceInfo": ["A", "A", "B"],
    })

    result = build_ieee_dataset(df)
    X = result["X"]

    assert "ProductCD" in X.columns
    assert result["meta"].tolist() == ["W", "W", "H"]
    assert X["email_match"].iloc[0] == 1
    assert X["email_match"].iloc[1] == 0
    assert np.isnan(X["email_match"].iloc[2])

    df_missing = df.copy()
    df_missing.loc[2, "card1"] = np.nan
    history = add_ieee_history_features(df_missing)
    assert np.isnan(history.loc[2, "card1_past_count"])
