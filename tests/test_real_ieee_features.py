from pathlib import Path
import numpy as np
from src.datasets import load_ieee_data, build_ieee_dataset

ROOT = Path(__file__).resolve().parent.parent


def test_real_ieee_features():
    transactions_path = ROOT / "data" / "raw" / "ieee" / "train_transaction.csv"
    identity_path = ROOT / "data" / "raw" / "ieee" / "train_identity.csv"

    df = load_ieee_data(transactions_path, identity_path, max_rows=5000)
    result = build_ieee_dataset(df)

    X = result["X"]
    y = result["y"]

    assert len(X) == len(y) == 5000
    assert len(result["t"]) == 5000
    assert len(result["amount"]) == 5000
    assert len(result["interval"]) == 5000

    history_columns = [col for col in X.columns if "past_count" in col]
    assert len(history_columns) > 0
    assert not np.isinf(X.select_dtypes(include="number").to_numpy()).any()
