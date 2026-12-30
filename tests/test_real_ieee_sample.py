from pathlib import Path
from src.datasets import load_ieee_data

ROOT = Path(__file__).resolve().parent.parent


def test_real_ieee_sample():
    transactions_path = ROOT / "data" / "raw" / "ieee" / "train_transaction.csv"
    identity_path = ROOT / "data" / "raw" / "ieee" / "train_identity.csv"

    df = load_ieee_data(transactions_path, identity_path, max_rows=5000)

    required_columns = [
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "isFraud",
        "DeviceInfo",
    ]
    for column in required_columns:
        assert column in df.columns, f"Missing column: {column}"

    assert df["TransactionDT"].is_monotonic_increasing
    assert len(df) == 5000
    assert df["TransactionID"].is_unique
