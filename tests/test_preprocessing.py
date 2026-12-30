import pandas as pd
from src.preprocessing import (
    clean_column_names,
    check_missing_values,
    remove_duplicates,
    prepare_data,
)


def test_preprocessing_clean_dedup_missing():
    df = pd.DataFrame({
        " Transaction Amount ": [100, 200, 200],
        "Fraud ": [0, 1, 1],
    })

    cleaned = prepare_data(df)
    assert cleaned.columns.tolist() == ["transaction_amount", "fraud"]
    assert len(cleaned) == 2
    assert check_missing_values(cleaned).sum() == 0

    deduped = remove_duplicates(clean_column_names(df))
    assert len(deduped) == 2
