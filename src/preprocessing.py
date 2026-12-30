
import pandas as pd


def clean_column_names(df):
    """Standardize column names."""
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    return df


def check_missing_values(df):
    """Return missing-value counts for each column."""
    return df.isnull().sum()


def remove_duplicates(df):
    """Remove duplicate rows."""
    return df.drop_duplicates().copy()


def prepare_data(df):
    """Run basic preprocessing steps."""
    df = clean_column_names(df)
    df = remove_duplicates(df)

    return df
