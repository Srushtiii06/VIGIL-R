import pandas as pd
import numpy as np
from src.features import causal_group_feats


def prepare_ieee_data(transactions, identity=None, max_rows=None):
    """
    Prepare IEEE-CIS transaction data.

    Steps:
    1. Merge identity information.
    2. Sort transactions chronologically.
    3. Optionally select the earliest rows.
    """

    df = transactions.copy()

    # Merge identity information using TransactionID.
    if identity is not None:
        df = df.merge(
            identity,
            on="TransactionID",
            how="left",
            validate="one_to_one"
        )

    # Sort chronologically before selecting rows.
    df = df.sort_values(
        "TransactionDT",
        kind="stable"
    ).reset_index(drop=True)

    # Select the earliest rows if a limit is specified.
    if max_rows is not None:
        df = df.head(max_rows).copy()

    return df




def load_ieee_data(
    transaction_path,
    identity_path=None,
    max_rows=None
):
    """
    Load the complete IEEE-CIS dataset,
    merge identity data, sort chronologically,
    and optionally select the earliest rows.
    """

    # Read the complete transaction dataset, downcasting float64 predictors to float32 to save RAM.
    transactions = pd.read_csv(transaction_path)
    for col in transactions.columns:
        if col not in ("TransactionDT", "TransactionAmt") and transactions[col].dtype == "float64":
            transactions[col] = transactions[col].astype("float32")

    identity = None

    if identity_path is not None:
        identity = pd.read_csv(identity_path)
        for col in identity.columns:
            if identity[col].dtype == "float64":
                identity[col] = identity[col].astype("float32")

    # Merge, sort, and select earliest rows.
    return prepare_ieee_data(
        transactions,
        identity,
        max_rows=max_rows
        )

def build_ieee_dataset(df):
    """
    Separate IEEE-CIS data into features,
    labels, time, amount and metadata.
    """

    df = df.copy()
        
    # Add causal transaction-history features.
    df = add_ieee_history_features(df)

    # Extract target and transaction information
    y = df["isFraud"].to_numpy()
    t = df["TransactionDT"].to_numpy()
    amount = df["TransactionAmt"].to_numpy()

    # Create time-based features
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["day_of_week"] = (df["TransactionDT"] // 86400) % 7

    # Create amount-based features
    df["amt_log"] = np.log1p(df["TransactionAmt"])
    df["amt_fraction"] = df["TransactionAmt"] % 1

    # Store ProductCD separately as metadata.
    meta = df["ProductCD"].copy()

    # Compare purchaser and recipient email domains.
    if {"P_emaildomain", "R_emaildomain"} <= set(df.columns):

        email_match = (
            df["P_emaildomain"] == df["R_emaildomain"]
        ).to_numpy(dtype="float32")

        missing_email = df[
            ["P_emaildomain", "R_emaildomain"]
        ].isna().any(axis=1).to_numpy()

        email_match[missing_email] = np.nan

        df["email_match"] = email_match

    # Keep ProductCD in X, as in the original notebook.
    X = df.drop(
        columns=[
            "TransactionID",
            "TransactionDT",
            "isFraud"
        ]
    )

    # Create daily time intervals
    interval = t // 86400

    return {
        "X": X,
        "y": y,
        "t": t,
        "amount": amount,
        "interval": interval,
        "meta": meta
    }
def add_ieee_history_features(df):
    """
    Add past-only transaction history features
    for selected IEEE-CIS entities.
    """

    df = df.copy()

    # Entity groups used by VIGIL-R
    groups = {
        "card1": ["card1"],
        "card1_addr1": ["card1", "addr1"],
        "card_details": ["card1", "card2", "card3", "card5"],
        "card_email_address": [
            "card1", "card2", "card3", "card5",
            "addr1", "P_emaildomain"
        ],
        "device": ["DeviceInfo"]
    }

    time_values = df["TransactionDT"].to_numpy()
    amount_values = df["TransactionAmt"].to_numpy()

    feature_names = [
        "past_count",
        "time_since_previous",
        "past_average_amount",
        "amount_ratio"
    ]

    for group_name, columns in groups.items():

        # Skip a group if its required columns are unavailable.
        if not all(column in df.columns for column in columns):
            continue

        # Give each unique entity combination a numeric code.
        entity_values = (
            df[columns]
            .astype("object")
            .fillna("__MISSING__")
        )

        codes, _ = pd.factorize(
            pd.MultiIndex.from_frame(entity_values),
            sort=False
        )

        # Calculate history using previous transactions only.
        history = causal_group_feats(
            codes,
            time_values,
            amount_values,
            valid=df[columns[0]].notna().to_numpy()
        )

        # Add the four history features.
        for i, feature_name in enumerate(feature_names):
            df[f"{group_name}_{feature_name}"] = history[i]

    return df


def load_paysim_data(path, max_rows=None):
    """Load PaySim data and sort transactions by time."""
    df = pd.read_csv(path, nrows=max_rows)

    required = [
        "step", "type", "amount",
        "nameOrig", "nameDest", "isFraud"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.sort_values("step", kind="stable").reset_index(drop=True)

    return df


def build_paysim_dataset(df):
    """Create PaySim features, labels, and time metadata."""
    data = df.copy()

    # Create causal transaction-history features
    for entity in ["nameOrig", "nameDest"]:
        codes, _ = pd.factorize(data[entity], sort=False)

        history = causal_group_feats(
            codes=codes,
            t=data["step"].to_numpy(),
            amt=data["amount"].to_numpy(),
            valid=data[entity].notna().to_numpy()
        )

        data[f"{entity}_past_count"] = history[0]
        data[f"{entity}_time_since_previous"] = history[1]
        data[f"{entity}_past_mean_amount"] = history[2]
        data[f"{entity}_amount_ratio"] = history[3]

    # Convert amount into a log feature
    data["amount_log"] = np.log1p(data["amount"].clip(lower=0))

    # Time information
    y = data["isFraud"].astype(int)
    t = data["step"].to_numpy() * 3600
    amount = data["amount"].to_numpy()
    interval = data["step"].to_numpy()

    # Exclude identifiers, target, and balance-related columns
    drop_columns = [
        "isFraud",
        "isFlaggedFraud",
        "step",
        "amount",
        "nameOrig",
        "nameDest",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    X = data.drop(
        columns=[c for c in drop_columns if c in data.columns]
    )

    return X, y, t, amount, interval

def load_ulb_data(path, max_rows=None):
    """Load ULB credit card data and sort by transaction time."""
    df = pd.read_csv(path, nrows=max_rows)

    required = ["Time", "Amount", "Class"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.sort_values("Time", kind="stable").reset_index(drop=True)

    return df


def build_ulb_dataset(df):
    """Separate ULB features, labels, and time metadata."""
    data = df.copy()

    y = data["Class"].astype(int)
    t = data["Time"].to_numpy()
    amount = data["Amount"].to_numpy()

    # Keep V1-V28 and transaction amount as model features
    X = data.drop(columns=["Class", "Time"])

    # Create hourly time intervals for drift monitoring and top-K review (ULB spans ~2 days)
    interval = (data["Time"] // 3600).to_numpy()

    return X, y, t, amount, interval
