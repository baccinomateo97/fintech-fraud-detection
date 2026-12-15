import pandas as pd
import numpy as np


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(df):
    """
    Create financial features used by Random Forest V3.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing transaction information.

    Returns
    -------
    pandas.DataFrame
        Copy of the original DataFrame with engineered features.
    """

    df = df.copy()

    # Zero origin balance indicator
    df["origin_balance_zero"] = (
        df["oldbalanceOrg"] == 0
    ).astype(int)

    # Amount relative to origin balance
    df["amount_to_origin_balance"] = 0.0

    positive_balance = df["oldbalanceOrg"] > 0

    df.loc[
        positive_balance,
        "amount_to_origin_balance"
    ] = (
        df.loc[positive_balance, "amount"]
        / df.loc[positive_balance, "oldbalanceOrg"]
    )

    return df