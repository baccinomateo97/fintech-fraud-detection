import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

# ============================================================
# LOAD REQUIRED COLUMNS
# ============================================================

df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "type",
        "amount",
        "oldbalanceOrg",
        "isFraud"
    ]
)


# ============================================================
# ZERO BALANCE ANALYSIS
# ============================================================

print("\n--- ZERO ORIGIN BALANCES ---")

zero_balance = df["oldbalanceOrg"] == 0

print("Total zero balances:", zero_balance.sum())

print(
    "Percentage:",
    zero_balance.mean() * 100
)

print("\n--- ZERO BALANCE VS FRAUD ---")

print(
    pd.crosstab(
        zero_balance,
        df["isFraud"],
        margins=True
    )
)

# ============================================================
# ZERO BALANCE BY TRANSACTION TYPE
# ============================================================

print("\n--- ZERO BALANCE BY TRANSACTION TYPE ---")

df["origin_balance_zero"] = (
    df["oldbalanceOrg"] == 0
)

zero_by_type = df.groupby(
    ["type", "origin_balance_zero"]
)["isFraud"].agg(
    transactions="count",
    frauds="sum",
    fraud_rate="mean"
)

zero_by_type["fraud_rate_pct"] = (
    zero_by_type["fraud_rate"] * 100
)

print(zero_by_type)

# ============================================================
# AMOUNT VS ORIGIN BALANCE
# ============================================================

print("\n--- AMOUNT VS ORIGIN BALANCE ---")

# Only transactions with positive origin balance
positive_balance = df["oldbalanceOrg"] > 0

df_positive = df.loc[positive_balance].copy()

# Calculate amount / origin balance
df_positive["amount_to_balance"] = (
    df_positive["amount"]
    / df_positive["oldbalanceOrg"]
)

# Identify transactions moving approximately 100% of balance
df_positive["near_full_balance"] = (
    df_positive["amount_to_balance"]
    .between(0.99, 1.01)
)

print("\n--- NEAR FULL BALANCE VS FRAUD ---")

print(
    pd.crosstab(
        df_positive["near_full_balance"],
        df_positive["isFraud"],
        margins=True
    )
)

print("\n--- RATIO STATISTICS BY FRAUD ---")

print(
    df_positive.groupby("isFraud")[
        "amount_to_balance"
    ].describe()
)