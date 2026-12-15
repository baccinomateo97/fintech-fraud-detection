import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
]


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(
    DATA_PATH,
    usecols=columns
)


# ============================================================
# 3. SELECT FRAUD WITH POSITIVE ORIGIN BALANCE
# ============================================================

fraud_df = df[
    (df["isFraud"] == 1)
    & (df["oldbalanceOrg"] > 0)
].copy()


# ============================================================
# 4. CALCULATE BALANCE RATIO
# ============================================================

fraud_df["amount_to_balance"] = (
    fraud_df["amount"]
    / fraud_df["oldbalanceOrg"]
)


# ============================================================
# 5. SELECT FRAUD EXCEPTIONS
# ============================================================

fraud_exceptions = fraud_df[
    ~fraud_df["amount_to_balance"].between(
        0.99,
        1.01
    )
].copy()

print("\n--- FRAUD EXCEPTIONS ---")

print("Total fraud with positive balance:", len(fraud_df))

print("Fraud outside ratio 0.99-1.01:", len(fraud_exceptions))


# ============================================================
# 6. FRAUD EXCEPTIONS BY TYPE
# ============================================================

print("\n--- FRAUD EXCEPTIONS BY TYPE ---")

print(
    fraud_exceptions["type"].value_counts()
)


# ============================================================
# 7. AMOUNT STATISTICS
# ============================================================

print("\n--- AMOUNT STATISTICS ---")

print(
    fraud_exceptions["amount"].describe()
)


# ============================================================
# 8. RATIO STATISTICS
# ============================================================

print("\n--- RATIO STATISTICS ---")

print(
    fraud_exceptions["amount_to_balance"].describe()
)


# ============================================================
# 9. TEMPORAL DISTRIBUTION
# ============================================================

print("\n--- TEMPORAL DISTRIBUTION ---")

print(
    fraud_exceptions["step"].describe()
)

# ============================================================
# 10. AMOUNT CAP ANALYSIS
# ============================================================

print("\n--- AMOUNT = 10 MILLION VS FRAUD ---")

amount_cap = df["amount"] == 10_000_000

print(
    pd.crosstab(
        amount_cap,
        df["isFraud"],
        margins=True
    )
)

print("\n--- EXCEPTION FRAUDS AT 10 MILLION ---")

print(
    fraud_exceptions["amount"]
    .eq(10_000_000)
    .value_counts()
)
