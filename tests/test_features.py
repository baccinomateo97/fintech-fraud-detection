import pandas as pd

from src.features import create_features



# ============================================================
# TEST DATA
# ============================================================

transactions = pd.DataFrame({
    "amount": [100, 950, 500, 2000],
    "oldbalanceOrg": [1000, 1000, 0, 2000]
})


# ============================================================
# APPLY FEATURE ENGINEERING
# ============================================================

result = create_features(transactions)


# ============================================================
# VALIDATE RESULTS
# ============================================================

print("\n--- ORIGINAL DATA ---")
print(transactions)

print("\n--- ENGINEERED FEATURES ---")
print(result)

print("\n--- VALIDATION ---")

assert result["origin_balance_zero"].tolist() == [
    0, 0, 1, 0
]

assert result["amount_to_origin_balance"].tolist() == [
    0.1, 0.95, 0.0, 1.0
]

assert "origin_balance_zero" not in transactions.columns

assert "amount_to_origin_balance" not in transactions.columns

print("All feature engineering tests passed!")