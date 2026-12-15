import pandas as pd
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

MODEL_PATH = "models/random_forest_v1.joblib"

RANDOM_STATE = 42

features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

target = "isFraud"


# ============================================================
# 2. LOAD VALIDATION DATA
# ============================================================

print("\n--- LOADING VALIDATION DATA ---")

df = pd.read_csv(
    DATA_PATH,
    usecols=features + [target]
)

validation_df = df[
    (df["step"] > 284)
    & (df["step"] <= 355)
]


# ============================================================
# 3. CREATE DIAGNOSTIC SAMPLE
# ============================================================

fraud_df = validation_df[
    validation_df["isFraud"] == 1
]

legitimate_df = validation_df[
    validation_df["isFraud"] == 0
]

legitimate_sample = legitimate_df.sample(
    n=50000,
    random_state=RANDOM_STATE
)

sample_df = pd.concat(
    [fraud_df, legitimate_sample]
).sample(
    frac=1,
    random_state=RANDOM_STATE
)

X_sample = sample_df[features]
y_sample = sample_df[target]

print("\n--- DIAGNOSTIC SAMPLE ---")

print("Transactions:", len(sample_df))
print("Frauds:", y_sample.sum())
print("Fraud rate:", y_sample.mean() * 100)


# ============================================================
# 4. LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)


# ============================================================
# 5. BASELINE PERFORMANCE
# ============================================================

scores = model.predict_proba(X_sample)[:, 1]

baseline_ap = average_precision_score(
    y_sample,
    scores
)

print("\n--- BASELINE AP (DIAGNOSTIC SAMPLE) ---")

print("Average Precision:", baseline_ap)


# ============================================================
# 6. PERMUTATION IMPORTANCE
# ============================================================

print("\n--- CALCULATING PERMUTATION IMPORTANCE ---")

result = permutation_importance(
    model,
    X_sample,
    y_sample,
    scoring="average_precision",
    n_repeats=3,
    random_state=RANDOM_STATE,
    n_jobs=1
)


# ============================================================
# 7. RESULTS
# ============================================================

importance_df = pd.DataFrame({
    "feature": X_sample.columns,
    "importance_mean": result.importances_mean,
    "importance_std": result.importances_std
})

importance_df = importance_df.sort_values(
    by="importance_mean",
    ascending=False
)

print("\n--- PERMUTATION IMPORTANCE RESULTS ---")

print(importance_df.to_string(index=False))