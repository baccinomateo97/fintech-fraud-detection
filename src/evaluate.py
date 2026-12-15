import pandas as pd
import joblib

from features import create_features

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    average_precision_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

MODEL_PATH = "models/logistic_balanced_v2.joblib"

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

X_val = validation_df[features]
y_val = validation_df[target]

print("Validation transactions:", len(X_val))
print("Validation frauds:", y_val.sum())


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

print("\nModel loaded successfully.")


# ============================================================
# 4. GENERATE PREDICTIONS
# ============================================================

y_pred = model.predict(X_val)


# ============================================================
# 5. EVALUATE MODEL
# ============================================================

print("\n--- VALIDATION RESULTS (THRESHOLD 0.50) ---")

print("Accuracy:", accuracy_score(y_val, y_pred))

print(
    "Precision:",
    precision_score(y_val, y_pred, zero_division=0)
)

print("Recall:", recall_score(y_val, y_pred))


# ============================================================
# 6. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_val, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\n--- CONFUSION MATRIX ---")

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# ============================================================
# 7. THRESHOLD TUNING
# ============================================================

print("\n--- THRESHOLD COMPARISON ---")

# Fraud scores for all validation transactions
fraud_scores = model.predict_proba(X_val)[:, 1]

# Thresholds to evaluate
thresholds = [0.10, 0.30, 0.50, 0.70, 0.90]

results = []

for threshold in thresholds:

    # Convert fraud scores into binary predictions
    y_pred_threshold = (
        fraud_scores >= threshold
    ).astype(int)

    # Calculate metrics
    precision = precision_score(
        y_val,
        y_pred_threshold,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred_threshold
    )

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred_threshold
    ).ravel()

    # False Positive Rate
    fpr = fp / (fp + tn)

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "false_positives": fp,
        "false_negatives": fn,
        "false_positive_rate": fpr,
        "true_positives": tp
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# ============================================================
# 8. AVERAGE PRECISION
# ============================================================

print("\n--- AVERAGE PRECISION ---")

ap = average_precision_score(
    y_val,
    fraud_scores
)

print("Average Precision:", ap)

print(
    "Fraud prevalence:",
    y_val.mean()
)

# ============================================================
# 9. RANDOM FOREST V1 EVALUATION
# ============================================================

print("\n--- RANDOM FOREST V1 ---")

# Load trained Random Forest
rf_model = joblib.load(
    "models/random_forest_v1.joblib"
)

# Predict fraud scores on the same validation dataset
rf_scores = rf_model.predict_proba(X_val)[:, 1]

# Calculate Average Precision
rf_ap = average_precision_score(
    y_val,
    rf_scores
)

# Logistic Regression Average Precision
logistic_ap = average_precision_score(
    y_val,
    fraud_scores
)

print("\n--- MODEL COMPARISON ---")

print("Logistic Regression AP:", logistic_ap)
print("Random Forest AP:", rf_ap)

print("\nDifference:", rf_ap - logistic_ap)

# ============================================================
# 10. RANDOM FOREST V1 - CLASSIFICATION METRICS
# ============================================================

print("\n--- RANDOM FOREST V1: THRESHOLD 0.50 ---")

# Binary predictions
rf_pred = rf_model.predict(X_val)

# Metrics
rf_accuracy = accuracy_score(
    y_val,
    rf_pred
)

rf_precision = precision_score(
    y_val,
    rf_pred,
    zero_division=0
)

rf_recall = recall_score(
    y_val,
    rf_pred
)

# Confusion matrix
rf_cm = confusion_matrix(
    y_val,
    rf_pred
)

rf_tn, rf_fp, rf_fn, rf_tp = rf_cm.ravel()

# False Positive Rate
rf_fpr = rf_fp / (rf_fp + rf_tn)

print("Accuracy:", rf_accuracy)
print("Precision:", rf_precision)
print("Recall:", rf_recall)

print("\nConfusion Matrix:")
print("True Negatives:", rf_tn)
print("False Positives:", rf_fp)
print("False Negatives:", rf_fn)
print("True Positives:", rf_tp)

print("\nFalse Positive Rate:", rf_fpr)

# ============================================================
# 11. RANDOM FOREST THRESHOLD COMPARISON
# ============================================================

print("\n--- RANDOM FOREST THRESHOLD COMPARISON ---")

rf_thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

rf_results = []

for threshold in rf_thresholds:

    rf_pred_threshold = (
        rf_scores >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        rf_pred_threshold,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        rf_pred_threshold
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        rf_pred_threshold
    ).ravel()

    fpr = fp / (fp + tn)

    rf_results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    })

rf_results_df = pd.DataFrame(rf_results)

print(rf_results_df.to_string(index=False))

# ============================================================
# 12. RANDOM FOREST V1 VS V2
# ============================================================

print("\n--- RANDOM FOREST V1 VS V2 ---")

# Load Random Forest V2
rf_v2_model = joblib.load(
    "models/random_forest_v2.joblib"
)

# V2 uses only four features (without step)
features_v2 = [
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

X_val_v2 = X_val[features_v2]

# Get fraud scores
rf_v2_scores = rf_v2_model.predict_proba(X_val_v2)[:, 1]

# Calculate Average Precision
rf_v2_ap = average_precision_score(
    y_val,
    rf_v2_scores
)

# Binary predictions at threshold 0.50
rf_v2_pred = (
    rf_v2_scores >= 0.50
).astype(int)

# Classification metrics
rf_v2_precision = precision_score(
    y_val,
    rf_v2_pred,
    zero_division=0
)

rf_v2_recall = recall_score(
    y_val,
    rf_v2_pred
)

# Confusion matrix
rf_v2_tn, rf_v2_fp, rf_v2_fn, rf_v2_tp = confusion_matrix(
    y_val,
    rf_v2_pred
).ravel()

rf_v2_fpr = rf_v2_fp / (rf_v2_fp + rf_v2_tn)


# ============================================================
# 13. MODEL COMPARISON
# ============================================================

comparison_df = pd.DataFrame([
    {
        "model": "Random Forest V1",
        "features": 5,
        "average_precision": rf_ap,
        "precision": rf_precision,
        "recall": rf_recall,
        "false_positive_rate": rf_fpr,
        "false_positives": rf_fp,
        "true_positives": rf_tp
    },
    {
        "model": "Random Forest V2",
        "features": 4,
        "average_precision": rf_v2_ap,
        "precision": rf_v2_precision,
        "recall": rf_v2_recall,
        "false_positive_rate": rf_v2_fpr,
        "false_positives": rf_v2_fp,
        "true_positives": rf_v2_tp
    }
])

print(comparison_df.to_string(index=False))

# ============================================================
# 14. RANDOM FOREST V3 - FEATURE ENGINEERING
# ============================================================

print("\n--- RANDOM FOREST V3 ---")

X_val_v3 = create_features(X_val)

# Select the same features used during training
features_v3 = [
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "origin_balance_zero",
    "amount_to_origin_balance"
]

X_val_v3 = X_val_v3[features_v3]

print("\n--- FEATURE CONSISTENCY CHECK ---")

print("Expected features:")
print(features_v3)

print("\nActual features:")
print(X_val_v3.columns.tolist())

assert X_val_v3.columns.tolist() == features_v3

print("\nFeature consistency check passed!")


# ============================================================
# 15. LOAD AND EVALUATE V3
# ============================================================

rf_v3_model = joblib.load(
    "models/random_forest_v3.joblib"
)

rf_v3_scores = rf_v3_model.predict_proba(X_val_v3)[:, 1]

rf_v3_ap = average_precision_score(
    y_val,
    rf_v3_scores
)

rf_v3_pred = (
    rf_v3_scores >= 0.50
).astype(int)

rf_v3_precision = precision_score(
    y_val,
    rf_v3_pred,
    zero_division=0
)

rf_v3_recall = recall_score(
    y_val,
    rf_v3_pred
)

rf_v3_tn, rf_v3_fp, rf_v3_fn, rf_v3_tp = confusion_matrix(
    y_val,
    rf_v3_pred
).ravel()

rf_v3_fpr = rf_v3_fp / (rf_v3_fp + rf_v3_tn)


# ============================================================
# 16. RANDOM FOREST V2 VS V3
# ============================================================

comparison_v3 = pd.DataFrame([
    {
        "model": "Random Forest V2",
        "average_precision": rf_v2_ap,
        "precision": rf_v2_precision,
        "recall": rf_v2_recall,
        "false_positive_rate": rf_v2_fpr,
        "false_positives": rf_v2_fp,
        "true_positives": rf_v2_tp
    },
    {
        "model": "Random Forest V3",
        "average_precision": rf_v3_ap,
        "precision": rf_v3_precision,
        "recall": rf_v3_recall,
        "false_positive_rate": rf_v3_fpr,
        "false_positives": rf_v3_fp,
        "true_positives": rf_v3_tp
    }
])

print("\n--- RANDOM FOREST V2 VS V3 ---")
print(comparison_v3.to_string(index=False))

# ============================================================
# 17. RANDOM FOREST V3 - SLICE-BASED EVALUATION
# ============================================================

print("\n--- FRAUD DETECTION BY SUBGROUP ---")

# Create a DataFrame with validation results
slice_df = X_val_v3.copy()

slice_df["isFraud"] = y_val
slice_df["prediction"] = rf_v3_pred

# Keep only actual fraud cases
fraud_cases = slice_df[
    slice_df["isFraud"] == 1
].copy()

# Define fraud subgroups
fraud_cases["subgroup"] = "Other"

positive_balance = fraud_cases["oldbalanceOrg"] > 0

near_full_balance = fraud_cases[
    "amount_to_origin_balance"
].between(0.99, 1.01)

fraud_cases.loc[
    positive_balance & near_full_balance,
    "subgroup"
] = "Near full balance"

fraud_cases.loc[
    positive_balance & ~near_full_balance,
    "subgroup"
] = "Other positive balance"

fraud_cases.loc[
    fraud_cases["oldbalanceOrg"] == 0,
    "subgroup"
] = "Zero origin balance"

# Calculate detection rate by subgroup
subgroup_results = fraud_cases.groupby(
    "subgroup"
)["prediction"].agg(
    total_frauds="count",
    detected_frauds="sum"
)

subgroup_results["missed_frauds"] = (
    subgroup_results["total_frauds"]
    - subgroup_results["detected_frauds"]
)

subgroup_results["recall"] = (
    subgroup_results["detected_frauds"]
    / subgroup_results["total_frauds"]
)

print(subgroup_results)

# ============================================================
# 18. RISK SCORE DISTRIBUTION
# ============================================================

print("\n--- RISK SCORE DISTRIBUTION ---")

score_df = pd.DataFrame({
    "fraud_score": rf_v3_scores,
    "isFraud": y_val.to_numpy()
})

print("\n--- SCORE STATISTICS ---")

print(
    score_df.groupby("isFraud")[
        "fraud_score"
    ].describe()
)

print("\n--- SCORE THRESHOLDS ---")

thresholds = [0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99]

for threshold in thresholds:

    flagged = score_df[
        score_df["fraud_score"] >= threshold
    ]

    print(
        f"Threshold: {threshold:.2f} | "
        f"Transactions: {len(flagged)} | "
        f"Percentage: {len(flagged) / len(score_df) * 100:.4f}%"
    )

# ============================================================
# 19. RISK ENGINE V1 - DECISION SIMULATION
# ============================================================

print("\n--- RISK ENGINE V1 ---")

# Experimental thresholds
REVIEW_THRESHOLD = 0.50
BLOCK_THRESHOLD = 0.90

# Assign decisions based on fraud score
score_df["decision"] = "APPROVE"

score_df.loc[
    score_df["fraud_score"] >= REVIEW_THRESHOLD,
    "decision"
] = "REVIEW"

score_df.loc[
    score_df["fraud_score"] >= BLOCK_THRESHOLD,
    "decision"
] = "BLOCK"

# Count transactions by decision
print("\n--- DECISION DISTRIBUTION ---")

print(
    score_df["decision"].value_counts()
)

# Compare decisions with actual fraud labels
print("\n--- DECISION VS ACTUAL FRAUD ---")

print(
    pd.crosstab(
        score_df["decision"],
        score_df["isFraud"],
        margins=True
    )
)