import pandas as pd
import joblib

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from config import (
    DATA_PATH,
    VALIDATION_CUTOFF,
    TARGET,
    FEATURES_V2,
    FEATURES_V3
)

from features import create_features


# ============================================================
# 1. LOAD TEMPORAL TEST DATA
# ============================================================

print("\n--- LOADING TEMPORAL TEST DATA ---")

data_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    TARGET
]

df = pd.read_csv(
    DATA_PATH,
    usecols=data_columns
)

test_df = df[
    df["step"] > VALIDATION_CUTOFF
].copy()

print("Transactions:", len(test_df))
print("Frauds:", test_df[TARGET].sum())

print(
    "Fraud rate:",
    test_df[TARGET].mean() * 100
)

print(
    "Steps:",
    test_df["step"].min(),
    "-",
    test_df["step"].max()
)

# ============================================================
# 2. TEMPORAL MODEL EVALUATION
# ============================================================

def evaluate_model(name, model_path, X, y):

    # Load trained model
    model = joblib.load(model_path)

    # Generate fraud scores
    scores = model.predict_proba(X)[:, 1]

    # Binary predictions at threshold 0.50
    predictions = (scores >= 0.50).astype(int)

    # Calculate metrics
    ap = average_precision_score(y, scores)

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    recall = recall_score(y, predictions)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions
    ).ravel()

    fpr = fp / (fp + tn)

    return {
        "model": name,
        "average_precision": ap,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }


# ============================================================
# 3. PREPARE TEST FEATURES
# ============================================================

y_test = test_df[TARGET]

# Random Forest V2
X_test_v2 = test_df[FEATURES_V2]

# Random Forest V3
test_features_v3 = create_features(test_df)

X_test_v3 = test_features_v3[FEATURES_V3]


# ============================================================
# 4. EVALUATE MODELS
# ============================================================

print("\n--- TEMPORAL MODEL COMPARISON ---")

results = []

results.append(
    evaluate_model(
        "Random Forest V2",
        "models/random_forest_v2.joblib",
        X_test_v2,
        y_test
    )
)

results.append(
    evaluate_model(
        "Random Forest V3",
        "models/random_forest_v3.joblib",
        X_test_v3,
        y_test
    )
)

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))