import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from src.config import DATA_PATH, FEATURES_V3, TARGET
from src.features import create_features


# ============================================================
# 1. LOAD VALIDATION DATA
# ============================================================

df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        TARGET
    ]
)

validation_df = df[
    (df["step"] > 284)
    & (df["step"] <= 355)
].copy()

validation_df = create_features(validation_df)

X_val = validation_df[FEATURES_V3]
y_val = validation_df[TARGET]


# ============================================================
# 2. LOAD MODELS
# ============================================================

original_model = joblib.load(
    "models/random_forest_v3.joblib"
)

reproduced_model = joblib.load(
    "models/rf_v3_reproduced.joblib"
)


# ============================================================
# 3. COMPARE PREDICTIONS
# ============================================================

original_scores = original_model.predict_proba(X_val)[:, 1]

reproduced_scores = reproduced_model.predict_proba(X_val)[:, 1]

print("\n--- REPRODUCIBILITY CHECK ---")

print(
    "Scores identical:",
    np.array_equal(original_scores, reproduced_scores)
)

print(
    "Maximum score difference:",
    np.max(np.abs(original_scores - reproduced_scores))
)


# ============================================================
# 4. COMPARE METRICS
# ============================================================

def evaluate(scores):

    predictions = (scores >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions
    ).ravel()

    return {
        "average_precision": average_precision_score(
            y_val,
            scores
        ),
        "precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_val,
            predictions
        ),
        "false_positives": fp,
        "false_negatives": fn
    }


results = pd.DataFrame([
    {
        "model": "Original V3",
        **evaluate(original_scores)
    },
    {
        "model": "Reproduced V3",
        **evaluate(reproduced_scores)
    }
])

print("\n--- MODEL COMPARISON ---")

print(results.to_string(index=False))
