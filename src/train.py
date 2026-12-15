import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

MODEL_PATH = "models/logistic_balanced_v2.joblib"

TRAIN_CUTOFF = 284

features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

target = "isFraud"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n--- LOADING DATA ---")

df = pd.read_csv(
    DATA_PATH,
    usecols=features + [target]
)

print("Dataset loaded:", df.shape)


# ============================================================
# 3. SELECT TRAIN PERIOD
# ============================================================

train_df = df[df["step"] <= TRAIN_CUTOFF]

X_train = train_df[features]
y_train = train_df[target]

print("\n--- TRAIN DATA ---")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("Frauds:", y_train.sum())


# ============================================================
# 4. PREPROCESSING
# ============================================================

categorical_features = ["type"]

numeric_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            StandardScaler(),
            numeric_features
        )
    ]
)


# ============================================================
# 5. MODEL PIPELINE
# ============================================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ]
)


# ============================================================
# 6. TRAIN MODEL
# ============================================================

print("\n--- TRAINING MODEL ---")

model.fit(X_train, y_train)

print("Training completed.")


# ============================================================
# 7. SAVE MODEL
# ============================================================

joblib.dump(model, MODEL_PATH)

print("\n--- MODEL SAVED ---")
print(MODEL_PATH)