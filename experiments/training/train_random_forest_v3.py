import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from features import create_features

from config import (
    DATA_PATH,
    TRAIN_CUTOFF,
    RANDOM_STATE,
    N_LEGITIMATE,
    TARGET,
    FEATURES_V3,
    RF_CONFIG
)


# ============================================================
# 1. CONFIGURATION
# ============================================================


MODEL_PATH = "models/random_forest_v3.joblib"


# Columns needed to load and filter the dataset
data_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

# Features used by Random Forest V2
features = FEATURES_V3
target = TARGET


# ============================================================
# 2. LOAD TRAIN DATA
# ============================================================

print("\n--- LOADING TRAIN DATA ---")

df = pd.read_csv(
    DATA_PATH,
    usecols=data_columns + [target]
)

# ============================================================
# FEATURE ENGINEERING
# ============================================================

df = create_features(df)

# ============================================================
# TEMPORAL TRAIN SPLIT
# ============================================================

train_df = df[
    df["step"] <= TRAIN_CUTOFF
].copy()


# ============================================================
# 3. UNDERSAMPLING
# ============================================================

fraud_df = train_df[
    train_df["isFraud"] == 1
]

legitimate_df = train_df[
    train_df["isFraud"] == 0
]

legitimate_sample = legitimate_df.sample(
    n=N_LEGITIMATE,
    random_state=RANDOM_STATE
)

sampled_train = pd.concat(
    [fraud_df, legitimate_sample]
).sample(
    frac=1,
    random_state=RANDOM_STATE
)

X_train = sampled_train[features]
y_train = sampled_train[target]

print("\n--- TRAIN SAMPLE ---")
print("Transactions:", len(X_train))
print("Frauds:", y_train.sum())
print("Fraud rate:", y_train.mean() * 100)


# ============================================================
# 4. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["type"]
        )
    ],
    remainder="passthrough"
)


# ============================================================
# 5. RANDOM FOREST MODEL
# ============================================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(**RF_CONFIG)
        )
    ]
)


# ============================================================
# 6. TRAIN MODEL
# ============================================================

print("\n--- TRAINING RANDOM FOREST ---")

model.fit(X_train, y_train)

print("Training completed.")


# ============================================================
# 7. SAVE MODEL
# ============================================================

joblib.dump(model, MODEL_PATH)

print("\n--- MODEL SAVED ---")
print(MODEL_PATH)