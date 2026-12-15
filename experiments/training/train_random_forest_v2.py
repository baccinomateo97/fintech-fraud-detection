import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

MODEL_PATH = "models/random_forest_v2.joblib"

TRAIN_CUTOFF = 284
RANDOM_STATE = 42
N_LEGITIMATE = 100000

# Columns needed to load and filter the dataset
data_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

# Features used by Random Forest V2
features = [
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

target = "isFraud"


# ============================================================
# 2. LOAD TRAIN DATA
# ============================================================

print("\n--- LOADING TRAIN DATA ---")

df = pd.read_csv(
    DATA_PATH,
    usecols=data_columns + [target]
)


train_df = df[df["step"] <= TRAIN_CUTOFF]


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
            RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=10,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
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