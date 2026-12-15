import argparse
from pathlib import Path

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from config import (
    DATA_PATH,
    TRAIN_CUTOFF,
    RANDOM_STATE,
    N_LEGITIMATE,
    TARGET,
    FEATURES_V1,
    FEATURES_V2,
    FEATURES_V3,
    RF_CONFIG
)

from features import create_features


# ============================================================
# 1. MODEL VERSIONS
# ============================================================

FEATURE_SETS = {
    "v1": FEATURES_V1,
    "v2": FEATURES_V2,
    "v3": FEATURES_V3
}


# ============================================================
# 2. TRAINING FUNCTION
# ============================================================

def train_model(version, output=None):

    features = FEATURE_SETS[version]

    print("\n--- SELECTED CONFIGURATION ---")
    print("Version:", version)
    print("Features:", features)
    print("Random Forest parameters:", RF_CONFIG)

    # Default path or custom output path
    model_path = Path(
        output if output else f"models/random_forest_{version}.joblib"
    )

    # Prevent overwriting existing models
    if model_path.exists():
        print(f"Model already exists: {model_path}")
        print("Training cancelled to avoid overwriting.")
        return

    # ========================================================
    # LOAD DATA
    # ========================================================

    print("\n--- LOADING DATA ---")

    data_columns = list(set(FEATURES_V1 + [TARGET]))

    df = pd.read_csv(
        DATA_PATH,
        usecols=data_columns
    )

    # ========================================================
    # TEMPORAL SPLIT
    # ========================================================

    train_df = df[
        df["step"] <= TRAIN_CUTOFF
    ].copy()

    # ========================================================
    # FEATURE ENGINEERING
    # ========================================================

    if version == "v3":
        train_df = create_features(train_df)

    # ========================================================
    # UNDERSAMPLING
    # ========================================================

    fraud_df = train_df[
        train_df[TARGET] == 1
    ]

    legitimate_df = train_df[
        train_df[TARGET] == 0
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
    y_train = sampled_train[TARGET]

    print("\n--- TRAIN SAMPLE ---")
    print("Transactions:", len(X_train))
    print("Frauds:", y_train.sum())

    # ========================================================
    # PREPROCESSING
    # ========================================================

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

    # ========================================================
    # MODEL
    # ========================================================

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(**RF_CONFIG)
            )
        ]
    )

    # ========================================================
    # TRAIN
    # ========================================================

    print("\n--- TRAINING RANDOM FOREST ---")

    model.fit(X_train, y_train)

    print("Training completed.")

    # ========================================================
    # SAVE
    # ========================================================

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, model_path)

    print("\n--- MODEL SAVED ---")
    print(model_path)


# ============================================================
# 3. COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train Random Forest fraud detection models"
    )

    parser.add_argument(
        "--version",
        choices=["v1", "v2", "v3"],
        required=True,
        help="Random Forest version to train"
    )

    parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Optional output path for the trained model"
)

    args = parser.parse_args()

    train_model(args.version, args.output)