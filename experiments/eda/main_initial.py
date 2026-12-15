import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Ruta al dataset original
DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

# Cargar dataset
df = pd.read_csv(DATA_PATH)

print("--- PRIMERAS 5 FILAS ---")
print(df.head())

print("\n--- DIMENSIONES ---")
print(df.shape)

print("\n--- INFORMACIÓN DEL DATASET ---")
df.info()

print("\n--- DISTRIBUCIÓN DEL TARGET ---")
print(df["isFraud"].value_counts())

print("\n--- DISTRIBUCIÓN PORCENTUAL ---")
print(df["isFraud"].value_counts(normalize=True) * 100)

print("\n--- TIPOS DE TRANSACCIÓN ---")
print(df["type"].value_counts())

print("\n--- FRAUDE POR TIPO DE TRANSACCIÓN ---")
fraud_by_type = df.groupby("type")["isFraud"].agg(
    total_transactions="count",
    frauds="sum",
    fraud_rate="mean"
)

fraud_by_type["fraud_rate_pct"] = (
    fraud_by_type["fraud_rate"] * 100
)

print(fraud_by_type)

print("\n--- MONTO SEGÚN FRAUDE ---")

amount_by_fraud = df.groupby("isFraud")["amount"].agg(
    count="count",
    mean="mean",
    median="median",
    min="min",
    max="max"
)

print(amount_by_fraud)

print("\n--- BALANCES SEGÚN FRAUDE ---")

balance_by_fraud = df.groupby("isFraud")[
    [
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]
].mean()

print(balance_by_fraud)

print("\n--- IS FLAGGED FRAUD ---")
print(df["isFlaggedFraud"].value_counts())

print("\n--- RELACIÓN FLAG VS FRAUDE ---")
print(
    pd.crosstab(
        df["isFlaggedFraud"],
        df["isFraud"],
        margins=True
    )
)

print("\n--- CARDINALIDAD DE IDENTIFICADORES ---")

print("Origin accounts únicas:")
print(df["nameOrig"].nunique())

print("\nDestination accounts únicas:")
print(df["nameDest"].nunique())

print("\nTotal transacciones:")
print(len(df))

print("\n--- VARIABLE STEP ---")
print(df["step"].describe())

print("\n--- FRAUDE POR STEP ---")

fraud_by_step = df.groupby("step")["isFraud"].agg(
    transactions="count",
    frauds="sum"
)

print(fraud_by_step.head(20))
print("\nÚltimos 20 steps:")
print(fraud_by_step.tail(20))

fraud_by_step["fraud_rate"] = (
    fraud_by_step["frauds"]
    / fraud_by_step["transactions"]
    * 100
)

print("\n--- STEPS CON MAYOR FRAUD RATE ---")

print(
    fraud_by_step.sort_values(
        "fraud_rate",
        ascending=False
    ).head(30)
)

# Temporal split candidate
cutoff_step = 594

train_df = df[df["step"] <= cutoff_step]
test_df = df[df["step"] > cutoff_step]

print("\n--- TEMPORAL SPLIT ---")

print("\nTRAIN")
print("Steps:", train_df["step"].min(), "-", train_df["step"].max())
print("Transactions:", len(train_df))
print("Frauds:", train_df["isFraud"].sum())
print("Fraud rate:", train_df["isFraud"].mean() * 100)

print("\nTEST")
print("Steps:", test_df["step"].min(), "-", test_df["step"].max())
print("Transactions:", len(test_df))
print("Frauds:", test_df["isFraud"].sum())
print("Fraud rate:", test_df["isFraud"].mean() * 100)

print("\n--- DISTRIBUCIÓN ACUMULADA POR STEP ---")

transactions_by_step = df.groupby("step").size()

cumulative_transactions = transactions_by_step.cumsum()

cutoff_80_count = len(df) * 0.80

cutoff_step_80 = cumulative_transactions[
    cumulative_transactions >= cutoff_80_count
].index[0]

print("80% de las transacciones:", cutoff_80_count)
print("Step donde alcanzamos ese 80%:", cutoff_step_80)
print(
    "Transacciones acumuladas hasta ese step:",
    cumulative_transactions.loc[cutoff_step_80]
)

cutoff_step = 355

train_df = df[df["step"] <= cutoff_step]
test_df = df[df["step"] > cutoff_step]

print("\n--- TEMPORAL SPLIT CON CUTOFF 355 ---")

print("\nTRAIN")
print("Steps:", train_df["step"].min(), "-", train_df["step"].max())
print("Transactions:", len(train_df))
print("Frauds:", train_df["isFraud"].sum())
print("Fraud rate:", train_df["isFraud"].mean() * 100)

print("\nTEST")
print("Steps:", test_df["step"].min(), "-", test_df["step"].max())
print("Transactions:", len(test_df))
print("Frauds:", test_df["isFraud"].sum())
print("Fraud rate:", test_df["isFraud"].mean() * 100)

# ============================================================
# FEATURE SELECTION - BASELINE V1
# ============================================================
#
# Selected features:
#
# step
#   Temporal indicator available at transaction time.
#   It allows the model to capture potential temporal patterns.
#
# type
#   Transaction type (PAYMENT, TRANSFER, CASH_OUT, etc.).
#   EDA showed that fraud is concentrated in TRANSFER and CASH_OUT.
#
# amount
#   Transaction amount.
#   Fraudulent transactions showed substantially higher amounts
#   than legitimate transactions during EDA.
#
# oldbalanceOrg
#   Origin account balance before the transaction.
#   Considered available at prediction time.
#
# oldbalanceDest
#   Destination account balance before the transaction.
#   Considered available at prediction time.
#
#
# Excluded features:
#
# newbalanceOrig
#   Balance after the transaction.
#   Excluded due to potential data leakage because this information
#   may not be available when the fraud decision must be made.
#
# newbalanceDest
#   Same reasoning as newbalanceOrig: post-transaction information.
#
# nameOrig
#   Account identifier with extremely high cardinality
#   (~6.35M unique values). The raw ID has no direct numerical meaning.
#
# nameDest
#   Destination account identifier with high cardinality
#   (~2.72M unique values). May later be useful to engineer
#   behavioral/velocity features, but is not used directly.
#
# isFlaggedFraud
#   Existing fraud-rule signal. Excluded to avoid relying on another
#   fraud detection mechanism and potential leakage.
#
# isFraud
#   Target variable, therefore it must never be included in X.
# ============================================================

features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

target = "isFraud"

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print("\n--- TRAIN / TEST FINAL ---")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\n--- CATEGORÍAS DE TYPE ---")

print("TRAIN:")
print(X_train["type"].value_counts())

print("\nTEST:")
print(X_test["type"].value_counts())

print("\n--- ONE-HOT ENCODING TEST ---")

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

example_types = X_train[["type"]].head(10)

encoded_example = encoder.fit_transform(example_types)

print("\nOriginal:")
print(example_types)

print("\nCategorías aprendidas:")
print(encoder.categories_)

print("\nTransformado:")
print(encoded_example)

print("\nNombres de las nuevas columnas:")
print(encoder.get_feature_names_out(["type"]))

print("\n--- PREPROCESSOR ---")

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

print(preprocessor)

print("\n--- DUMMY BASELINE: ALWAYS LEGITIMATE ---")

y_pred_dummy = [0] * len(y_test)

accuracy = accuracy_score(y_test, y_pred_dummy)
precision = precision_score(
    y_test,
    y_pred_dummy,
    zero_division=0
)
recall = recall_score(
    y_test,
    y_pred_dummy
)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

print("\n--- LOGISTIC REGRESSION ---")

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)

logistic_model.fit(X_train, y_train)

y_pred_logistic = logistic_model.predict(X_test)

logistic_accuracy = accuracy_score(
    y_test,
    y_pred_logistic
)

logistic_precision = precision_score(
    y_test,
    y_pred_logistic,
    zero_division=0
)

logistic_recall = recall_score(
    y_test,
    y_pred_logistic
)

print("Accuracy:", logistic_accuracy)
print("Precision:", logistic_precision)
print("Recall:", logistic_recall)

print("\n--- LOGISTIC REGRESSION BALANCED ---")

logistic_balanced_model = Pipeline(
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

logistic_balanced_model.fit(X_train, y_train)

y_pred_logistic_balanced = logistic_balanced_model.predict(X_test)

import joblib

joblib.dump(
    logistic_balanced_model,
    "models/logistic_balanced.joblib"
)

balanced_accuracy = accuracy_score(
    y_test,
    y_pred_logistic_balanced
)

balanced_precision = precision_score(
    y_test,
    y_pred_logistic_balanced,
    zero_division=0
)

balanced_recall = recall_score(
    y_test,
    y_pred_logistic_balanced
)

print("Accuracy:", balanced_accuracy)
print("Precision:", balanced_precision)
print("Recall:", balanced_recall)

print("\n--- CONFUSION MATRIX: LOGISTIC REGRESSION ---")

cm_logistic = confusion_matrix(
    y_test,
    y_pred_logistic
)

print(cm_logistic)

tn, fp, fn, tp = cm_logistic.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


print("\n--- CONFUSION MATRIX: LOGISTIC BALANCED ---")

cm_balanced = confusion_matrix(
    y_test,
    y_pred_logistic_balanced
)

print(cm_balanced)

tn, fp, fn, tp = cm_balanced.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\n--- PREDICT VS PREDICT_PROBA ---")

# Tomamos las primeras 10 transacciones de Test
X_example = X_test.head(10)

# Predicción binaria
predictions = logistic_balanced_model.predict(X_example)

# Probabilidad estimada para cada clase
probabilities = logistic_balanced_model.predict_proba(X_example)

print("\nClases del modelo:")
print(logistic_balanced_model.classes_)

print("\nPredicciones:")
print(predictions)

print("\nProbabilidades:")
print(probabilities)

print("\nScores de fraude:")
print(probabilities[:, 1])