import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/logistic_balanced.joblib")

# Example transaction
transaction = pd.DataFrame([
    {
        "step": 250,
        "type": "TRANSFER",
        "amount": 500000,
        "oldbalanceOrg": 520000,
        "oldbalanceDest": 20000
    }
])

print("\n--- TRANSACTION ---")
print(transaction)

# Binary prediction
prediction = model.predict(transaction)

# Fraud score
fraud_score = model.predict_proba(transaction)[:, 1]

print("\n--- MODEL OUTPUT ---")
print("Prediction:", prediction[0])
print("Fraud score:", fraud_score[0])

print("\n--- THRESHOLD EXPERIMENT ---")

thresholds = [0.10, 0.30, 0.50, 0.70, 0.90, 0.99]

for threshold in thresholds:

    prediction_threshold = int(
        fraud_score[0] >= threshold
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Prediction: {prediction_threshold}"
    )

print("\n--- AMOUNT SENSITIVITY TEST ---")

amounts = [
    1000,
    10000,
    50000,
    100000,
    250000,
    500000,
    1000000
]

transactions = pd.DataFrame({
    "step": [250] * len(amounts),
    "type": ["TRANSFER"] * len(amounts),
    "amount": amounts,
    "oldbalanceOrg": [1500000] * len(amounts),
    "oldbalanceDest": [20000] * len(amounts)
})

scores = model.predict_proba(transactions)[:, 1]

results = pd.DataFrame({
    "amount": amounts,
    "fraud_score": scores
})

print(results.to_string(index=False))    