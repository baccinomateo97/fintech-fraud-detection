import pandas as pd
import joblib

from pathlib import Path

from src.features import create_features
from src.config import FEATURES_V3
from src.risk_engine import get_risk_decision


# ============================================================
# 1. LOAD MODEL
# ============================================================

MODEL_PATH = Path("models/random_forest_v3.joblib")

model = joblib.load(MODEL_PATH)


# ============================================================
# 2. TRANSACTION ASSESSMENT FUNCTION
# ============================================================

def assess_transaction(
    transaction_type,
    amount,
    origin_balance,
    destination_balance
):
    """
    Assess the fraud risk of a single transaction.

    Returns:
        fraud_score
        risk_level
        decision
    """

    # Create transaction DataFrame
    transaction = pd.DataFrame([
        {
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": origin_balance,
            "oldbalanceDest": destination_balance
        }
    ])

    # Feature engineering
    transaction_features = create_features(transaction)

    # Select model features
    X = transaction_features[FEATURES_V3]

    # Generate fraud score
    fraud_score = float(
        model.predict_proba(X)[0, 1]
    )

    # Apply risk engine
    risk_result = get_risk_decision(fraud_score)

    return {
        "fraud_score": fraud_score,
        "risk_level": risk_result["risk_level"],
        "decision": risk_result["decision"]
    }


# ============================================================
# 3. EXAMPLE
# ============================================================

if __name__ == "__main__":

    result = assess_transaction(
        transaction_type="TRANSFER",
        amount=500000,
        origin_balance=520000,
        destination_balance=20000
    )

    print("\n--- FRAUD RISK ASSESSMENT ---")

    print(f"Fraud score: {result['fraud_score']:.4f}")
    print("Risk level:", result["risk_level"])
    print("Decision:", result["decision"])