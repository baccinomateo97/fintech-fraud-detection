import json
from ai_explanations.schemas import TransactionInput, AssessmentInput
from src.risk_engine import get_risk_decision


def prepare_context(transaction, assessment):
    """Preparar información para la explicación al analista."""
    transaction = TransactionInput.model_validate(transaction).model_dump()
    assessment = AssessmentInput.model_validate(assessment).model_dump()
    expected = get_risk_decision(assessment["fraud_score"])

    if (
        assessment["risk_level"] != expected["risk_level"]
        or assessment["decision"] != expected["decision"]
    ):
        raise ValueError(
            "Evaluación inconsistente: para este score se esperaba "
            f"{expected['risk_level']} / {expected['decision']}."
        )
    amount = transaction["amount"]
    origin_balance = transaction["oldbalanceOrg"]

    # Con saldo cero no se puede calcular este porcentaje.
    amount_pct = None
    if origin_balance > 0:
        amount_pct = round(amount / origin_balance * 100, 2)

    return {
        "transaction": dict(transaction),
        "assessment": dict(assessment),
        "observations": {
            "amount_pct_of_origin_balance": amount_pct
        },
    }


if __name__ == "__main__":
    # Datos ilustrativos para probar la función.
    transaction = {
        "type": "TRANSFER",
        "amount": 500000,
        "oldbalanceOrg": 520000,
        "oldbalanceDest": 20000,
    }

    # Resultado simulado: todavía no estamos ejecutando el modelo.
    assessment = {
        "fraud_score": 0.65,
        "risk_level": "MEDIUM",
        "decision": "REVIEW",
    }

    context = prepare_context(transaction, assessment)
    print(json.dumps(context, indent=2, ensure_ascii=False))