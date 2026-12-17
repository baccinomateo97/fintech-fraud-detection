import json

from src.inference import assess_transaction
from ai_explanations.schemas import TransactionInput
from ai_explanations.prepare_context import prepare_context

from openai import APIError
from pydantic import ValidationError
from ai_explanations.explain_risk import explain_risk

def build_assessment_context(transaction):
    # Validar antes de enviar los datos al modelo.
    transaction = TransactionInput.model_validate(transaction).model_dump()

    assessment = assess_transaction(
        transaction_type=transaction["type"],
        amount=transaction["amount"],
        origin_balance=transaction["oldbalanceOrg"],
        destination_balance=transaction["oldbalanceDest"],
    )

    return prepare_context(transaction, assessment)


if __name__ == "__main__":
    transaction = {
        "type": "TRANSFER",
        "amount": 500000,
        "oldbalanceOrg": 520000,
        "oldbalanceDest": 20000,
    }

    context = build_assessment_context(transaction)

    print("\n--- EJEMPLO EVALUADO POR RANDOM FOREST V3 ---")
    print(json.dumps(context, indent=2, ensure_ascii=False))
    print("\nGenerando explicación...", flush=True)

    try:
        explanation = explain_risk(context)

    except APIError as error:
        print(
            "\nExplicación no disponible por un error de la API "
            f"({type(error).__name__})."
        )
        print("Los datos y la evaluación mostrados arriba se conservan.")

    except (ValidationError, RuntimeError):
        print(
            "\nExplicación no disponible: "
            "no se recibió una respuesta completa y válida."
        )
        print("Los datos y la evaluación mostrados arriba se conservan.")

    else:
        print("\n--- EXPLICACIÓN PARA EL ANALISTA ---")
        print("\nOperación:", explanation.resumen_operacion)
        print("\nEvaluación del motor:", explanation.evaluacion_motor)
        print("\nObservación:", explanation.observacion)
        print("\nLimitación:", explanation.limitacion)