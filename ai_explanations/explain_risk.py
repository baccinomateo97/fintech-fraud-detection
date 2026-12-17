import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, APIError
from pydantic import ValidationError


from ai_explanations.prepare_context import prepare_context
from ai_explanations.prompts import ANALYST_EXPLANATION_INSTRUCTIONS
from ai_explanations.schemas import AnalystExplanation

def explain_risk(context):
    """Generar una explicación a partir de los datos preparados."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(env_path)

    client = OpenAI(timeout=30.0, max_retries=0)

    response = client.responses.parse(
        model="gpt-4.1-mini",
        instructions=ANALYST_EXPLANATION_INSTRUCTIONS,
        input=json.dumps(context, ensure_ascii=False, allow_nan=False),
        text_format=AnalystExplanation,
        max_output_tokens=500,
    )

    if response.status != "completed":
        raise RuntimeError("La respuesta no se completó.")

    if response.output_parsed is None:
        raise RuntimeError("No se recibió una explicación estructurada.")

    return response.output_parsed


if __name__ == "__main__":
    transaction = {
        "type": "TRANSFER",
        "amount": 500000,
        "oldbalanceOrg": 0,
        "oldbalanceDest": 20000,
    }

    # Evaluación simulada para esta prueba.
    assessment = {
        "fraud_score": 0.65,
        "risk_level": "MEDIUM",
        "decision": "REVIEW",
    }

    context = prepare_context(transaction, assessment)

    print("\n--- DATOS Y EVALUACIÓN SIMULADA ---")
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