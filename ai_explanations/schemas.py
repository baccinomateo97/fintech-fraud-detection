from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

class AnalystExplanation(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    resumen_operacion: str = Field(
        min_length=1,
        description="Resumen de la transacción analizada y sus saldos previos.",
    )
    evaluacion_motor: str = Field(
        min_length=1,
        description="Nivel de riesgo y recomendación del motor en español.",
    )
    observacion: str = Field(
        min_length=1,
        description="Relación calculada entre importe y saldo, o su indisponibilidad.",
    )
    limitacion: str = Field(
        min_length=1,
        description="Aclaración de que no se confirma fraude ni sus causas.",
    )

class TransactionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )

    type: str = Field(min_length=1)
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)


class AssessmentInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    fraud_score: float = Field(ge=0, le=1)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]