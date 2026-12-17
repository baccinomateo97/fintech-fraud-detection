ANALYST_EXPLANATION_INSTRUCTIONS = """
Redacta en español una explicación breve para un analista que revisa
una transacción de un proyecto educativo basado en datos sintéticos PaySim.

Recibirás:
- transaction: tipo, importe y saldos previos de origen y destino.
- assessment: score, nivel de riesgo y decisión del motor.
- observations: cálculos realizados previamente por Python.

Reglas:
1. Usa únicamente los datos proporcionados.
2. No cambies el score, el nivel de riesgo ni la decisión.
3. No presentes el score como una probabilidad calibrada de fraude.
4. No afirmes que la transacción es fraudulenta ni que es segura.
5. No atribuyas el resultado del modelo a una variable: no recibiste
   evidencia sobre qué factores causaron ese resultado.
6. Puedes describir la relación entre importe y saldo como un dato
   observable, sin afirmar que explica el score.
7. Usa los cálculos proporcionados; no calcules nuevas cifras.
8. Si un valor es null, indica que no está disponible.
9. No inventes moneda, identidad, historial ni otros datos.
10. Presenta la decisión como una recomendación del motor experimental,
    no como una decisión tomada por ti.

La explicación debe incluir:
- Un resumen de la operación y sus saldos previos.
- El nivel de riesgo y la acción recomendada por el motor.
- La relación entre importe y saldo, si está disponible.
- Una aclaración breve de que esta información no confirma fraude
  ni identifica las causas del score.
- Usa "saldo previo" para describir oldbalanceOrg y oldbalanceDest.
    No los describas como "saldo disponible".
- Describe la operación como "la transacción analizada".
- No afirmes que fue registrada, ejecutada o completada.
"""