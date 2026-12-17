import io
import runpy
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from ai_explanations.schemas import AnalystExplanation


class TestRunAssessment(unittest.TestCase):
    def test_model_result_reaches_explanation(self):
        output = io.StringIO()

        simulated_explanation = AnalystExplanation(
            resumen_operacion="Transferencia de ejemplo por 500000.",
            evaluacion_motor="Riesgo bajo; aprobación recomendada.",
            observacion="El importe representa el 96.15% del saldo previo.",
            limitacion="Esta información no confirma fraude ni sus causas.",
        )

        with (
            patch(
                "ai_explanations.explain_risk.explain_risk",
                return_value=simulated_explanation,
            ) as mock_explain,
            redirect_stdout(output),
        ):
            runpy.run_module(
                "ai_explanations.run_assessment",
                run_name="__main__",
            )

        mock_explain.assert_called_once()
        context = mock_explain.call_args.args[0]

        self.assertEqual(
            context["transaction"],
            {
                "type": "TRANSFER",
                "amount": 500000,
                "oldbalanceOrg": 520000,
                "oldbalanceDest": 20000,
            },
        )
        self.assertAlmostEqual(
            context["assessment"]["fraud_score"],
            0.024631864623243932,
            places=8,
        )
        self.assertEqual(context["assessment"]["risk_level"], "LOW")
        self.assertEqual(context["assessment"]["decision"], "APPROVE")
        self.assertEqual(
            context["observations"]["amount_pct_of_origin_balance"],
            96.15,
        )

        text = output.getvalue()
        for section in simulated_explanation.model_dump().values():
            self.assertIn(section, text)
        self.assertNotIn("Explicación no disponible", text)


if __name__ == "__main__":
    unittest.main()