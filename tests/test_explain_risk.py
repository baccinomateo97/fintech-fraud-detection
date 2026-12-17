import io
import runpy
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from openai import APIConnectionError


class TestExplainRisk(unittest.TestCase):
    def test_connection_failure_preserves_assessment(self):
        output = io.StringIO()

        # Sustituir el cliente real y evitar la lectura del .env.
        with (
            patch("openai.OpenAI") as mock_client,
            patch("dotenv.load_dotenv"),
            redirect_stdout(output),
        ):
            mock_parse = mock_client.return_value.responses.parse
            mock_parse.side_effect = APIConnectionError(request=Mock(headers={}))

            # Ejecutar el script como si lo lanzáramos desde la terminal.
            runpy.run_module(
                "ai_explanations.explain_risk",
                run_name="__main__",
            )

        text = output.getvalue()

        self.assertIn('"fraud_score": 0.65', text)
        self.assertIn('"risk_level": "MEDIUM"', text)
        self.assertIn('"decision": "REVIEW"', text)
        self.assertIn("Explicación no disponible", text)
        self.assertIn("APIConnectionError", text)
        self.assertNotIn("--- EXPLICACIÓN PARA EL ANALISTA ---", text)
        mock_parse.assert_called_once()

    def test_incomplete_response_preserves_assessment(self):
        output = io.StringIO()

        with (
            patch("openai.OpenAI") as mock_client,
            patch("dotenv.load_dotenv"),
            redirect_stdout(output),
        ):
            mock_parse = mock_client.return_value.responses.parse
            mock_parse.return_value = Mock(
                status="incomplete",
                output_parsed=None,
            )

            runpy.run_module(
                "ai_explanations.explain_risk",
                run_name="__main__",
            )

        text = output.getvalue()

        self.assertIn('"fraud_score": 0.65', text)
        self.assertIn('"risk_level": "MEDIUM"', text)
        self.assertIn('"decision": "REVIEW"', text)
        self.assertIn(
            "no se recibió una respuesta completa y válida.",
            text,
        )
        self.assertNotIn("--- EXPLICACIÓN PARA EL ANALISTA ---", text)
        mock_parse.assert_called_once()

if __name__ == "__main__":
    unittest.main()