import unittest

from pydantic import ValidationError

from ai_explanations.prepare_context import prepare_context


class TestPrepareContext(unittest.TestCase):
    def setUp(self):
        # Cada prueba recibe sus propios datos iniciales.
        self.transaction = {
            "type": "TRANSFER",
            "amount": 500000,
            "oldbalanceOrg": 520000,
            "oldbalanceDest": 20000,
        }
        self.assessment = {
            "fraud_score": 0.65,
            "risk_level": "MEDIUM",
            "decision": "REVIEW",
        }

    def test_valid_transaction(self):
        result = prepare_context(self.transaction, self.assessment)

        self.assertEqual(
            result["observations"]["amount_pct_of_origin_balance"],
            96.15,
        )
        self.assertEqual(result["transaction"], self.transaction)
        self.assertEqual(result["assessment"], self.assessment)

    def test_zero_origin_balance(self):
        self.transaction["oldbalanceOrg"] = 0

        result = prepare_context(self.transaction, self.assessment)

        self.assertIsNone(
            result["observations"]["amount_pct_of_origin_balance"]
        )

    def test_negative_amount_rejected(self):
        self.transaction["amount"] = -100

        with self.assertRaises(ValidationError) as caught:
            prepare_context(self.transaction, self.assessment)

        self.assertEqual(caught.exception.errors()[0]["loc"], ("amount",))

    def test_inconsistent_decision_rejected(self):
        self.assessment["decision"] = "APPROVE"

        with self.assertRaisesRegex(
            ValueError,
            "Evaluación inconsistente",
        ):
            prepare_context(self.transaction, self.assessment)


if __name__ == "__main__":
    unittest.main()