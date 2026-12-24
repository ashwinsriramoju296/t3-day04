import io
import json
import os
import unittest

from t3d4 import churnsignal, cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TELCO = os.path.join(ROOT, "data", "telco_slice.csv")


def base_customer(**over):
    c = {
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "PaperlessBilling": "Yes",
        "tenure": 2,
    }
    c.update(over)
    return c


class ChurnSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = churnsignal.ChurnModel.from_csv(TELCO)

    def test_trains_on_real_slice(self):
        self.assertEqual(self.model.n_rows, 150)
        self.assertGreater(self.model.churn_rows, 0)

    def test_short_month_to_month_risk_above_long_two_year(self):
        hot = self.model.predict(base_customer())
        calm = self.model.predict(
            base_customer(
                Contract="Two year",
                InternetService="DSL",
                PaymentMethod="Credit card (automatic)",
                TechSupport="Yes",
                OnlineSecurity="Yes",
                PaperlessBilling="No",
                tenure=60,
            )
        )
        self.assertGreater(hot["churn_probability"], calm["churn_probability"])
        self.assertEqual(hot["band"], "HIGH")
        self.assertEqual(hot["action"], "OFFER_CONTRACT_UPGRADE_WITH_SUPPORT")
        self.assertEqual(calm["band"], "LOW")
        self.assertEqual(calm["action"], "NO_OUTREACH")
        self.assertTrue(0 < hot["churn_probability"] < 1)

    def test_probability_is_bounded_and_has_drivers(self):
        result = self.model.predict(base_customer())
        self.assertLessEqual(len(result["top_drivers"]), 3)
        self.assertIn("dataset", result)
        self.assertIn("Telco Customer Churn", result["dataset"])

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.predict(base_customer(Contract="Lifetime"))
        with self.assertRaises(ValueError):
            self.model.predict(base_customer(tenure=-1))
        with self.assertRaises(ValueError):
            self.model.predict({"Contract": "Two year"})
        with self.assertRaises(ValueError):
            self.model.predict(base_customer(tenure="many"))

    def test_unseen_bucket_falls_back_without_crash(self):
        small = churnsignal.ChurnModel().train(
            [
                {
                    "Contract": "Month-to-month",
                    "InternetService": "DSL",
                    "PaymentMethod": "Mailed check",
                    "TechSupport": "Yes",
                    "OnlineSecurity": "Yes",
                    "PaperlessBilling": "No",
                    "tenure": "5",
                    "Churn": "No",
                },
                {
                    "Contract": "Two year",
                    "InternetService": "DSL",
                    "PaymentMethod": "Mailed check",
                    "TechSupport": "Yes",
                    "OnlineSecurity": "Yes",
                    "PaperlessBilling": "No",
                    "tenure": "50",
                    "Churn": "No",
                },
            ]
        )
        out = small.predict(base_customer())
        self.assertEqual(out["bucket_churn_rates"]["InternetService"], "unseen_in_training_slice")

    def test_cli_returns_json(self):
        import contextlib

        buf = io.StringIO()

        with contextlib.redirect_stdout(buf):
            code = cli.main(["churn", "--data", TELCO, "--customer", json.dumps(base_customer())])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["model"], "CHURNSIGNAL")


if __name__ == "__main__":
    unittest.main()
