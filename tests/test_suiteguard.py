import contextlib
import csv
import io
import json
import os
import unittest

from t3d4 import cli, suiteguard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOTEL = os.path.join(ROOT, "data", "hotel_slice.csv")


def base_booking(**over):
    b = {
        "market_segment": "Online TA",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "lead_time": 200,
        "total_of_special_requests": 0,
        "previous_cancellations": 0,
    }
    b.update(over)
    return b


class SuiteGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = suiteguard.CancellationModel.from_csv(HOTEL)

    def test_trains_on_real_resort_slice(self):
        self.assertEqual(self.model.n_rows, 150)
        self.assertGreater(self.model.cancelled_rows, 0)

    def test_long_lead_online_beats_direct_short_lead(self):
        risky = self.model.predict(base_booking())
        safe = self.model.predict(
            base_booking(
                market_segment="Direct",
                customer_type="Transient-Party",
                lead_time=3,
                total_of_special_requests=2,
            )
        )
        self.assertGreater(risky["cancel_probability"], safe["cancel_probability"])
        self.assertGreaterEqual(
            ["LOW", "MID", "HIGH"].index(risky["band"]),
            ["LOW", "MID", "HIGH"].index(safe["band"]),
        )
        self.assertTrue(0 < risky["cancel_probability"] < 1)

    def test_invalid_booking_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.predict(base_booking(lead_time=-5))
        with self.assertRaises(ValueError):
            self.model.predict(base_booking(lead_time=1.5))
        with self.assertRaises(ValueError):
            self.model.predict(base_booking(market_segment="Carrier pigeon"))
        with self.assertRaises(ValueError):
            self.model.predict({"market_segment": "Direct"})

    def test_overbooking_buffer_for_real_arrival_date(self):
        with open(HOTEL, newline="", encoding="utf-8") as handle:
            rows = [r for r in csv.DictReader(handle) if r["hotel"] == "Resort Hotel"]
        first_date = suiteguard.arrival_date(rows[0])
        result = suiteguard.overbooking_buffer(self.model, rows, first_date)
        self.assertEqual(result["arrival_date"], first_date)
        self.assertGreaterEqual(result["bookings_on_date"], 1)
        self.assertEqual(
            result["suggested_overbooking_buffer"],
            int(result["expected_cancellations"]),
        )

    def test_cli_buffer_command(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["buffer", "--data", HOTEL, "--date", "2015-07-01"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["model"], "SUITEGUARD")

    def test_cli_error_returns_code_2(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["suiteguard", "--data", HOTEL, "--booking", "{bad json"])
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(buf.getvalue()))


if __name__ == "__main__":
    unittest.main()
