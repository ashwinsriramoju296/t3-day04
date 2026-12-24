"""SUITEGUARD prototype: overbooking and deposit guard for a Monaco resort.

Dataset: Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019,
119,390 rows, 32 columns. The model trains on Resort Hotel rows only
(40,060 rows in the full file; 150 real rows in data/hotel_slice.csv).
Model: smoothed naive-Bayes additive log-odds cancellation scorecard.
"""

from __future__ import annotations

import calendar
import csv
import math
from dataclasses import dataclass, field

DATASET_NAME = "Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019, 119,390 rows, 32 columns"

CATEGORICAL_ALLOWED = {
    "market_segment": {
        "Online TA",
        "Offline TA/TO",
        "Groups",
        "Direct",
        "Corporate",
        "Complementary",
        "Aviation",
        "Undefined",
    },
    "deposit_type": {"No Deposit", "Non Refund", "Refundable"},
    "customer_type": {"Transient", "Transient-Party", "Contract", "Group"},
}

NUMERIC_RANGES = {
    "lead_time": (0, 1000),
    "total_of_special_requests": (0, 10),
    "previous_cancellations": (0, 50),
}

LEAD_BANDS = ((7, "0-7"), (30, "8-30"), (90, "31-90"), (180, "91-180"), (10**9, "181+"))

HIGH_BAND = 0.50
MID_BAND = 0.25


def lead_band(days: float) -> str:
    for upper, label in LEAD_BANDS:
        if days <= upper:
            return label
    return "181+"


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def validate_booking(booking: dict) -> dict:
    if not isinstance(booking, dict):
        raise ValueError("booking must be a JSON object")
    missing = [k for k in list(CATEGORICAL_ALLOWED) + list(NUMERIC_RANGES) if k not in booking]
    if missing:
        raise ValueError("missing required field(s): " + ", ".join(sorted(missing)))
    clean: dict = {}
    for name, allowed in CATEGORICAL_ALLOWED.items():
        value = booking[name]
        if value not in allowed:
            raise ValueError(f"invalid {name}={value!r}; allowed: {', '.join(sorted(allowed))}")
        clean[name] = value
    for name, (low, high) in NUMERIC_RANGES.items():
        try:
            value = float(booking[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
        if value < low or value > high or value != int(value):
            raise ValueError(f"{name} must be an integer between {low} and {high}")
        clean[name] = int(value)
    return clean


def _buckets(clean: dict) -> dict:
    out = {name: clean[name] for name in CATEGORICAL_ALLOWED}
    out["lead_band"] = lead_band(clean["lead_time"])
    out["special_requests_band"] = "0" if clean["total_of_special_requests"] == 0 else "1+"
    out["previous_cancellations_band"] = (
        "0" if clean["previous_cancellations"] == 0 else "1+"
    )
    return out


@dataclass
class CancellationModel:
    alpha: float = 1.0
    n_rows: int = 0
    cancelled_rows: int = 0
    base_rate: float = 0.0
    tables: dict = field(default_factory=dict)

    def train(self, rows: list[dict]) -> "CancellationModel":
        if not rows:
            raise ValueError("cannot train on zero rows")
        required = list(CATEGORICAL_ALLOWED) + list(NUMERIC_RANGES) + ["is_canceled"]
        missing = [c for c in required if c not in rows[0]]
        if missing:
            raise ValueError("dataset missing column(s): " + ", ".join(missing))
        tables: dict = {}
        cancelled = 0
        for row in rows:
            label = str(row["is_canceled"]).strip() == "1"
            cancelled += int(label)
            clean = {
                "market_segment": row["market_segment"],
                "deposit_type": row["deposit_type"],
                "customer_type": row["customer_type"],
                "lead_time": float(row["lead_time"]),
                "total_of_special_requests": float(row["total_of_special_requests"]),
                "previous_cancellations": float(row["previous_cancellations"]),
            }
            for name, bucket in _buckets(clean).items():
                cell = tables.setdefault(name, {}).setdefault(bucket, [0, 0])
                cell[0] += 1
                cell[1] += int(label)
        self.n_rows = len(rows)
        self.cancelled_rows = cancelled
        self.base_rate = (cancelled + self.alpha) / (len(rows) + 2 * self.alpha)
        self.tables = tables
        return self

    @classmethod
    def from_csv(
        cls, path: str, hotel_type: str | None = "Resort Hotel", limit: int | None = None
    ) -> "CancellationModel":
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = [r for r in reader if hotel_type is None or r.get("hotel") == hotel_type]
        if limit is not None:
            rows = rows[:limit]
        return cls().train(rows)

    def predict(self, booking: dict) -> dict:
        if self.n_rows == 0:
            raise ValueError("model is not trained")
        clean = validate_booking(booking)
        base_logit = _logit(self.base_rate)
        score = base_logit
        drivers = []
        for name, bucket in _buckets(clean).items():
            cell = self.tables.get(name, {}).get(bucket)
            if cell is None:
                continue
            rate = (cell[1] + self.alpha) / (cell[0] + 2 * self.alpha)
            contribution = _logit(rate) - base_logit
            score += contribution
            drivers.append(
                {"field": name, "bucket": bucket, "log_odds_contribution": round(contribution, 4)}
            )
        probability = round(min(max(_sigmoid(score), 0.001), 0.999), 4)
        if probability >= HIGH_BAND:
            band, action = "HIGH", "RELEASE_ROOM_AND_RESELL"
        elif probability >= MID_BAND:
            band, action = "MID", "HOLD_ONE_NIGHT_DEPOSIT"
        else:
            band, action = "LOW", "BOOKABLE_NO_EXTRA_DEPOSIT"
        drivers.sort(key=lambda d: d["log_odds_contribution"], reverse=True)
        return {
            "model": "SUITEGUARD",
            "cancel_probability": probability,
            "band": band,
            "action": action,
            "top_drivers": drivers[:3],
            "dataset": DATASET_NAME,
            "rows_used": self.n_rows,
            "base_cancel_rate": round(self.cancelled_rows / self.n_rows, 4),
        }


MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}


def arrival_date(row: dict) -> str:
    month = MONTHS[str(row["arrival_date_month"]).lower()]
    return f"{int(row['arrival_date_year']):04d}-{month:02d}-{int(row['arrival_date_day_of_month']):02d}"


def overbooking_buffer(model: CancellationModel, bookings: list[dict], date: str) -> dict:
    """Sum scored cancellation probabilities for one arrival date (YYYY-MM-DD)."""
    matched = [b for b in bookings if arrival_date(b) == date]
    scored = [model.predict(b) for b in matched]
    expected = sum(s["cancel_probability"] for s in scored)
    return {
        "model": "SUITEGUARD",
        "arrival_date": date,
        "bookings_on_date": len(matched),
        "expected_cancellations": round(expected, 3),
        "suggested_overbooking_buffer": int(math.floor(expected)),
        "high_risk_bookings": sum(1 for s in scored if s["band"] == "HIGH"),
        "note": "Buffer equals the floored sum of model probabilities on the rows given.",
    }
