"""CHURNSIGNAL prototype: churn triage scorecard for a Kuwait telecom operator.

Dataset: Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns.
Model: smoothed naive-Bayes additive log-odds scorecard (pure stdlib, no training loop).
It is a ranked triage score, not a calibrated production model. Every probability
and band is derived from the rows passed to ``ChurnModel.train``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field

DATASET_NAME = "Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns"

CATEGORICAL_ALLOWED = {
    "Contract": {"Month-to-month", "One year", "Two year"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    "TechSupport": {"Yes", "No", "No internet service"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "PaperlessBilling": {"Yes", "No"},
}

TENURE_BANDS = ((6, "0-6"), (12, "7-12"), (24, "13-24"), (48, "25-48"), (10**9, "49+"))

# Proposed band thresholds. Stated as product defaults, not as market facts.
HIGH_BAND = 0.35
WATCH_BAND = 0.15


def tenure_band(tenure: float) -> str:
    for upper, label in TENURE_BANDS:
        if tenure <= upper:
            return label
    return "49+"


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def validate_customer(customer: dict) -> dict:
    """Validate and normalise one subscriber record. Raises ValueError on bad input."""
    if not isinstance(customer, dict):
        raise ValueError("customer must be a JSON object")
    clean: dict = {}
    missing = [k for k in list(CATEGORICAL_ALLOWED) + ["tenure"] if k not in customer]
    if missing:
        raise ValueError("missing required field(s): " + ", ".join(sorted(missing)))
    for name, allowed in CATEGORICAL_ALLOWED.items():
        value = customer[name]
        if value not in allowed:
            raise ValueError(
                f"invalid {name}={value!r}; allowed: {', '.join(sorted(allowed))}"
            )
        clean[name] = value
    try:
        tenure = float(customer["tenure"])
    except (TypeError, ValueError):
        raise ValueError("tenure must be a number") from None
    if tenure < 0 or tenure > 120:
        raise ValueError("tenure must be between 0 and 120 months")
    clean["tenure"] = tenure
    if "MonthlyCharges" in customer and customer["MonthlyCharges"] is not None:
        try:
            charges = float(customer["MonthlyCharges"])
        except (TypeError, ValueError):
            raise ValueError("MonthlyCharges must be a number") from None
        if charges < 0:
            raise ValueError("MonthlyCharges must be >= 0")
        clean["MonthlyCharges"] = charges
    return clean


@dataclass
class ChurnModel:
    alpha: float = 1.0
    n_rows: int = 0
    churn_rows: int = 0
    base_rate: float = 0.0
    # field -> bucket -> [total, churned]
    tables: dict = field(default_factory=dict)

    def train(self, rows: list[dict]) -> "ChurnModel":
        required = list(CATEGORICAL_ALLOWED) + ["tenure", "Churn"]
        if not rows:
            raise ValueError("cannot train on zero rows")
        missing = [c for c in required if c not in rows[0]]
        if missing:
            raise ValueError("dataset missing column(s): " + ", ".join(missing))
        tables: dict = {name: {} for name in list(CATEGORICAL_ALLOWED) + ["tenure_band"]}
        churned = 0
        for row in rows:
            label = str(row["Churn"]).strip().lower() == "yes"
            churned += int(label)
            buckets = {name: str(row[name]) for name in CATEGORICAL_ALLOWED}
            buckets["tenure_band"] = tenure_band(float(row["tenure"]))
            for name, bucket in buckets.items():
                cell = tables[name].setdefault(bucket, [0, 0])
                cell[0] += 1
                cell[1] += int(label)
        self.n_rows = len(rows)
        self.churn_rows = churned
        self.base_rate = (churned + self.alpha) / (len(rows) + 2 * self.alpha)
        self.tables = tables
        return self

    @classmethod
    def from_csv(cls, path: str, limit: int | None = None) -> "ChurnModel":
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if limit is not None:
            rows = rows[:limit]
        return cls().train(rows)

    def _bucket_rate(self, name: str, bucket: str) -> float | None:
        cell = self.tables.get(name, {}).get(bucket)
        if cell is None:
            return None
        return (cell[1] + self.alpha) / (cell[0] + 2 * self.alpha)

    def predict(self, customer: dict) -> dict:
        if self.n_rows == 0:
            raise ValueError("model is not trained")
        clean = validate_customer(customer)
        base_logit = _logit(self.base_rate)
        score = base_logit
        drivers = []
        buckets = {name: clean[name] for name in CATEGORICAL_ALLOWED}
        buckets["tenure_band"] = tenure_band(clean["tenure"])
        observed = {}
        for name, bucket in buckets.items():
            rate = self._bucket_rate(name, bucket)
            if rate is None:
                observed[name] = "unseen_in_training_slice"
                continue
            observed[name] = round(rate, 4)
            contribution = _logit(rate) - base_logit
            score += contribution
            drivers.append(
                {"field": name, "bucket": bucket, "log_odds_contribution": round(contribution, 4)}
            )
        probability = round(min(max(_sigmoid(score), 0.001), 0.999), 4)
        if probability >= HIGH_BAND:
            band = "HIGH"
        elif probability >= WATCH_BAND:
            band = "WATCH"
        else:
            band = "LOW"
        drivers.sort(key=lambda d: d["log_odds_contribution"], reverse=True)
        return {
            "model": "CHURNSIGNAL",
            "churn_probability": probability,
            "band": band,
            "action": _action_for(band, clean),
            "top_drivers": drivers[:3],
            "bucket_churn_rates": observed,
            "dataset": DATASET_NAME,
            "rows_used": self.n_rows,
            "base_churn_rate": round(self.churn_rows / self.n_rows, 4),
        }


def _action_for(band: str, customer: dict) -> str:
    if band == "HIGH":
        if customer["Contract"] == "Month-to-month":
            return "OFFER_CONTRACT_UPGRADE_WITH_SUPPORT"
        if customer["PaymentMethod"] == "Electronic check":
            return "MOVE_TO_AUTOPAY_AND_CALL"
        return "OUTBOUND_SAVE_CALL_24H"
    if band == "WATCH":
        return "SUPPORT_CHECK_IN"
    return "NO_OUTREACH"
