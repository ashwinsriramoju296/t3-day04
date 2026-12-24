# Piece 1 PRD: CHURNSIGNAL

- **Name:** CHURNSIGNAL
- **Track / Piece:** Track 3 (AI-First Product Manager), Day 4, Piece 1
- **Industry (primary):** Telecommunication
- **Country buyer:** Kuwait
- **Buyer archetype:** Kuwait telecom operator (postpaid subscriber retention team)
- **Product type (rotation):** telecom tool
- **Dataset used:** Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns. The repo ships a real 150-row slice (`data/telco_slice.csv`). Full file read during build: 7,043 rows, 1,869 churned, base rate 26.5%.

## Problem
A Kuwait telecom operator's retention team cannot call every at-risk subscriber. The team works from a monthly churn report that shows who left, not who is about to leave, and it has no shared rule for which save offer fits which subscriber profile. Agents spend call time on low-risk subscribers and reach high-risk subscribers late. The operator already holds the fields needed to rank risk (contract type, tenure, internet service, payment method, support add-ons, paperless billing); the missing piece is a small, explainable triage service that runs inside the operator's own environment and returns one action per subscriber.

## Buyer
The buyer is the head of subscriber retention (or customer care) at a Kuwait telecom operator. The user is a retention agent or campaign manager. The economic buyer controls call-centre cost and save-offer budget. Kuwait was chosen because it has a compact set of licensed mobile and fixed operators, so the buyer list is short and reachable, and because subscriber acquisition cost is high enough that a save call is cheaper than a win-back campaign.

## Dataset
Only the allowed Kaggle Telco Customer Churn (IBM sample) dataset is used. It has 7,043 rows and 21 columns. The repo slice holds the first 150 real rows for offline tests; `scripts/fetch_datasets.py` rebuilds it from the public zip. Measured in the full file: Month-to-month contracts churn at 42.7%, One year at 11.3%, Two year at 2.8%; Fiber optic at 41.9% versus DSL at 19.0%; Electronic check at 45.3%; tenure 0-6 months at 52.9%.

## AI feature
A smoothed naive-Bayes additive log-odds scorecard. For each subscriber it adds one log-odds contribution per field bucket to the base rate, then converts the sum to a probability with a sigmoid. It returns a band (HIGH at 0.35 or above, WATCH from 0.15, LOW below 0.15), the top three drivers in plain field terms, and one recommended action. No deep model, no external service, no training loop. The design is explainable to an agent on a screen and can run on a laptop-class server.

## Prototype
`t3d4/churnsignal.py` holds validation, training and prediction. `python3 -m t3d4.cli churn --data data/telco_slice.csv --customer '{...}'` prints JSON. Bad input (unknown contract value, negative tenure, missing field) raises a clear `ValueError`. Covering tests are in `tests/test_churnsignal.py`.

## PRD text
CHURNSIGNAL is a retention triage product for Kuwait telecom operators. It reads one subscriber record, returns a churn risk band, the three fields that pushed the score, and one action the agent can take today. The product does not replace the operator's CRM. It sits beside it as a scoring service with a JSON interface and a CLI for pilot use.

The core flow has four steps. First, the operator exports or streams subscriber fields from the billing or CRM system into the service. Second, the service scores each record with the naive-Bayes scorecard and assigns HIGH, WATCH, or LOW. Third, the action map converts the band plus profile into one instruction: for a HIGH month-to-month subscriber, offer a contract upgrade with technical support; for a HIGH electronic-check payer, move the subscriber to autopay and call; for other HIGH profiles, make a save call within 24 hours; for WATCH, do a support check-in; for LOW, no outreach. Fourth, the operator writes the result back to the CRM task queue for an agent.

The first release is deliberately narrow. It uses six categorical fields plus a tenure band. It does not price offers and does not predict revenue. The band thresholds are product defaults (0.35 and 0.15) and must be re-tuned with the operator's own save-rate data during the pilot. The naive-Bayes output is a ranking signal, not a calibrated probability: on the full file a worst-profile record scores 0.9831, which is overconfident. The PRD therefore requires the UI to show the band and drivers, not the raw probability, and requires a calibration table from pilot data before any offer budget is tied to the score.

Success criteria for a 90-day pilot: agents work HIGH records first, the operator confirms that the top three drivers match agent intuition on a sample of records, and the operator signs a monthly extension. All of these are pilot measures; no performance number is claimed now.

## Pricing (KWD)
Proposed list prices for this product proof, not observed market prices: **KWD 4,500** one-time setup and data mapping; **KWD 950 per month** per operator node for a pilot up to 50,000 subscribers; **KWD 0.006 per scored subscriber per month** above 50,000. On-premise deployment included in the monthly fee.

## GTM channel and first buyer archetype
Channel: founder-led direct sales to the retention or customer-care lead at a Kuwait telecom operator, plus one local system integrator as an implementation partner for CRM write-back. First buyer archetype: Kuwait telecom operator.

## FDC creative asset idea
One-page brief text for the retention head: title "SAVE THE CALL, NOT THE REPORT". Top line: "Your churn report arrives after the subscriber decided." Three boxes: "Score every subscriber tonight", "Call HIGH first", "Give the agent one action". Footer: "Runs on your data. Shows its reasons. No diagnosis of revenue."

## Thinking skills (5)
Systems, Economic, Probabilistic, Constraint, Decision.

## Key insight
Retention teams do not lack churn data; they lack a ranked, explainable action list that fits inside one agent call, so the product should sell the action list, not the model.

## Decision
Ship a three-band, explainable scorecard with one action per subscriber and hide the raw probability behind band and drivers until pilot calibration exists.

## Risk killed
The risk of a black-box model that agents ignore is killed by returning the top three drivers and one plain-language action with every score.

## Status
PASS. Prototype and tests run locally with `python3 -m unittest discover -s tests -t .` in the repo root.
