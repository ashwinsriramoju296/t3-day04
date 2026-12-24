# t3-day04: Track 3, Day 4 (AI-First Product Manager)

Day 4 rotation A catch-up. Three product proofs for three industries and three countries. Day 1 products (RIGPULSE, PNEUMOFLAG, RATEKEEPER) are not repeated.

| Piece | Product | Industry | Country | Dataset | Prototype |
|---|---|---|---|---|---|
| 1 | CHURNSIGNAL | Telecommunication | Kuwait | Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns | `t3d4/churnsignal.py` |
| 2 | FILMGATE | Medical AI | EU | Kaggle Chest X-Ray Images (Pneumonia), Paul Mooney, 5,856 images | `t3d4/filmgate.py` |
| 3 | SUITEGUARD | Resorts | Monaco | Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019, 119,390 rows, 32 columns | `t3d4/suiteguard.py` |

PRDs with Problem, Buyer, Dataset, AI feature, Prototype, Pricing, GTM, Key insight, Decision, Risk killed, Status: `day04/piece1_churnsignal_prd.md`, `day04/piece2_filmgate_prd.md`, `day04/piece3_suiteguard_prd.md`.

## What is real and what is not
- All dataset files in `data/` are real slices from the named public datasets (see `data/MANIFEST.md` for row counts, URLs, and build checks). No simulated rows are committed in t3-day04.
- FILMGATE reads a real 24-image test-split slice via HTTP range requests and commits only header features. It does not diagnose. No pneumonia label is used at runtime. Every response carries the refusal band.
- The CHURNSIGNAL and SUITEGUARD models are smoothed naive-Bayes scorecards. Their probabilities are ranking signals, not calibrated production probabilities.
- All prices are proposed list prices for these product proofs, not observed market prices.
- No client names, no client data, no invented links.

## Layout
```
t3d4/__init__.py
t3d4/churnsignal.py    CHURNSIGNAL (Kuwait telecom)
t3d4/filmgate.py       FILMGATE (EU imaging intake gate, no diagnosis)
t3d4/suiteguard.py     SUITEGUARD (Monaco resort)
t3d4/cli.py            CLI: churn, filmgate, suiteguard, buffer
tests/                 unittest suite (18 tests)
data/                  real dataset slices + MANIFEST.md
scripts/fetch_datasets.py  rebuild slices from public Kaggle URLs
day04/                 one PRD per piece
```

## Run
```
cd t3-day04
python3 -m unittest discover -s tests -t . -v
python3 -m t3d4.cli churn --data data/telco_slice.csv --customer '{"Contract":"Month-to-month","InternetService":"Fiber optic","PaymentMethod":"Electronic check","TechSupport":"No","OnlineSecurity":"No","PaperlessBilling":"Yes","tenure":2}'
python3 -m t3d4.cli filmgate --file scan.jpeg --reference data/cxr_slice_features.csv
python3 -m t3d4.cli suiteguard --data data/hotel_slice.csv --booking '{"market_segment":"Online TA","deposit_type":"No Deposit","customer_type":"Transient","lead_time":200,"total_of_special_requests":0,"previous_cancellations":0}'
python3 -m t3d4.cli buffer --data data/hotel_slice.csv --date 2015-07-01
```
Python 3.12, standard library only. No install step.

## Test result (real output, run 2026-12-24)
```
$ python3 -m unittest discover -s tests -t . 
----------------------------------------------------------------------
Ran 18 tests in 0.026s

OK
```

## Full-data checks run during build (not committed)
- Telco Customer Churn: 7,043 rows, 1,869 churned, base rate 26.5%. Month-to-month 42.7% vs Two year 2.8%.
- Hotel Booking Demand: 119,390 rows, 44,224 cancelled, base 37.0%. Resort Hotel subset 40,060 rows, 27.8% cancel. Deposit type "Non Refund" cancels 99.4% (source-file quirk).
- Chest X-Ray slice: 24 real test-split JPEGs read (12 NORMAL, 12 PNEUMONIA by folder). All 24 returned PASS from the FILMGATE gate. The reference is fitted to this slice, so this is not an accuracy claim.

## SHA256 of committed data slices
```
fde2973367e7a1cc5f35cdf1a67c6097a93dde3a55e2dc099174677ceff0ba8d  data/cxr_slice_features.csv
3822ddfe4c66a29c46d36d0436afebf9b184f8909f003e1c86c3b6160613de21  data/hotel_slice.csv
5cccfb7a97b0b1521265b41c900c67f743a2049b2b44a2bd5f6c1394675ab418  data/telco_slice.csv
```

## BLOCKED-TOOL
- None for t3-day04. All real datasets were fetched and the tests ran.
