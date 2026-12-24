# Data manifest: t3-day04

All files in this folder are real data from the named public datasets. No simulated rows.

| File | Source dataset | Real rows read | Rows in full file | How it was made |
|---|---|---|---|---|
| `telco_slice.csv` | Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns | 150 | 7,043 | First 150 data rows of `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the public zip `https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn`, read 2026-12-24 |
| `hotel_slice.csv` | Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019, 119,390 rows, 32 columns | 150 | 40,060 Resort Hotel rows (119,390 all hotels) | First 150 rows where `hotel == "Resort Hotel"` from `hotel_bookings.csv` in the public zip `https://www.kaggle.com/api/v1/datasets/download/jessemostipak/hotel-booking-demand`, read 2026-12-24 |
| `cxr_slice_features.csv` | Kaggle Chest X-Ray Images (Pneumonia), Paul Mooney, 5,856 images | 24 images (12 NORMAL, 12 PNEUMONIA, test split) | 5,856 images | Header fields only (width, height, components, precision, file bytes, bytes per pixel) from 24 real JPEGs range-fetched from the public zip `https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/chest-xray-pneumonia`, read 2026-12-24. Image bytes are not stored in this repo. |

## Notes
- `cxr_slice_features.csv` has no pixel data and no diagnosis label used at runtime. The folder label column (`split_label`) exists only because the source dataset is organised by folder; FILMGATE never reads it.
- Full-data checks run during build (not committed):
  - Telco Customer Churn: 7,043 rows, 1,869 churned, base rate 26.5%. Contract mix: Month-to-month 42.7% churn, One year 11.3%, Two year 2.8%.
  - Hotel Booking Demand: 119,390 rows, 44,224 cancelled, base rate 37.0%. Resort Hotel: 40,060 rows, 27.8% cancel. Deposit type "Non Refund": 14,494 of 14,587 cancelled (99.4%), a source-file quirk noted in the SUITEGUARD PRD.
  - Chest X-Ray slice: all 24 real test images returned PASS from the FILMGATE gate (0 REVIEW, 0 REFUSE). The gate is calibrated to this slice, so this is not an accuracy claim.
- Rebuild with `python3 scripts/fetch_datasets.py --out data/full`.
- SHA256 of committed slices is printed in the README.
