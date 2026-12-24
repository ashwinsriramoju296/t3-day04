# Piece 2 PRD: FILMGATE

- **Name:** FILMGATE
- **Track / Piece:** Track 3 (AI-First Product Manager), Day 4, Piece 2
- **Industry (primary):** Medical AI
- **Country buyer:** EU
- **Buyer archetype:** EU teleradiology intake site (hospital imaging department or teleradiology service)
- **Product type (rotation):** bio instrumentation / medical AI tool
- **Dataset used:** Kaggle Chest X-Ray Images (Pneumonia), Paul Mooney, 5,856 images. Real slice read during build: 24 test-split JPEGs (12 NORMAL, 12 PNEUMONIA folder labels), fetched with HTTP range requests from the public zip. Header features are committed in `data/cxr_slice_features.csv`; image bytes are not committed.

## Problem
Chest X-ray files arrive at an imaging intake desk from many sources: outlying clinics, portable units, partner hospitals, and teleradiology clients. A share of files are the wrong form or quality: colour photographs of a film, 16-bit exports where a viewer expects 8-bit, tiny thumbnails, truncated uploads, or near-blank files. Someone notices these later, after the file has entered the worklist and a radiologist has opened it. The intake desk wants an automatic first check that returns a clear pass, review, or refuse decision on the file itself. It does not want a disease prediction, and it does not want a product that invites clinical trust it cannot support.

## Buyer
The buyer is the imaging informatics lead or teleradiology operations manager at an EU hospital group or teleradiology provider. The user is the intake technician or the PACS interface that receives the file. The product is bought as an intake quality gate, not as a diagnostic tool, so procurement sits with imaging IT and quality, not with the clinical AI committee. EU is the country label because the buyer set is cross-border teleradiology groups that route studies between member states.

## Dataset
Only the allowed Kaggle Chest X-Ray Images (Pneumonia) dataset by Paul Mooney (5,856 images) is used. The module reads 24 real test-split JPEGs by HTTP range request and stores only header-derived features (width, height, components, precision, file bytes, bytes per pixel). The folder labels NORMAL and PNEUMONIA exist in the source dataset and are recorded in the manifest for traceability only. FILMGATE never reads the label at inference and never outputs a disease class. Measured on the real slice: single-channel 8-bit JPEGs from 880x536 up to 2444x2155 pixels; bytes per pixel from 0.0627 to 0.1198 with median 0.1033.

## AI feature
An unsupervised intake anomaly gate. It parses the JPEG header without decoding pixels, checks file integrity (start and end markers, frame header), channel count, bit depth, minimum dimensions, aspect ratio, and the compression ratio (bytes per pixel). It computes a robust z-score (median and MAD) against the reference slice and maps the result to PASS, REVIEW, or REFUSE with reasons. Every response carries a refusal band: the product does not diagnose, triage disease, or classify pneumonia. On the 24 real slice images all 24 returned PASS, which is expected because the reference is fitted to that slice; this is not an accuracy claim.

## Prototype
`t3d4/filmgate.py` exposes `parse_jpeg_header`, `load_reference_bytes_per_pixel`, `robust_z`, and `analyze_jpeg`. `python3 -m t3d4.cli filmgate --file scan.jpeg --reference data/cxr_slice_features.csv` prints JSON. Tests in `tests/test_filmgate.py` use small synthetic JPEG-shaped byte strings, clearly marked synthetic, to hit PASS, REVIEW, REFUSE, and truncated-file paths.

## PRD text
FILMGATE is an intake quality gate for chest X-ray files. It answers one question: is this file fit to enter the imaging worklist? It sits between the upload endpoint (or a watched folder) and the PACS worklist. When a file arrives, FILMGATE reads the header, runs its checks, and returns one of three outcomes. PASS means the file looks like a normal grayscale radiograph form and can continue. REVIEW means a human should look before the file reaches a radiologist, for example low resolution or a compression ratio far from the reference. REFUSE means the file is corrupt, truncated, colour, wrong bit depth, or below the hard size floor, and it should be returned to the sender with a reason code.

The product has a hard boundary. It never decodes the image for clinical content and never returns a disease label, a probability of pneumonia, a heat map, or a triage priority. Every response includes the refusal band text so that no downstream system can present the output as a diagnosis. This boundary is a product feature, not a limitation to hide: it keeps the tool out of medical device diagnostic claims and keeps the buyer's clinical governance simple.

The first release targets three checks that intake staff already do by eye: file integrity, form (single-channel 8-bit, minimum size), and quality anomaly against a reference. The reference distribution is stored as a small CSV and can be re-fitted to the buyer's own accepted archive during onboarding. Thresholds are configurable constants in the module. The PRD requires logging of every REFUSE and REVIEW with a reason code so the intake lead can see which sender produces bad files.

The pilot ask is one intake site, one upload path, and four weeks of shadow mode where FILMGATE scores files but does not block them. Success means the intake lead agrees with the REFUSE and REVIEW decisions on a sample review and asks to switch from shadow to live. No clinical outcome claim is made or sold.

## Pricing (EUR)
Proposed list prices for this product proof, not observed market prices: **EUR 6,000** one-time setup and reference fitting per intake site; **EUR 1,200 per month** per intake site including up to 20,000 files per month; **EUR 0.05 per file** above that. No per-radiologist licence.

## GTM channel and first buyer archetype
Channel: partnership with PACS and teleradiology integration vendors in the EU, plus direct outreach at imaging informatics events where intake quality is a known operations topic. First buyer archetype: EU teleradiology intake site.

## FDC creative asset idea
One-page brief text for the imaging informatics lead: title "GATE THE FILE BEFORE THE READ". Line: "Bad files reach radiologists late and cost trust." Three boxes: "Integrity", "Form", "Anomaly". Bottom band in bold: "No diagnosis output. Ever. Refusal band on every call."

## Thinking skills (5)
Safety, Inversion, Probabilistic, Empathy, Systems.

## Key insight
Most intake failures are file-form and quality faults that a gate can catch before a radiologist opens the file, so the safest AI product here is a refusal-first gate that never says what disease is present.

## Decision
Ship only the three-band intake gate and refuse to build or sell any pneumonia classifier.

## Risk killed
The risk of a diagnostic false-negative claim is killed by refusing all diagnostic output and returning the refusal band on every response.

## Status
PASS. Prototype and tests run locally; real 24-image slice read from the dataset and all 24 scored PASS under the fitted reference.
