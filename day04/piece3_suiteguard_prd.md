# Piece 3 PRD: SUITEGUARD

- **Name:** SUITEGUARD
- **Track / Piece:** Track 3 (AI-First Product Manager), Day 4, Piece 3
- **Industry (primary):** Resorts
- **Country buyer:** Monaco
- **Buyer archetype:** Monaco resort revenue manager
- **Product type (rotation):** yacht/hotel/resort AI
- **Dataset used:** Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019, 119,390 rows, 32 columns. Resort Hotel subset: 40,060 rows, 27.8% cancel. Repo slice: first 150 real Resort Hotel rows (`data/hotel_slice.csv`).

## Problem
A Monaco resort sells a small number of high-value rooms far in advance. Revenue managers deliberately overbook a little to cover expected cancellations, but the buffer is set by feel and revisited only when a night looks full or a guest is walked. Reservations also differ widely in cancel risk: long-lead online agency bookings, group blocks, and repeat-cancel guests behave differently from short-lead direct bookings. The revenue team needs two things it does not have today: a per-booking cancel risk band with a suggested action, and a per-arrival-date expected cancellation count so the buffer is a number, not a habit.

## Buyer
The buyer is the director of revenue or the general manager of a Monaco resort. The user is the revenue manager and the reservations supervisor. Monaco is chosen because resort room stock is small, nightly value is high, and a single overbooking mistake becomes a reputation event; this makes a conservative, auditable buffer tool easy to justify. Industry is Resorts, not Hotel, to keep this piece separate from the Day 1 hotel pricing product.

## Dataset
Only the allowed Kaggle Hotel Booking Demand dataset is used. Full file: 119,390 rows, 44,224 cancelled, 37.0% cancel. The module trains on Resort Hotel rows only (40,060 rows, 27.8% cancel) and the committed slice has 150 real Resort Hotel rows. Lead time is a strong real signal: 0-7 days cancel at 9.6%, 181+ days at 57.0%. Groups cancel at 61.1%, Direct at 15.3%. The source file has a known quirk: rows labelled deposit type "Non Refund" cancel 99.4% of the time (14,494 of 14,587). The model includes this field, so its coefficients reflect the quirk, and the PRD forbids using the model to recommend non-refundable deposits.

## AI feature
A smoothed naive-Bayes additive log-odds cancellation scorecard over market segment, deposit type, customer type, lead-time band, special-request band, and previous-cancellation band. Output is HIGH (0.50 or above), MID (0.25 to 0.50), or LOW (below 0.25), with the top three drivers and one action per band. For HIGH, the action is "release room and resell" (keep the booking, flag the room for resale); for MID, hold one night deposit; for LOW, confirm as booked. `overbooking_buffer` sums probabilities for one arrival date and returns the floored expected cancellation count as the suggested buffer.

## Prototype
`t3d4/suiteguard.py` plus `t3d4/cli.py` (`suiteguard` and `buffer` commands). Input validation rejects unknown segments, negative or fractional lead times, and missing fields. Tests in `tests/test_suiteguard.py` train on the real 150-row Resort Hotel slice and run a real arrival-date buffer.

## PRD text
SUITEGUARD is an overbooking and deposit guard for a Monaco resort. It has two surfaces. The first is a booking scorer: when a reservation is created or changed, the service returns a cancel risk band, the three fields driving the score, and one reservation action. The second is a nightly buffer report: for each future arrival date, the service lists bookings, sums their cancellation probabilities, and suggests an overbooking buffer equal to the floored expected cancellations. The revenue manager sees the number and the bookings behind it, and can override.

The product works in band-first mode. Agents and the PMS only display HIGH, MID, and LOW. No booking is blocked without a human. A HIGH booking stays in the book and its room is opened for resale; a MID booking gets a confirmation message with a one-night hold; a LOW booking is confirmed as booked. The thresholds (0.50 and 0.25) are product defaults to be re-tuned on the resort's own history during the pilot. As with any naive-Bayes scorecard, probabilities are ranking signals and may be overconfident; on the full Resort Hotel data a long-lead Online TA profile scores 0.5373, just inside HIGH. The pilot therefore measures agreement between band and actual cancellation on the resort's own archive before buffer numbers are trusted.

Two risks get explicit product treatment. First, the source dataset's "Non Refund" quirk means the model will score non-refund rows as near-certain cancellations; the PRD bans any automated recommendation to switch guests to non-refundable deposits, and keeps deposit choice entirely human. Second, the model uses only booking descriptors; it has no weather, event, or flight data, so the report states that local events are not in the score.

The pilot is one resort, one arrival season, shadow mode for four weeks. Success means the revenue manager uses the nightly buffer report daily and accepts the band ranking on a back-test of last season's bookings.

## Pricing (EUR)
Proposed list prices for this product proof, not observed market prices: **EUR 9,000** one-time setup and back-test with the resort's own archive; **EUR 1,500 per month** per property including nightly buffer reports; **EUR 2,500 per month** for multi-property groups. 14-day shadow pilot at no fee.

## GTM channel and first buyer archetype
Channel: direct outreach to Monaco resort revenue directors, plus one hospitality PMS or revenue-management reseller that already sells to independent luxury properties. First buyer archetype: Monaco resort revenue manager.

## FDC creative asset idea
Poster text, portrait one-page: title "EVERY RELEASED ROOM IS A SAVED NIGHT". Line: "Set tonight's overbooking buffer from tonight's bookings, not from memory." Three numbers as placeholders only, filled by the buyer's own report: "Risk bands. Buffer per night. One action per booking." Footer: "Bug in the source data: Non Refund cancels 99.4%. We never auto-recommend it."

## Thinking skills (5)
Economic, Decision, Sequential, Constraint, Lateral.

## Key insight
Overbooking is a buffer decision for one arrival date, not a guess about one booking, so the product should sum scored cancel risk per night and floor it.

## Decision
Keep every booking in the book and change only the buffer and the deposit conversation, never auto-cancel a reservation.

## Risk killed
The "non-refundable equals safe" risk is killed by exposing the 99.4% source-file quirk and banning any automatic non-refundable deposit recommendation.

## Status
PASS. Prototype and tests run locally on the real 150-row Resort Hotel slice; full 40,060-row Resort Hotel check run during build (base cancel rate 27.8%).
