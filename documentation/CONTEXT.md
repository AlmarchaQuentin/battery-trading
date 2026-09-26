# Locked context — German BESS day-ahead thesis

This file is the source of truth for decisions. The learning document is [`comprendre-le-projet.html`](comprendre-le-projet.html). [`Project.txt`](Project.txt) is superseded (1 MW, four zones, 88% RTE, SoC 5–95%). Do not follow it.

**People.** Quentin Almarcha (SKEMA PGE × MSc FMI; Gunvor power/gas internships) and Sefkann Odic (TBS Barcelona, finance). English in the briefing and in this repo. No public mention of third-party GitHub/products.

**Working rule.** Thesis and data before any app. No optimiser, no dashboard scaffold, no vibe-coding until Step 1 in [`STEPS.md`](STEPS.md) is signed off.

---

## Research question

After **round-trip efficiency, usable SoC, cycling and degradation** are enforced, how much of the feasible **DE_LU** day-ahead energy-arbitrage value of a **10 MW / 20 MWh** battery remains — and what share of that bound is captured when the schedule is locked at **11:00 CET**, before prices are known?

| Layer | Meaning |
|---|---|
| **Bound** | Optimal DA dispatch on *realised* prices, physical constraints held. €/kW-year and €/kWh-year. |
| **Capture** | Same optimiser, prices *forecast* at 11:00. Capture = desk P&L / bound. |

Not market alpha: 10 MW is a **price-taker**. Wording is academic / interview, not “a trader”.

---

## Asset (v1)

Generic **merchant lithium-ion** site (not a named OEM). AC-side, warranty-type numbers.

| Spec | Value | Why |
|---|---|---|
| Power / energy | **10 MW / 20 MWh (2 h)** | Real merchant size; still a price-taker on DE_LU. Worked examples scale ×10 from 1 MW. |
| Duration cases | **1 h (10 MWh)** and **4 h (40 MWh)** | Investment trade-off: €/kW-year vs €/kWh-year move opposite ways. |
| RTE | **87% AC–AC** | Grid meter (cells + PCS + transformer + aux). Split √0.87 on each leg. Not cell-only ~95%. |
| Usable SoC | **10–90%** | 16 MWh usable on the 2 h pack. Not 0–100%. |
| Throughput | **1.5 equivalent full cycles / day** | 24 MWh discharged/day on the 2 h pack. Throughput, not number of starts. |
| Degradation | **€/MWh discharged** from residual replacement capex to ~70–80% SoH | Not a round invented fee. |
| Modes | Never simultaneous charge and discharge | Stops the negative-price “burn through losses” cheat. Needs a binary. |
| Inventory | **Overnight SoC carry** | No forced 50% (or empty) at midnight. |

Auxiliary load is inside the 87% RTE, not a separate MW drain. German **grid fees** stay **outside** the optimiser and are named as a haircut (not silently zero).

---

## Market and clock (v1)

- **One country, one zone:** DE_LU (not “DE”). Austria left October 2018 → sample **from 2019**.
- **One product:** day-ahead energy via **EPEX / SDAC**. One price per MTU for the zone.
- **Desk clock:** 11:00 CET bids (forecast) → 12:00 gate → ~12:40 clearing (book marked). Bound uses realised prices after 12:40.
- **MTU:** hourly until delivery 30 Sep 2025; **15-min (96 prices)** from delivery **1 Oct 2025**. Compare native 15-min optimisation vs the same day averaged to hourly (proxy, not a counterfactual hourly auction).
- **Out of v1:** German ID (auction then continuous), FCR, aFRR, mFRR, imbalance (AEP). Architecture should still allow stacking later, in that order: **DE ID → FCR/aFRR → AEP**. ID trades *around* the DA schedule; hindsight AEP is leakage.

---

## Data contract

| Item | Lock |
|---|---|
| Prices | ENTSO-E Transparency **A44**, bidding zone **DE_LU**, native resolution + hourly mean after 1 Oct 2025 |
| Access | Free ENTSO-E token; fallback **Energy-Charts** Germany (no key) |
| 11:00 features | German TSO **day-ahead forecasts** of load and RES, morning weather, DA prices through yesterday, calendar / lags |
| Forbidden | Delivery-day actuals of wind, load, or tomorrow’s price |
| Validation | **Walk-forward only** — no leakage |

Sanity: on **1 h / 1 cycle**, bound should track the day’s high–low when the trough comes before the peak. Forecast quality is mostly **when** trough and peak sit, not the level (clearing sets the level).

---

## What the dashboard will show (later)

1. P&L of 10 MW / 20 MWh on DE_LU — €/kW-year and €/kWh-year by year; 1 h and 4 h cases
2. Capture (11:00 book / bound) next to timing error
3. Physics: cycles, wear, carried SoC; show if throughput or DoD binds
4. 15-min native vs hourly-averaged
5. Daily tape: price, bids, bound vs desk SoC; a negative-price DE day must be tellable
6. High–low check on 1 h / 1 cycle

---

## Vocabulary

- Battery physics: HTML section **Battery terms**.
- Market names (EPEX, TSO, SDAC, …): HTML **Appendix**.
- DA and shorter European markets: [`european-power-markets.html`](european-power-markets.html).
- Do not re-explain those in code comments at novel length; point here or to the HTML.

---

## Explicitly not this project (v1)

- Beating the market / claiming alpha
- Neural net for show (first a readable forecast)
- Four countries, France/TURPE, or mixing zones
- Silent zero grid fees
- Optimising imbalance with hindsight
- Citing or depending on a public third-party BESS GitHub in the briefing or README
