# Project steps

Tick boxes here when a step is done. **Do not start a later step until the gate above it is signed.** Update the “Now” line every time the status changes.

**Now:** Session paused after Step 0. Resume here: Step 1 (sign-off with Sefkann). Do not scaffold code.

How to open the briefing: double-click [`comprendre-le-projet.html`](comprendre-le-projet.html), or serve the folder and open it in a browser.

---

## 0. Briefing (learning doc)

Gate: both of you can explain bound vs capture, the asset sheet, and the 11:00 clock without notes.

- [x] Research question at the top (bound vs capture)
- [x] Germany only (DE_LU), DA in v1
- [x] Asset 10 MW / 20 MWh, 1 h and 4 h cases
- [x] Battery terms (RTE, SoC, cycling, degradation, mutex, overnight)
- [x] Markets, desk clock, worked day, pitfalls, bound vs capture chart
- [x] Later stacking (ID → FCR/aFRR → AEP) named, not in v1 P&L
- [x] Data contract sketched (A44, 11:00 features, walk-forward)
- [x] Dashboard page list (no app yet)
- [x] Appendix of market names (EPEX, TSO, …)
- [x] English; no “a trader”; no interview-lines dump; no third-party GitHub in the HTML
- [x] Separate primer: DA and shorter European markets (`european-power-markets.html`)

---

## 1. Sign-off

Gate: this folder is the repo of record; CONTEXT.md matches what you still believe.

- [ ] Quentin and Sefkann have read the HTML together
- [ ] [`CONTEXT.md`](CONTEXT.md) still matches the briefing (edit CONTEXT if you change a lock)
- [ ] Explicit go-ahead to start **data**, not the optimiser

---

## 2. Version control

Gate: history lives in git; secrets never committed.

- [x] Local git history started (`main`)
- [ ] Remote when you choose (not before; nothing has been pushed)
- [ ] `.env` / ENTSO-E token stay untracked

---

## 3. Data contract, on disk

Gate: one series, one zone, dates and resolution written down in code or a notebook — still no MILP.

- [ ] ENTSO-E token (free) stored locally, not in git
- [ ] Download **A44** DE_LU day-ahead prices, **2019+**
- [ ] Native resolution kept; after 1 Oct 2025 also an hourly mean of the 15-min series
- [ ] Energy-Charts Germany fallback documented and tested
- [ ] Inventory of 11:00 features: TSO load/RES **forecasts**, morning weather, lagged DA, calendar

---

## 4. Data-trust checks

Gate: all checks green before `model.py` exists.

- [ ] Zone is DE_LU, not a retired DE+AT series; sample starts 2019
- [ ] No duplicate timestamps; timezone explicit (CET/CEST vs UTC)
- [ ] 15-min MTU starts at delivery 1 Oct 2025, not a random date
- [ ] Missing hours counted and handled (not silently interpolated into the bound)
- [ ] 11:00 feature set cannot see delivery-day actuals (leakage test)
- [ ] Walk-forward split rule written before any forecast fit

---

## 5. Bound (omniscient DA MILP)

Gate: physical DA value exists and is explainable on a negative-price day.

- [ ] MILP: 87% AC–AC, SoC 10–90%, 1.5 EFC/day, wear €/MWh, no simultaneous C/D, overnight carry
- [ ] Tests: negative-price mutex; cycle cap binds; SoC band; overnight inventory
- [ ] Tables: €/kW-year and €/kWh-year by year; 1 h / 2 h / 4 h
- [ ] Sanity: 1 h / 1 cycle vs daily high–low when trough is first
- [ ] 15-min native vs hourly-averaged (proxy labelled as such)

---

## 6. Capture (11:00 bid)

Gate: desk P&L is the same optimiser on a forecast, marked at clearing.

- [ ] Forecast uses only 11:00 information
- [ ] Schedule locked → orders; mark at realised DA prices
- [ ] Capture = desk P&L / bound
- [ ] Show timing error (when trough/peak sit), not only RMSE on the level

---

## 7. Dashboard

Gate: pages map 1:1 to the six exhibits in CONTEXT.md. No extra product chrome.

- [ ] P&L of the 10 MW / 20 MWh
- [ ] Capture vs bound
- [ ] Physics (cycles, wear, carried SoC)
- [ ] 15-minute comparison
- [ ] Daily tape (including a negative DE day)
- [ ] High–low check

---

## 8. Later (not v1)

Do not pull these into v1 P&L.

- [ ] German intraday around the DA schedule
- [ ] German FCR, then aFRR
- [ ] German imbalance (AEP) as a real-time rule only — never hindsight optimisation

---

## Closing a work session

1. `CONTEXT.md` still matches what you believe.
2. The **Now** line above is the resume point for the next chat.
3. Working tree committed (or you know what you left dirty).
4. Stop any local HTML server. Safe to close Cursor chat.

---

## Log

| Date | What changed |
|---|---|
| 2026-09-19 | Briefing locked: DE_LU, 10 MW / 20 MWh, two-layer thesis, battery glossary, appendix. CONTEXT + STEPS written. No code yet. |
| 2026-09-19 | Session close: local git snapshot; next action is Step 1 sign-off. |
| 2026-09-21 | Added `european-power-markets.html` (DA → IDA → continuous → balancing → imbalance). Thesis lock unchanged. |
| 2026-09-21 | Primer: interactive worked 15 min on DE_LU (10 MW BRP, clickable SIDC book, running tape). Still education, not v1 code. |
