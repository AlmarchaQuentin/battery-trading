# Battery Trading – German Day-Ahead Power

**How much of a battery's day-ahead arbitrage value can a price forecast capture?**

![Python](https://img.shields.io/badge/Python-LightGBM%20·%20LEAR%20·%20SciPy-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Market](https://img.shields.io/badge/Market-DE--LU%2015--min%20DA-2E7D32)

![Battery arbitrage backtest dashboard](documentation/bess_dashboard.png)

---

## At a glance

- **Asset:** a configurable merchant battery (default 10 MW / 20 MWh) trading the German (DE-LU) day-ahead auction in 15-minute products following Europe's Oct 2025 SDAC 15-min MTU transition.
- **Set-up:** each day's schedule is locked at **11:00 CET on D−1** from a walk-forward price forecast (**LEAR + LightGBM ensemble** with quantile intervals and exact TreeSHAP attributions), then settled on realised clearing prices.
- **Benchmark:** the same sparse **MILP** dispatch engine run on actual prices (perfect foresight) defines the physical upper bound.
- **Result:** over a 363-day walk-forward backtest, the causal ensemble captures **93.1 %** of the perfect-foresight P&L, vs **91.0 %** for per-hour LEAR and **84.2 %** for a naive `D−1` forecast.

## Results

*Default asset (10 MW / 20 MWh), optimised (MILP) dispatch, 363 complete delivery days from 9 Oct 2025 to 8 Oct 2026 (including both 92-slot and 100-slot DST days). All parameters and models can be switched live in the dashboard.*

| Forecast model (locked at 11:00 CET D−1) | MAE (€/MWh) | RMSE (€/MWh) | Peak ≤ 1 h | Trough ≤ 1 h | MILP P&L (€k) | Share of hindsight captured |
|---|---:|---:|---:|---:|---:|---:|
| **Ensemble (LEAR + LightGBM)** | **14.34** | **26.32** | **73.7 %** | **72.3 %** | **€771k** | **93.1 %** |
| LightGBM (enhanced fundamentals) | 14.36 | 26.43 | 72.6 % | 71.5 % | €768k | 92.7 % |
| LEAR (per-hour LASSO benchmark) | 17.93 | 29.02 | 71.0 % | 69.0 % | €754k | 91.0 % |
| Naive: yesterday (`D−1`) | 30.14 | 48.61 | 55.6 % | 53.4 % | €698k | 84.2 % |
| Naive: last week (`D−7`) | 37.86 | 58.83 | 54.0 % | 52.9 % | €685k | 82.6 % |

### Key commercial & quantitative findings

- **Headline gross vs. realistic net P&L:** Gross DA revenue is **€771k** vs **€829k** perfect foresight (**€77.5k/MW/yr**, 1.41 cycles/day). At a realistic LFP cycling degradation of **€20/MWh**, net DA revenue drops ~18% to **€63.8k/MW/yr** (1.16 cycles/day).
- **Value of the Oct 2025 15-minute SDAC switch:** Comparing native 15-min MILP dispatch against hourly-averaged (60-min) prices shows **+11.1 %** extra perfect-foresight value (€829k vs €745k) and **+6.7 %** captured by the forecast (€771k vs €723k)—meaning **58.2 %** of the sub-hourly granularity bonus is captured while ~42% leaks to quarter-hourly ramp noise.
- **Duration sizing trade-off (at €20/MWh degradation):** Longer duration boosts revenue per kW and forecast capture (**1h:** €33.5/kW-yr, 90.4% capture → **2h:** €63.8/kW-yr, 93.2% → **4h:** €111.2/kW-yr, 95.2%) while compressing revenue per kWh of battery capex (€33.5 → €31.9 → €27.8/kWh-yr).
- **Uncertainty-aware quantile dispatch:** Using walk-forward `[q10, q90]` intervals to widen the internal MILP bid-ask spread (`α = 0.2–0.4`, at €20/MWh wear) reduces daily 5% CVaR tail losses by **24–52 %** and cuts cycling wear by **5–10 %** at < 0.9% P&L cost.
- **Exact TreeSHAP price drivers:** Residual load (`€23.3/MWh` mean `|SHAP|`, `−€64.7/MWh` on negative-price slots), renewable share of load (`−€20.8/MWh` pushing prices negative), and `D−2` thermal marginal costs (CCGT & coal SRMC) dominate price formation.

## How it works

```mermaid
flowchart LR
    A["ENTSO-E prices & TSO forecasts<br/>DE holidays · fuels & EUA (D-2)"] --> B["Feature engineering<br/>residual-load shape, ramps, SRMC"]
    B --> C["Walk-forward models (weekly refit)<br/>LEAR · LightGBM (q10/q50/q90) · Ensemble"]
    C --> D["Sparse MILP engine (HiGHS)<br/>binary exclusivity · √RTE · carry & CVaR"]
    D --> E["Streamlit<br/>dashboard"]
```

**1 · Price forecasting (`3_model/forecast_pipeline.py`).** Every week is forecast out-of-sample using strictly earlier data and features known before **11:00 CET on D−1**:

- **Calendar & German holidays:** quarter-hour, cyclical encodings, weekday, month, German public holidays, and bridge days.
- **TSO day-ahead fundamentals:** load, onshore/offshore wind, solar, renewable share, residual load, within-day residual-load rank/mean/std, and 1-hour intra-day ramps (computed strictly within delivery day `D`).
- **Thermal merit-order proxies:** CCGT and hard-coal short-run marginal cost (SRMC) and fuel-switch spreads computed from **D−2 lagged** TTF gas, API2 coal, and EUA carbon closes.
- **Lagged DA prices:** `D−1`, `D−2`, `D−3`, `D−7`, plus yesterday's spread and volatility (all cleared on or before `D−2`).
- **Models:** Per-hour **LEAR** (LASSO benchmark, Lago & Weron 2021), **LightGBM** (`L1` median + `q10`/`q90` quantiles + exact TreeSHAP), and a causal walk-forward **Ensemble**.

**2 · Battery dispatch (`4_battery_trading/bess.py`).** Plans each day twice on the exact same physical constraints—once on the forecast and once on actual prices:

- **Sparse MILP exclusivity:** binary mode variables (`scipy.optimize.milp`, HiGHS) strictly prohibit simultaneous charge and discharge during negative-price intervals.
- **Symmetric AC physics:** round-trip efficiency is split symmetrically ($\sqrt{\text{RTE}}$ on charge and discharge) with grid-side AC power limits $[0, P]$.
- **Optional overnight SoC carry & risk-averse dispatch:** toggleable midnight inventory carry (causal shadow continuation value + final-day liquidation) and quantile-based bid-ask widening (`α`).

| Parameter | Default | Range in the dashboard |
|---|---|---|
| Power | 10 MW AC | 1–500 MW |
| Duration | 2 h (20 MWh) | 0.5–4 h |
| Round-trip efficiency | 87 % (√RTE per leg) | 70–100 % |
| State-of-charge window | 10–90 % | any window |
| Cycles | ≤ 1.5 per day | 0.5–3 per day |
| Degradation cost | 0 €/MWh | 0–100 €/MWh |
| Dispatch rule | Optimised MILP (SciPy HiGHS) | or a simple one-cycle block rule |

## Dashboard

Six interactive tabs in [app.py](4_battery_trading/app.py):
1. **Performance & risk** — cumulative & monthly P&L, spread capture, daily 5% VaR/CVaR, drawdown, and market regime breakdown (Summer solar vs. Winter/Dunkelflaute vs. Negative-price days).
2. **Daily explorer** — quarter-hourly actual vs. forecast prices with 80% `[q10, q90]` bands, locked charge/discharge blocks, SoC trajectory, and TSO fundamental summary.
3. **15-min uplift & merchant sizing** — Oct 2025 15-min vs. 60-min uplift breakdown and interactive 1h / 2h / 4h merchant Capex/Opex/WACC valuation vs. German tolling floors.
4. **Dispatch timing** — charging/discharging hour histograms, seasonality, and slot overlap with hindsight.
5. **Forecast quality & SHAP** — full walk-forward model comparison table, exact TreeSHAP global & regime driver charts, hourly MAE profile, and range correlation.
6. **Data & method** — downloadable daily backtest results and full methodology notes.

## Quick start

This project uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible dependency management (`pyproject.toml` + `uv.lock`).

**Run the dashboard** (uses the precomputed walk-forward predictions in `3_model/`):

```bash
uv sync
cd 4_battery_trading
uv run python -m streamlit run app.py
```

*(Without `uv`: `pip install -r 4_battery_trading/requirements.txt && cd 4_battery_trading && streamlit run app.py`.)*

On Windows you can also double-click `run_app.bat`.

**Run the physics, DST & zero-leakage tests:**

```bash
uv run python -m pytest -v
```

**Rebuild the data and walk-forward models:**
1. Install the optional modelling dependencies: `uv sync --extra pipeline`.
2. Copy `.env.example` to `.env` and add your free ENTSO-E Transparency API key (`ENTSOE_API_KEY`).
3. Supply your local daily fuel/carbon file at `1_data_retrieval/historical_prices/bloomberg_data.xlsx` (excluded from Git for data-licensing compliance).
4. Run notebooks `1_` → `2_`, then run `uv run python 3_model/forecast_pipeline.py` (or `3_model/model.ipynb`).

## Repository structure

```
battery-trading/
├── 1_data_retrieval/     # ENTSO-E prices and TSO forecasts, fuel loader, price-shape analysis
├── 2_final_database/     # 15-minute training table builder (DST-safe, D-2 fuel lag)
├── 3_model/              # walk-forward LEAR / LightGBM / Ensemble / TreeSHAP pipeline & outputs
├── 4_battery_trading/    # sparse MILP battery engine (bess.py) and Streamlit dashboard (app.py)
├── tests/                # physics, negative-price exclusivity, carry, DST, and leakage checks
└── documentation/        # dashboard screenshot
```

## Limits

- **Day-ahead only:** intraday re-optimisation (IDA / continuous) and ancillary services (FCR, aFRR) are not yet modelled—these represent the remaining ~50–70% of a full German merchant BESS revenue stack.
- **TSO forecast revisions:** ENTSO-E Transparency `A01` day-ahead load/RES series reflect the final TSO day-ahead revision, which may include minor post-11:00 CET updates.
- **Costs & regulation:** degradation defaults to €0/MWh in the baseline (adjustable in the dashboard). New German BESS sites commissioned before Aug 2029 benefit from a 20-year grid-fee exemption under § 118 Abs. 6 EnWG; grid fees are excluded here.
- **Price-taker:** the battery is assumed not to move clearing prices, which holds at 10 MW but weakens at utility-scale fleet sizes.

## References

- Weron, R. (2014). *Electricity price forecasting: A review of the state-of-the-art with a look into the future.* International Journal of Forecasting. [Link](https://www.sciencedirect.com/science/article/pii/S0169207014001083)
- Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021). *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark.* Applied Energy. [Link](https://doi.org/10.1016/j.apenergy.2021.116983)
- Trebbien, J. et al. (2022). *Understanding electricity prices beyond the merit order principle using explainable AI.* [arXiv:2212.04805](https://arxiv.org/abs/2212.04805)

---

**Quentin Almarcha** · [LinkedIn](https://www.linkedin.com/in/quentinalmarcha/)
