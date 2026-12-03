# Battery Trading – German Day-Ahead Power

**How much of a battery's day-ahead arbitrage value can a price forecast capture?**

![Python](https://img.shields.io/badge/Python-LightGBM%20·%20SciPy-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Market](https://img.shields.io/badge/Market-DE--LU%20day--ahead-2E7D32)

![Battery arbitrage backtest dashboard](documentation/bess_dashboard.png)

---

## At a glance

- **Asset:** a configurable merchant battery (default 10 MW / 20 MWh) trading the German (DE-LU) day-ahead auction in 15-minute products. Size, duration, efficiency and cycling limits can all be changed in the dashboard.
- **Set-up:** each day's schedule is locked at **11:00 CET on D-1** from a LightGBM price forecast, then settled on the actual clearing prices
- **Benchmark:** the same dispatch rule run on actual prices (perfect foresight) gives the maximum achievable P&L
- **Result:** over a 363-day walk-forward backtest, the forecast captures **92.2 %** of the perfect-foresight P&L, vs **84.2 %** for a naive forecast

## Results

*Default asset (10 MW / 20 MWh), optimised (MILP) dispatch, 363 complete delivery days from 9 Oct 2025 to 8 Oct 2026 (including both 92-slot and 100-slot DST days). Other configurations can be tested in the dashboard.*

| Forecast used to lock the schedule | Share of perfect-foresight P&L captured |
|---|---|
| **LightGBM** | **92.2 %** |
| Naive: yesterday's prices | 84.2 % |
| Naive: last week's prices | 82.6 % |

- **P&L:** €764k for the locked schedule vs €829k with perfect foresight, about **€77k per MW per year**, at 1.41 cycles a day
- **Forecast accuracy:** MAE of **14.8 €/MWh**, vs 30.1 for yesterday's prices. The daily peak is found within one hour on **73 %** of days, vs 56 %.

| Forecast | MAE (€/MWh) | RMSE (€/MWh) | Daily peak within 1 h | Daily trough within 1 h |
|---|---|---|---|---|
| **LightGBM** | **14.8** | **26.5** | **73 %** | **70 %** |
| Naive: yesterday | 30.1 | 48.6 | 56 % | 53 % |
| Naive: last week | 37.9 | 58.8 | 54 % | 53 % |

P&L is gross of battery degradation and German grid fees (see [Limits](#limits)).

## How it works

```mermaid
flowchart LR
    A["ENTSO-E prices<br/>TSO load & RES forecasts<br/>gas · coal · carbon (D-2)"] --> B["Training table<br/>15-min, 2 years"]
    B --> C["LightGBM forecast<br/>walk-forward, weekly refit"]
    C --> D["Battery engine (MILP)<br/>forecast vs perfect foresight"]
    D --> E["Streamlit<br/>dashboard"]
```

**1 · Price forecast.** LightGBM predicts the 15-minute DE-LU day-ahead price using inputs known ahead of the 11:00 CET D-1 lock:

- calendar: quarter-hour, weekday, month
- TSO day-ahead forecasts: load, onshore wind, offshore wind, solar, residual load
- recent prices: yesterday, same day last week, yesterday's mean, min and max
- fuels and carbon: TTF gas, API2 coal, EUA (daily closes strictly lagged by 2 calendar days, `D-2`, to prevent look-ahead bias)

The backtest is walk-forward. Every week is forecast by a model trained only on earlier data.

**2 · Battery dispatch.** The engine ([`bess.py`](4_battery_trading/bess.py)) plans each day twice with the same rule: once on the forecast (the locked schedule) and once on actual prices (perfect foresight). Both schedules are settled on actual prices, so their ratio isolates the cost of forecast error.

- **MILP exclusivity:** binary mode variables prevent simultaneous charging and discharging during negative-price periods.
- **Symmetric AC physics:** round-trip efficiency is split symmetrically ($\sqrt{\text{RTE}}$ on charge and discharge) with grid-side AC power limits $[0, P]$.

Every parameter is adjustable in the dashboard:

| Parameter | Default | Range in the dashboard |
|---|---|---|
| Power | 10 MW | 1–500 MW |
| Duration | 2 h (20 MWh) | 0.5–4 h |
| Round-trip efficiency | 87 % (√RTE per leg) | 70–100 % |
| State-of-charge window | 10–90 % | any window |
| Cycles | ≤ 1.5 per day | 0.5–3 per day |
| Degradation cost | 0 €/MWh | 0–100 €/MWh |
| Dispatch rule | Optimised MILP (SciPy HiGHS) | or a simple one-cycle block rule |

## Dashboard

- **Size and configure the battery:** power, duration, efficiency, state-of-charge window, cycles and degradation cost. The whole backtest reruns with the new settings.
- **Choose the dispatch rule and the period**
- **Five tabs:** performance, daily explorer, dispatch timing, forecast quality, data & method

## Quick start

This project uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible dependency management (`pyproject.toml` + `uv.lock`).

**Run the dashboard** (uses the backtest already saved in `3_model/`):

```bash
uv sync
cd 4_battery_trading
uv run python -m streamlit run app.py
```

*(Without `uv`: `pip install -r 4_battery_trading/requirements.txt && cd 4_battery_trading && streamlit run app.py`.)*

On Windows you can also double-click `run_app.bat`.

**Run the physics & leakage tests:**

```bash
uv run python -m pytest
```

**Rebuild the data and the model:**
1. Sync with the optional data/modelling dependencies: `uv sync --extra pipeline`.
2. Copy `.env.example` to `.env` and add your free ENTSO-E Transparency API key (`ENTSOE_API_KEY`).
3. Supply your local daily fuel/carbon file at `1_data_retrieval/historical_prices/bloomberg_data.xlsx` (excluded from Git for data-licensing compliance).
4. Run the notebooks in folder order (`1_` → `3_`).

## Repository structure

```
battery-trading/
├── 1_data_retrieval/     # ENTSO-E prices and TSO forecasts, fuel loader, price-shape analysis
├── 2_final_database/     # 15-minute training table builder (DST-safe, D-2 fuel lag)
├── 3_model/              # LightGBM walk-forward backtest and out-of-sample predictions
├── 4_battery_trading/    # sparse MILP battery engine (bess.py) and Streamlit app
├── tests/                # physics, negative-price exclusivity, DST, and leakage checks
└── documentation/        # dashboard screenshot
```

## Limits

- **Day-ahead only:** intraday trading and balancing services (FCR, aFRR) are not modelled. They are the natural next layers.
- **TSO forecast revisions:** ENTSO-E Transparency `A01` day-ahead load/RES series reflect the final TSO day-ahead revision, which may include minor post-11:00 CET updates.
- **Costs:** degradation is set to 0 by default (adjustable in the dashboard; realistic €15–25/MWh cycling wear reduces net revenue by ~15–22%) and grid fees are not included.
- **No overnight inventory:** the battery starts and ends every day at the bottom of its state-of-charge window.
- **Price-taker:** the battery is assumed not to move the clearing price. This holds at the default size but becomes less realistic for very large assets.

## References

- Weron, R. (2014). *Electricity price forecasting: A review of the state-of-the-art with a look into the future.* International Journal of Forecasting. [Link](https://www.sciencedirect.com/science/article/pii/S0169207014001083)
- Trebbien, J. et al. (2022). *Understanding electricity prices beyond the merit order principle using explainable AI.* [arXiv:2212.04805](https://arxiv.org/abs/2212.04805)

---

**Quentin Almarcha** · [LinkedIn](https://www.linkedin.com/in/quentinalmarcha/)
