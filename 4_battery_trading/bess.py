"""Backtest engine for a stand-alone BESS trading the DE-LU day-ahead auction.

Each delivery day is scheduled twice with the same rule:
  * forecast strategy   -> schedule built on the model forecast, settled on actual prices
  * perfect foresight   -> schedule built on actual prices, settled on actual prices
The ratio of the two PnLs is the share of the available spread the forecast captured.

Conventions
  * 15-minute products (DT = 0.25 h), power in MW (grid-side AC), energy in MWh, prices in EUR/MWh.
  * Round-trip efficiency is split symmetrically on charge and discharge legs:
    eta_c = eta_d = sqrt(rte). Grid-side charging power c_t <= P stores eta_c * c_t * DT;
    grid-side discharging power d_t <= P withdraws (d_t / eta_d) * DT from storage.
  * State of charge is kept between `soc_min` and `soc_max` of nameplate energy.
    By default each day starts and ends at `soc_min`; when `carry_soc=True`, inventory carries
    across midnight using a causal continuation shadow value (and liquidates on the final day).
  * Simultaneous charge and discharge is strictly prohibited (binary mode variables in MILP),
    preventing unphysical energy-burning arbitrage during negative-price periods.
  * Optional uncertainty-aware dispatch widens the internal bid-ask spread using forecast
    quantiles [q10, q90] scaled by `risk_aversion` in [0, 1].
  * One equivalent full cycle = discharging the usable energy (soc_max - soc_min) from storage once.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

DT = 0.25  # hours per settlement period

BLOCK = "block"
OPTIMISED = "milp"


@dataclass(frozen=True)
class BESS:
    power_mw: float = 10.0
    energy_mwh: float = 20.0
    rte: float = 0.87
    degradation_eur_mwh: float = 0.0  # cost per MWh discharged to the grid
    cycles_per_day: float = 1.5
    soc_min: float = 0.10
    soc_max: float = 0.90

    @property
    def eta(self) -> float:
        """Symmetric one-way charge/discharge efficiency: sqrt(rte)."""
        return float(np.sqrt(self.rte))

    @property
    def duration_h(self) -> float:
        return self.energy_mwh / self.power_mw

    @property
    def usable_mwh(self) -> float:
        return self.energy_mwh * (self.soc_max - self.soc_min)

    @property
    def charge_block_slots(self) -> int:
        """Quarter-hours needed to fill usable energy at full grid-side AC power."""
        return max(1, int(np.ceil(self.usable_mwh / (self.eta * self.power_mw * DT) - 1e-9)))

    @property
    def charge_block_power(self) -> float:
        """Constant grid-side AC power (<= power_mw) filling usable energy in charge_block_slots."""
        return self.usable_mwh / (self.charge_block_slots * self.eta * DT)

    @property
    def discharge_block_slots(self) -> int:
        """Quarter-hours needed to empty usable energy at full grid-side AC power."""
        return max(1, int(np.ceil((self.eta * self.usable_mwh) / (self.power_mw * DT) - 1e-9)))

    @property
    def discharge_block_power(self) -> float:
        """Constant grid-side AC power (<= power_mw) emptying usable energy in discharge_block_slots."""
        return (self.eta * self.usable_mwh) / (self.discharge_block_slots * DT)


# ---------------------------------------------------------------- data

def load_backtest(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["timestamp_berlin"], utc=True).dt.tz_convert("Europe/Berlin")
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("ts").reset_index(drop=True)
    df["hour"] = df["ts"].dt.hour + df["ts"].dt.minute / 60

    # expected quarter-hours per local day: 92 / 96 / 100 depending on DST
    days = pd.Series(df["date"].unique())
    start = days.dt.tz_localize("Europe/Berlin")
    end = (days + pd.Timedelta(days=1)).dt.tz_localize("Europe/Berlin")
    expected = pd.Series(((end - start).dt.total_seconds() / 900).astype(int).values, index=days)
    counts = df.groupby("date").size()
    df["complete_day"] = df["date"].map(counts == expected.reindex(counts.index))
    return df


# ---------------------------------------------------------------- strategies

def block_schedule(signal: np.ndarray, bess: BESS, always_trade: bool = False):
    """Cheapest contiguous block to charge, most expensive later block to discharge (one cycle)."""
    T = len(signal)
    n_c, P_c = bess.charge_block_slots, bess.charge_block_power
    n_d, P_d = bess.discharge_block_slots, bess.discharge_block_power
    charge, discharge = np.zeros(T), np.zeros(T)
    if T < n_c + n_d:
        return charge, discharge

    w_c = np.convolve(signal, np.ones(n_c), "valid")
    w_d = np.convolve(signal, np.ones(n_d), "valid")

    best_value, best = -np.inf, None
    i_min = 0
    for j in range(n_c, len(w_d)):
        k = j - n_c
        if w_c[k] < w_c[i_min]:
            i_min = k
        value = DT * (P_d * w_d[j] - P_c * w_c[i_min])
        if value > best_value:
            best_value, best = value, (i_min, j)

    expected_pnl = best_value - bess.degradation_eur_mwh * (bess.eta * bess.usable_mwh)
    if expected_pnl <= 0 and not always_trade:
        return charge, discharge

    assert best is not None
    i, j = best
    charge[i:i + n_c] = P_c
    discharge[j:j + n_d] = P_d
    return charge, discharge


def milp_schedule(
    signal: np.ndarray,
    bess: BESS,
    init_soc_above_min: float = 0.0,
    terminal_value_eur_mwh: float | None = None,
    charge_signal: np.ndarray | None = None,
    discharge_signal: np.ndarray | None = None,
    horizon_cycles_scale: float = 1.0,
):
    """Profit-maximising quarter-hourly schedule via sparse MILP (HiGHS).

    Variables (length 4*T):
      c[0..T-1] : grid-side AC charge power in [0, P]
      d[0..T-1] : grid-side AC discharge power in [0, P]
      s[0..T-1] : stored energy above soc_min at end of slot t in [0, E_usable]
      u[0..T-1] : binary mode variable (1 = charging permitted, 0 = discharging permitted)
    """
    T = len(signal)
    P, E, eta = bess.power_mw, bess.usable_mwh, bess.eta
    zeros = np.zeros(T)
    if T == 0 or P <= 0 or E <= 0:
        return zeros.copy(), zeros.copy()

    c_sig = signal if charge_signal is None else charge_signal
    d_sig = signal if discharge_signal is None else discharge_signal
    s_init = float(np.clip(init_soc_above_min, 0.0, E))

    # Minimise net grid purchase cost + degradation cost on grid-side discharge
    c_obj = np.concatenate([
        DT * c_sig,
        DT * (bess.degradation_eur_mwh - d_sig),
        np.zeros(2 * T),
    ])
    if terminal_value_eur_mwh is not None:
        # Credit stored energy left at horizon end (EUR per MWh stored inside cells)
        c_obj[3 * T - 1] = -float(terminal_value_eur_mwh)

    idx = np.arange(T)

    # 1. SoC dynamics (T equalities): s[t] - s[t-1] - DT*eta*c[t] + (DT/eta)*d[t] = s_init if t=0 else 0
    dyn_rows = np.concatenate([idx, idx[1:], idx, idx])
    dyn_cols = np.concatenate([2 * T + idx, 2 * T + idx[:-1], idx, T + idx])
    dyn_vals = np.concatenate([
        np.ones(T),
        -np.ones(T - 1),
        np.full(T, -DT * eta),
        np.full(T, DT / eta),
    ])
    A_dyn = sparse.csc_matrix((dyn_vals, (dyn_rows, dyn_cols)), shape=(T, 4 * T))
    dyn_rhs = np.zeros(T)
    dyn_rhs[0] = s_init

    # 2. Exclusivity constraints (2*T inequalities):
    #    c[t] - P * u[t] <= 0
    #    d[t] + P * u[t] <= P
    ex_c = sparse.csc_matrix(
        (np.concatenate([np.ones(T), np.full(T, -P)]), (np.concatenate([idx, idx]), np.concatenate([idx, 3 * T + idx]))),
        shape=(T, 4 * T),
    )
    ex_d = sparse.csc_matrix(
        (np.concatenate([np.ones(T), np.full(T, P)]), (np.concatenate([idx, idx]), np.concatenate([T + idx, 3 * T + idx]))),
        shape=(T, 4 * T),
    )

    # 3. Cycle throughput cap: sum_t (DT / eta) * d[t] <= cycles_per_day * horizon_cycles_scale * E
    cyc_row = sparse.csc_matrix(
        (np.full(T, DT / eta), (np.zeros(T, dtype=int), T + idx)),
        shape=(1, 4 * T),
    )

    A = sparse.vstack([A_dyn, ex_c, ex_d, cyc_row], format="csc")
    lb = np.concatenate([dyn_rhs, np.full(2 * T, -np.inf), [-np.inf]])
    ub = np.concatenate([dyn_rhs, np.zeros(T), np.full(T, P), [E * bess.cycles_per_day * horizon_cycles_scale]])

    var_lb = np.zeros(4 * T)
    var_ub = np.concatenate([np.full(T, P), np.full(T, P), np.full(T, E), np.ones(T)])
    if terminal_value_eur_mwh is None:
        var_ub[3 * T - 1] = 0.0  # force return to soc_min at midnight

    need_binary = bool(
        np.min(c_sig) <= 0.0
        or np.min(d_sig) <= 0.0
        or (bess.rte >= 1.0 - 1e-12 and bess.degradation_eur_mwh <= 0.0)
    )
    integrality = np.concatenate([np.zeros(3 * T), np.ones(T) if need_binary else np.zeros(T)])

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(var_lb, var_ub),
        constraints=LinearConstraint(A, lb, ub),
    )
    if not res.success or res.x is None:
        return zeros.copy(), zeros.copy()

    c = np.where(res.x[:T] < 1e-6, 0.0, res.x[:T])
    d = np.where(res.x[T:2 * T] < 1e-6, 0.0, res.x[T:2 * T])
    return c, d


# Backwards-compatible alias
lp_schedule = milp_schedule


# ---------------------------------------------------------------- settlement

def settle(charge, discharge, price, hour, bess: BESS) -> dict:
    bought = DT * charge.sum()          # MWh bought from grid (AC)
    sold = DT * discharge.sum()         # MWh delivered to grid (AC)
    stored_out = sold / bess.eta        # MWh withdrawn from storage
    cost = DT * (price * charge).sum()
    revenue = DT * (price * discharge).sum()
    degradation = bess.degradation_eur_mwh * sold
    traded = (bought > 1e-9) or (sold > 1e-9)

    avg_buy = cost / bought if bought > 1e-9 else np.nan
    avg_sell = revenue / sold if sold > 1e-9 else np.nan
    return {
        "pnl": revenue - cost - degradation,
        "revenue": revenue,
        "cost": cost,
        "mwh_bought": bought,
        "mwh_sold": sold,
        "cycles": stored_out / bess.usable_mwh,
        "avg_buy": avg_buy,
        "avg_sell": avg_sell,
        "spread": avg_sell - avg_buy,
        "charge_hour": (hour * charge).sum() / charge.sum() if bought > 1e-9 else np.nan,
        "discharge_hour": (hour * discharge).sum() / discharge.sum() if sold > 1e-9 else np.nan,
        "traded": traded,
    }


def run_backtest(
    df: pd.DataFrame,
    bess: BESS,
    strategy: str = BLOCK,
    always_trade: bool = False,
    exclude_incomplete: bool = True,
    forecast_col: str = "forecast",
    carry_soc: bool = False,
    risk_aversion: float = 0.0,
):
    """Returns (daily results, quarter-hour schedules)."""
    data = df[df["complete_day"]] if exclude_incomplete else df
    soc0 = bess.soc_min * bess.energy_mwh
    eta = bess.eta
    has_quantiles = ("forecast_q10" in data.columns) and ("forecast_q90" in data.columns)

    grouped = list(data.groupby("date", sort=True))
    n_days = len(grouped)

    fc_soc_carry = 0.0  # stored energy above soc_min entering day D
    pf_soc_carry = 0.0
    daily_rows, slot_frames = [], []

    for i, (date, day) in enumerate(grouped):
        price = day["da_price"].to_numpy()
        forecast = day[forecast_col].to_numpy()
        hour = day["hour"].to_numpy()
        is_last_day = (i == n_days - 1)

        if risk_aversion > 0.0 and has_quantiles:
            q10 = day["forecast_q10"].to_numpy()
            q90 = day["forecast_q90"].to_numpy()
            c_sig = forecast + risk_aversion * np.maximum(0.0, q90 - forecast)
            d_sig = forecast - risk_aversion * np.maximum(0.0, forecast - q10)
        else:
            c_sig = forecast
            d_sig = forecast

        if strategy == OPTIMISED:
            if carry_soc and not is_last_day:
                # Causal terminal shadow value per MWh stored inside cells:
                # estimated solely from day D's own D-1 forecast median (zero future leakage).
                fc_v_end = eta * (float(np.median(forecast)) - bess.degradation_eur_mwh)
                c_fc, d_fc = milp_schedule(
                    forecast, bess,
                    init_soc_above_min=fc_soc_carry,
                    terminal_value_eur_mwh=fc_v_end,
                    charge_signal=c_sig,
                    discharge_signal=d_sig,
                )
                # Rolling 48h perfect foresight lookahead for hindsight upper bound
                next_price = grouped[i + 1][1]["da_price"].to_numpy()
                pf_horizon = np.concatenate([price, next_price])
                pf_v_end = eta * (float(np.median(next_price)) - bess.degradation_eur_mwh)
                c_pf_2d, d_pf_2d = milp_schedule(
                    pf_horizon, bess,
                    init_soc_above_min=pf_soc_carry,
                    terminal_value_eur_mwh=pf_v_end,
                    horizon_cycles_scale=2.0,
                )
                T_day = len(price)
                c_pf, d_pf = c_pf_2d[:T_day], d_pf_2d[:T_day]
            else:
                # Either daily reset or final-day liquidation back to soc_min
                c_fc, d_fc = milp_schedule(
                    forecast, bess,
                    init_soc_above_min=fc_soc_carry if carry_soc else 0.0,
                    terminal_value_eur_mwh=None,
                    charge_signal=c_sig,
                    discharge_signal=d_sig,
                )
                c_pf, d_pf = milp_schedule(
                    price, bess,
                    init_soc_above_min=pf_soc_carry if carry_soc else 0.0,
                    terminal_value_eur_mwh=None,
                )
        else:
            c_fc, d_fc = block_schedule(forecast, bess, always_trade)
            c_pf, d_pf = block_schedule(price, bess)

        fc = settle(c_fc, d_fc, price, hour, bess)
        pf = settle(c_pf, d_pf, price, hour, bess)
        expected = settle(c_fc, d_fc, forecast, hour, bess)["pnl"]

        start_fc_soc = fc_soc_carry if (carry_soc and strategy == OPTIMISED) else 0.0
        start_pf_soc = pf_soc_carry if (carry_soc and strategy == OPTIMISED) else 0.0
        fc_soc_traj = soc0 + start_fc_soc + np.cumsum(DT * (eta * c_fc - d_fc / eta))
        pf_soc_traj = soc0 + start_pf_soc + np.cumsum(DT * (eta * c_pf - d_pf / eta))

        end_fc_above = float(np.clip(fc_soc_traj[-1] - soc0, 0.0, bess.usable_mwh))
        end_pf_above = float(np.clip(pf_soc_traj[-1] - soc0, 0.0, bess.usable_mwh))
        if carry_soc and strategy == OPTIMISED:
            fc_soc_carry = end_fc_above
            pf_soc_carry = end_pf_above
        else:
            fc_soc_carry = 0.0
            pf_soc_carry = 0.0

        row = {
            "date": date,
            "expected_pnl": expected,
            "fc_end_soc_pct": fc_soc_traj[-1] / bess.energy_mwh,
            "pf_end_soc_pct": pf_soc_traj[-1] / bess.energy_mwh,
            "has_neg_price": bool(price.min() < 0.0),
        }
        row.update({f"fc_{k}": v for k, v in fc.items()})
        row.update({f"pf_{k}": v for k, v in pf.items()})
        row["charge_overlap"] = np.minimum(c_fc, c_pf).sum() / c_pf.sum() if c_pf.sum() else np.nan
        row["discharge_overlap"] = np.minimum(d_fc, d_pf).sum() / d_pf.sum() if d_pf.sum() else np.nan
        row["actual_range"] = price.max() - price.min()
        row["forecast_range"] = forecast.max() - forecast.min()
        daily_rows.append(row)

        slot_frames.append(pd.DataFrame({
            "ts": day["ts"].to_numpy(),
            "time": day["time"].to_numpy(),
            "date": date,
            "hour": hour,
            "da_price": price,
            "forecast": forecast,
            "fc_charge": c_fc,
            "fc_discharge": d_fc,
            "fc_power": d_fc - c_fc,
            "pf_power": d_pf - c_pf,
            "fc_soc": fc_soc_traj,
            "pf_soc": pf_soc_traj,
        }))

    daily = pd.DataFrame(daily_rows)
    daily["capture"] = np.where(daily["pf_pnl"] > 1e-9, daily["fc_pnl"] / daily["pf_pnl"], np.nan)
    daily["value_lost"] = daily["pf_pnl"] - daily["fc_pnl"]
    slots = pd.concat(slot_frames, ignore_index=True) if slot_frames else pd.DataFrame()
    return daily, slots


# ---------------------------------------------------------------- analytics helpers

def compute_hourly_uplift(
    df: pd.DataFrame,
    bess: BESS,
    strategy: str = OPTIMISED,
    forecast_col: str = "forecast",
    carry_soc: bool = False,
    risk_aversion: float = 0.0,
) -> dict:
    """Compare native 15-min dispatch vs. hourly-averaged (60-min) prices."""
    d15, _ = run_backtest(
        df, bess, strategy=strategy, forecast_col=forecast_col,
        carry_soc=carry_soc, risk_aversion=risk_aversion,
    )
    df_hr = df.copy()
    hour_bucket = df_hr["ts"].dt.tz_convert("UTC").dt.floor("h")
    for col in ("da_price", forecast_col, "forecast_q10", "forecast_q90"):
        if col in df_hr.columns:
            df_hr[col] = df_hr.groupby(hour_bucket)[col].transform("mean")
    d60, _ = run_backtest(
        df_hr, bess, strategy=strategy, forecast_col=forecast_col,
        carry_soc=carry_soc, risk_aversion=risk_aversion,
    )
    fc15, pf15 = float(d15["fc_pnl"].sum()), float(d15["pf_pnl"].sum())
    fc60, pf60 = float(d60["fc_pnl"].sum()), float(d60["pf_pnl"].sum())
    pf_bonus = pf15 - pf60
    fc_bonus = fc15 - fc60
    return {
        "fc_15m": fc15,
        "pf_15m": pf15,
        "fc_60m": fc60,
        "pf_60m": pf60,
        "pf_uplift_pct": (pf15 / pf60 - 1.0) if pf60 > 0 else np.nan,
        "fc_uplift_pct": (fc15 / fc60 - 1.0) if fc60 > 0 else np.nan,
        "bonus_captured_pct": (fc_bonus / pf_bonus) if pf_bonus > 0 else np.nan,
        "daily_15m": d15,
        "daily_60m": d60,
    }


def compute_risk_metrics(daily: pd.DataFrame) -> dict:
    """Daily P&L risk, tail metrics (5% VaR / CVaR), drawdown, and regime breakdown."""
    pnl = daily["fc_pnl"].to_numpy()
    var5 = float(np.quantile(pnl, 0.05))
    tail = pnl[pnl <= var5]
    cvar5 = float(tail.mean()) if len(tail) else var5

    cum = np.cumsum(pnl)
    running_peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    drawdown = cum - running_peak
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0

    summer = daily["date"].dt.month.isin([4, 5, 6, 7, 8, 9])
    neg_days = daily["has_neg_price"] if "has_neg_price" in daily.columns else pd.Series(False, index=daily.index)

    def _regime_row(label, mask):
        sub = daily[mask]
        if sub.empty:
            return {"regime": label, "days": 0, "avg_fc_pnl": np.nan, "avg_pf_pnl": np.nan, "capture": np.nan, "avg_cycles": np.nan}
        pf_s = sub["pf_pnl"].sum()
        return {
            "regime": label,
            "days": int(len(sub)),
            "avg_fc_pnl": float(sub["fc_pnl"].mean()),
            "avg_pf_pnl": float(sub["pf_pnl"].mean()),
            "capture": float(sub["fc_pnl"].sum() / pf_s) if pf_s > 0 else np.nan,
            "avg_cycles": float(sub["fc_cycles"].mean()),
        }

    regimes = pd.DataFrame([
        _regime_row("Summer solar (Apr–Sep)", summer),
        _regime_row("Winter / Dunkelflaute (Oct–Mar)", ~summer),
        _regime_row("Negative-price days", neg_days),
        _regime_row("Strictly positive-price days", ~neg_days),
    ])

    return {
        "mean_daily_pnl": float(np.mean(pnl)),
        "std_daily_pnl": float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0,
        "var_5pct": var5,
        "cvar_5pct": cvar5,
        "worst_day": float(np.min(pnl)),
        "best_day": float(np.max(pnl)),
        "max_drawdown": max_dd,
        "pct_negative_days": float(np.mean(pnl < 0.0)),
        "regimes": regimes,
    }


def compute_merchant_valuation(
    df: pd.DataFrame,
    power_mw: float,
    rte: float,
    degradation_eur_mwh: float,
    cycles_per_day: float,
    soc_min: float,
    soc_max: float,
    capex_eur_kw: float = 120.0,
    capex_eur_kwh: float = 200.0,
    opex_eur_kw_yr: float = 8.0,
    asset_life_yr: int = 12,
    discount_rate: float = 0.08,
    durations: tuple[float, ...] = (1.0, 2.0, 4.0),
    forecast_col: str = "forecast",
    carry_soc: bool = False,
    risk_aversion: float = 0.0,
) -> pd.DataFrame:
    """Evaluate 1h / 2h / 4h merchant BESS sizing trade-offs (EUR/kW-yr, EUR/kWh-yr, payback, NPV)."""
    rows = []
    # Discount factor for constant annual net cashflow over asset_life_yr
    annuity = (1.0 - (1.0 + discount_rate) ** (-asset_life_yr)) / discount_rate if discount_rate > 0 else float(asset_life_yr)

    for dur in durations:
        energy_mwh = power_mw * dur
        asset = BESS(
            power_mw=power_mw, energy_mwh=energy_mwh, rte=rte,
            degradation_eur_mwh=degradation_eur_mwh, cycles_per_day=cycles_per_day,
            soc_min=soc_min, soc_max=soc_max,
        )
        d, _ = run_backtest(
            df, asset, strategy=OPTIMISED, forecast_col=forecast_col,
            carry_soc=carry_soc, risk_aversion=risk_aversion,
        )
        n_days = len(d)
        ann_rev = float(d["fc_pnl"].sum()) / n_days * 365.0
        pf_ann = float(d["pf_pnl"].sum()) / n_days * 365.0
        cap = ann_rev / pf_ann if pf_ann > 0 else np.nan

        capex_total = (capex_eur_kw * power_mw * 1000.0) + (capex_eur_kwh * energy_mwh * 1000.0)
        opex_yr = opex_eur_kw_yr * power_mw * 1000.0
        ebitda_yr = ann_rev - opex_yr
        payback = capex_total / ebitda_yr if ebitda_yr > 0 else np.nan
        npv = ebitda_yr * annuity - capex_total

        rows.append({
            "duration_h": dur,
            "energy_mwh": energy_mwh,
            "rev_eur_kw_yr": ann_rev / (power_mw * 1000.0),
            "rev_eur_kwh_yr": ann_rev / (energy_mwh * 1000.0),
            "ann_rev_eur": ann_rev,
            "ebitda_eur_yr": ebitda_yr,
            "capex_eur": capex_total,
            "capture": cap,
            "cycles_day": float(d["fc_cycles"].mean()),
            "payback_yr": payback,
            "npv_eur": npv,
        })
    return pd.DataFrame(rows)
