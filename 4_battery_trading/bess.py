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
  * State of charge is kept between `soc_min` and `soc_max` of nameplate energy; the
    battery starts and ends every day at `soc_min` (no overnight inventory).
  * Simultaneous charge and discharge is strictly prohibited (binary mode variables in MILP),
    preventing unphysical energy-burning arbitrage during negative-price periods.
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

    w_c = np.convolve(signal, np.ones(n_c), "valid")  # sum of prices over charge block
    w_d = np.convolve(signal, np.ones(n_d), "valid")  # sum of prices over discharge block

    best_value, best = -np.inf, None
    i_min = 0
    for j in range(n_c, len(w_d)):
        k = j - n_c  # latest charge start finishing at or before discharge start j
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


def milp_schedule(signal: np.ndarray, bess: BESS):
    """Profit-maximising quarter-hourly schedule via sparse MILP (HiGHS).

    Variables (length 4*T):
      c[0..T-1] : grid-side AC charge power in [0, P]
      d[0..T-1] : grid-side AC discharge power in [0, P]
      s[0..T-1] : stored energy above soc_min at end of slot t in [0, E_usable], s[T-1] = 0
      u[0..T-1] : binary mode variable (1 = charging permitted, 0 = discharging permitted)
    """
    T = len(signal)
    P, E, eta = bess.power_mw, bess.usable_mwh, bess.eta
    zeros = np.zeros(T)
    if T == 0 or P <= 0 or E <= 0:
        return zeros.copy(), zeros.copy()

    # Minimise net grid purchase cost + degradation cost on grid-side discharge
    c_obj = np.concatenate([
        DT * signal,
        DT * (bess.degradation_eur_mwh - signal),
        np.zeros(2 * T),
    ])

    idx = np.arange(T)

    # 1. SoC dynamics (T equalities): s[t] - s[t-1] - DT*eta*c[t] + (DT/eta)*d[t] = 0
    dyn_rows = np.concatenate([idx, idx[1:], idx, idx])
    dyn_cols = np.concatenate([2 * T + idx, 2 * T + idx[:-1], idx, T + idx])
    dyn_vals = np.concatenate([
        np.ones(T),
        -np.ones(T - 1),
        np.full(T, -DT * eta),
        np.full(T, DT / eta),
    ])
    A_dyn = sparse.csc_matrix((dyn_vals, (dyn_rows, dyn_cols)), shape=(T, 4 * T))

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

    # 3. Daily cycle cap (1 inequality): sum_t (DT / eta) * d[t] <= cycles_per_day * E
    cyc_row = sparse.csc_matrix(
        (np.full(T, DT / eta), (np.zeros(T, dtype=int), T + idx)),
        shape=(1, 4 * T),
    )

    A = sparse.vstack([A_dyn, ex_c, ex_d, cyc_row], format="csc")
    lb = np.concatenate([np.zeros(T), np.full(2 * T, -np.inf), [-np.inf]])
    ub = np.concatenate([np.zeros(T), np.zeros(T), np.full(T, P), [E * bess.cycles_per_day]])

    var_lb = np.zeros(4 * T)
    var_ub = np.concatenate([np.full(T, P), np.full(T, P), np.full(T, E), np.ones(T)])
    var_ub[3 * T - 1] = 0.0  # end the day back at soc_min (s[T-1] = 0)

    # On strictly positive-price days with losses or wear, simultaneous C&D is strictly
    # suboptimal so the LP relaxation is exact; enforce binaries whenever signal <= 0 or lossless.
    need_binary = bool(np.min(signal) <= 0.0 or (bess.rte >= 1.0 - 1e-12 and bess.degradation_eur_mwh <= 0.0))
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
    traded = bought > 1e-9

    avg_buy = cost / bought if traded else np.nan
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
        "charge_hour": (hour * charge).sum() / charge.sum() if traded else np.nan,
        "discharge_hour": (hour * discharge).sum() / discharge.sum() if sold > 1e-9 else np.nan,
        "traded": traded,
    }


def run_backtest(df: pd.DataFrame, bess: BESS, strategy: str = BLOCK,
                 always_trade: bool = False, exclude_incomplete: bool = True):
    """Returns (daily results, quarter-hour schedules)."""
    data = df[df["complete_day"]] if exclude_incomplete else df
    soc0 = bess.soc_min * bess.energy_mwh
    eta = bess.eta
    daily_rows, slot_frames = [], []

    for date, day in data.groupby("date", sort=True):
        price = day["da_price"].to_numpy()
        forecast = day["forecast"].to_numpy()
        hour = day["hour"].to_numpy()

        if strategy == OPTIMISED:
            c_fc, d_fc = milp_schedule(forecast, bess)
            c_pf, d_pf = milp_schedule(price, bess)
        else:
            c_fc, d_fc = block_schedule(forecast, bess, always_trade)
            c_pf, d_pf = block_schedule(price, bess)

        fc = settle(c_fc, d_fc, price, hour, bess)
        pf = settle(c_pf, d_pf, price, hour, bess)
        expected = settle(c_fc, d_fc, forecast, hour, bess)["pnl"]

        row = {"date": date, "expected_pnl": expected}
        row.update({f"fc_{k}": v for k, v in fc.items()})
        row.update({f"pf_{k}": v for k, v in pf.items()})
        # share of the charge / discharge energy placed in the same quarter-hours as hindsight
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
            "fc_soc": soc0 + np.cumsum(DT * (eta * c_fc - d_fc / eta)),
            "pf_soc": soc0 + np.cumsum(DT * (eta * c_pf - d_pf / eta)),
        }))

    daily = pd.DataFrame(daily_rows)
    daily["capture"] = np.where(daily["pf_pnl"] > 1e-9, daily["fc_pnl"] / daily["pf_pnl"], np.nan)
    daily["value_lost"] = daily["pf_pnl"] - daily["fc_pnl"]
    slots = pd.concat(slot_frames, ignore_index=True) if slot_frames else pd.DataFrame()
    return daily, slots
