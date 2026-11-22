"""Backtest engine for a stand-alone BESS trading the DE-LU day-ahead auction.

Each delivery day is scheduled twice with the same rule:
  * forecast strategy   -> schedule built on the model forecast, settled on actual prices
  * perfect foresight   -> schedule built on actual prices, settled on actual prices
The ratio of the two PnLs is the share of the available spread the forecast captured.

Conventions
  * 15-minute products (DT = 0.25 h), power in MW, energy in MWh, prices in EUR/MWh.
  * Round-trip losses are applied on the discharge leg: the battery stores what it
    buys, and delivers `rte` x that energy back to the grid.
  * State of charge is kept between `soc_min` and `soc_max` of nameplate energy; the
    battery starts and ends every day at `soc_min` (no overnight inventory).
  * One cycle = charging and discharging the usable energy (soc_max - soc_min) once.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

DT = 0.25  # hours per settlement period

BLOCK = "block"
OPTIMISED = "lp"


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
    def duration_h(self) -> float:
        return self.energy_mwh / self.power_mw

    @property
    def usable_mwh(self) -> float:
        return self.energy_mwh * (self.soc_max - self.soc_min)

    @property
    def block_slots(self) -> int:
        """Quarter-hours needed to fill the usable energy at full power."""
        return max(1, int(np.ceil(self.usable_mwh / (self.power_mw * DT) - 1e-9)))

    @property
    def block_power(self) -> float:
        """Constant power that fills the usable energy in exactly `block_slots` quarter-hours."""
        return self.usable_mwh / (self.block_slots * DT)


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
    T, n, P = len(signal), bess.block_slots, bess.block_power
    charge, discharge = np.zeros(T), np.zeros(T)
    if T < 2 * n:
        return charge, discharge

    window = np.convolve(signal, np.ones(n), "valid")  # window[k] = sum(signal[k:k+n])
    best_value, best = -np.inf, None
    i_min = 0
    for j in range(n, len(window)):
        k = j - n  # latest charge start that ends before discharge start j
        if window[k] < window[i_min]:
            i_min = k
        value = bess.rte * window[j] - window[i_min]
        if value > best_value:
            best_value, best = value, (i_min, j)

    expected_pnl = DT * P * best_value - bess.degradation_eur_mwh * bess.rte * n * DT * P
    if expected_pnl <= 0 and not always_trade:
        return charge, discharge

    assert best is not None
    i, j = best
    charge[i:i + n] = P
    discharge[j:j + n] = P
    return charge, discharge


def lp_schedule(signal: np.ndarray, bess: BESS):
    """Profit-maximising schedule over individual quarter-hours (linear programme)."""
    T, P, E, r = len(signal), bess.power_mw, bess.usable_mwh, bess.rte
    zeros = np.zeros(T)
    cost = np.concatenate([DT * signal, DT * r * (bess.degradation_eur_mwh - signal)])

    L = np.tril(np.ones((T, T))) * DT  # energy above soc_min = L @ (charge - discharge)
    I = np.eye(T)
    A_ub = np.vstack([
        np.hstack([L, -L]),                                      # SoC <= soc_max
        np.hstack([-L, L]),                                      # SoC >= soc_min
        np.hstack([I, I]),                                       # charge + discharge <= P
        np.concatenate([zeros, np.full(T, DT)])[None, :],        # throughput <= cycles x usable
    ])
    b_ub = np.concatenate([np.full(T, E), zeros, np.full(T, P), [E * bess.cycles_per_day]])
    A_eq = np.concatenate([np.full(T, DT), np.full(T, -DT)])[None, :]  # end the day at soc_min

    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[0.0], bounds=(0, P), method="highs")
    if not res.success:
        return zeros.copy(), zeros.copy()
    x = np.where(res.x < 1e-6, 0.0, res.x)
    return x[:T], x[T:]


# ---------------------------------------------------------------- settlement

def settle(charge, discharge, price, hour, bess: BESS) -> dict:
    bought = DT * charge.sum()
    stored_out = DT * discharge.sum()
    cost = DT * (price * charge).sum()
    revenue = DT * bess.rte * (price * discharge).sum()
    degradation = bess.degradation_eur_mwh * bess.rte * stored_out
    traded = bought > 1e-9

    avg_buy = cost / bought if traded else np.nan
    avg_sell = (price * discharge).sum() / discharge.sum() if traded else np.nan
    return {
        "pnl": revenue - cost - degradation,
        "revenue": revenue,
        "cost": cost,
        "mwh_bought": bought,
        "mwh_sold": bess.rte * stored_out,
        "cycles": stored_out / bess.usable_mwh,
        "avg_buy": avg_buy,
        "avg_sell": avg_sell,
        "spread": avg_sell - avg_buy,
        "charge_hour": (hour * charge).sum() / charge.sum() if traded else np.nan,
        "discharge_hour": (hour * discharge).sum() / discharge.sum() if traded else np.nan,
        "traded": traded,
    }


def run_backtest(df: pd.DataFrame, bess: BESS, strategy: str = BLOCK,
                 always_trade: bool = False, exclude_incomplete: bool = True):
    """Returns (daily results, quarter-hour schedules)."""
    data = df[df["complete_day"]] if exclude_incomplete else df
    soc0 = bess.soc_min * bess.energy_mwh
    daily_rows, slot_frames = [], []

    for date, day in data.groupby("date", sort=True):
        price = day["da_price"].to_numpy()
        forecast = day["forecast"].to_numpy()
        hour = day["hour"].to_numpy()

        if strategy == OPTIMISED:
            c_fc, d_fc = lp_schedule(forecast, bess)
            c_pf, d_pf = lp_schedule(price, bess)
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
            "time": day["time"].to_numpy(),
            "date": date,
            "hour": hour,
            "da_price": price,
            "forecast": forecast,
            "fc_power": d_fc - c_fc,
            "pf_power": d_pf - c_pf,
            "fc_soc": soc0 + np.cumsum(DT * (c_fc - d_fc)),
            "pf_soc": soc0 + np.cumsum(DT * (c_pf - d_pf)),
        }))

    daily = pd.DataFrame(daily_rows)
    daily["capture"] = np.where(daily["pf_pnl"] > 1e-9, daily["fc_pnl"] / daily["pf_pnl"], np.nan)
    daily["value_lost"] = daily["pf_pnl"] - daily["fc_pnl"]
    slots = pd.concat(slot_frames, ignore_index=True) if slot_frames else pd.DataFrame()
    return daily, slots
