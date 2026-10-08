"""German demand-calendar features on unambiguous UTC delivery intervals.

Public-holiday flags describe holidays applying throughout each federal state.
They deliberately exclude municipality-level holidays: Bavaria's Assumption Day
and Augsburg Peace Festival, and Corpus Christi in parts of Saxony and Thuringia.
Without municipality economic weights, counting those as entire-state holidays
would overstate their effect. This is a *German* demand calendar, not a Luxembourg
calendar; economic weights are feature choices, not measured demand reductions.

School holidays must come from a supplied, versioned calendar, for example KMK
or the state school authorities. Separate coverage declarations distinguish a
known ordinary school day from unavailable calendar data. Local movable school
days are not inferred. Sources and coverage limitations should accompany CSV
exports because DataFrame.attrs are not preserved by CSV.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import Literal

import holidays
import numpy as np
import pandas as pd
from holidays.constants import PUBLIC


GERMAN_TIMEZONE = "Europe/Berlin"
STATE_CODES = (
    "BB", "BE", "BW", "BY", "HB", "HE", "HH", "MV",
    "NI", "NW", "RP", "SH", "SL", "SN", "ST", "TH",
)

_INTERVAL_COLUMNS = {"state", "start_date", "end_date"}
_PUBLIC_HOLIDAY_LIMITATION = (
    "Statewide statutory public holidays only; excludes municipality-level "
    "Assumption Day and Augsburg Peace Festival in Bavaria, and Corpus Christi "
    "in parts of Saxony and Thuringia."
)


def make_delivery_index(
    start: str | datetime | pd.Timestamp,
    end: str | datetime | pd.Timestamp,
    frequency: Literal["1h", "15min"] = "1h",
) -> pd.DatetimeIndex:
    """Return UTC interval starts in [start, end) at hourly/quarter-hour resolution.

    Both endpoints must explicitly contain a timezone or UTC offset. Use local
    Berlin midnights for a local delivery day: spring/autumn DST days then contain
    23/25 hours or 92/100 quarter-hours. Naive timestamps and incompatible end
    boundaries are rejected rather than inferred or rounded.
    """
    if frequency not in {"1h", "15min"}:
        raise ValueError("frequency must be '1h' or '15min'")
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if pd.isna(start_ts) or pd.isna(end_ts):
        raise ValueError("start and end must not be missing")
    if start_ts.tzinfo is None or end_ts.tzinfo is None:
        raise ValueError("start and end must be timezone-aware")
    start_utc, end_utc = start_ts.tz_convert("UTC"), end_ts.tz_convert("UTC")
    if end_utc <= start_utc:
        raise ValueError("end must be later than start")
    interval = pd.Timedelta(frequency)
    if start_utc.floor(frequency) != start_utc:
        raise ValueError("start must align with the UTC delivery interval grid")
    if (end_utc - start_utc) % interval != pd.Timedelta(0):
        raise ValueError("end must align with the delivery interval grid from start")
    return pd.date_range(
        start_utc, end_utc, freq=frequency, inclusive="left", name="delivery_start_utc"
    )


def _validate_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex")
    if index.tz is None:
        raise ValueError("index must be timezone-aware")
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("index must have no missing values and be strictly increasing and unique")
    result = index.tz_convert("UTC").rename("delivery_start_utc")
    if len(result) and result.tz_convert(GERMAN_TIMEZONE).year.min() < 1991:
        raise ValueError("German statutory holiday baseline supports local years from 1991 onward")
    return result


def _normalize_weights(state_weights: Mapping[str, float] | None) -> np.ndarray | None:
    if state_weights is None:
        return None
    if set(state_weights) != set(STATE_CODES):
        raise ValueError("state_weights must contain exactly the 16 STATE_CODES (use NW, not NRW)")
    try:
        weights = np.array([state_weights[state] for state in STATE_CODES], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("state_weights must be numeric") from exc
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("state_weights must be finite and strictly positive")
    # Scaling first also avoids overflow when users supply very large units.
    weights = weights / weights.max()
    return weights / weights.sum()


def _as_date(value: object, label: str) -> date:
    """Read inclusive local calendar dates without silently discarding a time/tz."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{label} must be an ISO date (YYYY-MM-DD)") from exc
    if isinstance(value, datetime):
        if value.tzinfo is None and value.time() == datetime.min.time():
            return value.date()
    raise ValueError(f"{label} must be a non-missing, timezone-naive calendar date")


def _read_intervals(
    table: pd.DataFrame | None, label: str
) -> dict[str, list[tuple[date, date]]]:
    result: dict[str, list[tuple[date, date]]] = {state: [] for state in STATE_CODES}
    if table is None:
        return result
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    if not _INTERVAL_COLUMNS.issubset(table.columns):
        raise ValueError(f"{label} requires state, start_date and end_date columns")
    for row_number, (state, start, end) in enumerate(
        table.loc[:, ["state", "start_date", "end_date"]].itertuples(index=False, name=None)
    ):
        if not isinstance(state, str) or state not in STATE_CODES:
            raise ValueError(f"{label} row {row_number} has an unknown state: {state!r}")
        start_date = _as_date(start, f"{label} start_date")
        end_date = _as_date(end, f"{label} end_date")
        if end_date < start_date:
            raise ValueError(f"{label} end_date must not precede start_date")
        result[state].append((start_date, end_date))
    # Merge adjacent/overlapping coverage so a holiday can cross row boundaries.
    for state, intervals in result.items():
        merged: list[tuple[date, date]] = []
        for start_date, end_date in sorted(intervals):
            if merged and (start_date - merged[-1][1]).days <= 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end_date))
            else:
                merged.append((start_date, end_date))
        result[state] = merged
    return result


def _school_features(
    local_dates: np.ndarray,
    school_holidays: pd.DataFrame | None,
    school_holiday_coverage: pd.DataFrame | None,
) -> tuple[np.ndarray, np.ndarray]:
    holiday_intervals = _read_intervals(school_holidays, "school_holidays")
    coverage_intervals = _read_intervals(school_holiday_coverage, "school_holiday_coverage")
    covered = np.zeros((len(local_dates), len(STATE_CODES)), dtype=bool)
    is_holiday = np.zeros_like(covered)
    for state_number, state in enumerate(STATE_CODES):
        for start_date, end_date in holiday_intervals[state]:
            if not any(
                start_date >= coverage_start and end_date <= coverage_end
                for coverage_start, coverage_end in coverage_intervals[state]
            ):
                raise ValueError(f"school_holidays for {state} must lie within declared coverage")
            is_holiday[:, state_number] |= (local_dates >= start_date) & (local_dates <= end_date)
        for start_date, end_date in coverage_intervals[state]:
            covered[:, state_number] |= (local_dates >= start_date) & (local_dates <= end_date)
    return is_holiday, covered


def build_calendar(
    index: pd.DatetimeIndex,
    state_weights: Mapping[str, float] | None = None,
    school_holidays: pd.DataFrame | None = None,
    *,
    school_holiday_coverage: pd.DataFrame | None = None,
    include_bridge_days: bool = False,
) -> pd.DataFrame:
    """Build German time, statewide public-holiday and school-holiday features.

    ``index`` must be aware, strictly increasing and unique; its timezone is
    converted to UTC while time features use Europe/Berlin. Autumn's repeated
    local hour remains two separate rows, with distinct UTC offsets.

    ``state_weights`` must contain all 16 state codes with finite positive values.
    Supplied economic/activity weights are normalized to one; no default GDP
    weights are invented. ``public_holiday_share`` and ``school_holiday_share``
    are NaN without weights. ``public_holiday_state_share`` is the unweighted
    fraction of states, which should not be interpreted as an economic share.

    Public holidays use the holidays package's PUBLIC category for years >=1991.
    Flags are *statewide only*: municipality-level Assumption/Augsburg holidays
    in Bavaria and Corpus Christi in parts of SN/TH are excluded. Future law
    changes require updating/verifying the installed calendar package.

    Both school tables have ``state, start_date, end_date`` columns with inclusive
    local dates. Coverage means the supplied list of school holidays is complete
    for that state and date span. A covered date absent from the holiday list is
    False; an uncovered date is pd.NA. All supplied holiday intervals must lie in
    declared coverage. A national weighted school share is emitted only where
    all 16 states are covered; partial calendars never silently become zero.
    With no school tables, all school flags and shares remain unknown. State/local
    movable school days require caller-provided records and coverage decisions.

    Optional bridge flags mark an otherwise ordinary Monday before a Tuesday
    holiday or Friday after a Thursday holiday, per state. They indicate possible
    leave-taking, not a public holiday or a guaranteed consumption reduction.
    """
    utc_index = _validate_index(index)
    local = utc_index.tz_convert(GERMAN_TIMEZONE)
    weights = _normalize_weights(state_weights)
    local_dates = np.asarray(local.date)
    local_hour = local.hour.to_numpy() + local.minute.to_numpy() / 60
    local_hour = local_hour + local.second.to_numpy() / 3600
    weekday = local.dayofweek.to_numpy()
    annual_fraction = (local.dayofyear.to_numpy() - 1 + local_hour / 24) / np.where(
        local.is_leap_year, 366, 365
    )
    data: dict[str, object] = {
        "local_time": local,
        "local_date": local_dates,
        "hour": local.hour.to_numpy(),
        "minute": local.minute.to_numpy(),
        "day_of_week": weekday,
        "month": local.month.to_numpy(),
        "day_of_year": local.dayofyear.to_numpy(),
        "iso_week": local.isocalendar().week.to_numpy(dtype=int),
        "is_weekend": weekday >= 5,
        "is_dst": np.array([bool(timestamp.dst()) for timestamp in local], dtype=bool),
        "utc_offset_minutes": np.array(
            [int(timestamp.utcoffset().total_seconds() / 60) for timestamp in local], dtype=int
        ),
        "hour_sin": np.sin(2 * np.pi * local_hour / 24),
        "hour_cos": np.cos(2 * np.pi * local_hour / 24),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "month_sin": np.sin(2 * np.pi * (local.month.to_numpy() - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (local.month.to_numpy() - 1) / 12),
        "year_sin": np.sin(2 * np.pi * annual_fraction),
        "year_cos": np.cos(2 * np.pi * annual_fraction),
    }
    years = range(max(1991, int(local.year.min()) - 1), int(local.year.max()) + 2) if len(local) else []
    public_flags = np.zeros((len(local), len(STATE_CODES)), dtype=bool)
    bridge_flags = np.zeros_like(public_flags)
    for state_number, state in enumerate(STATE_CODES):
        state_calendar = holidays.Germany(
            subdiv=state, years=years, categories=PUBLIC, observed=False, expand=False
        )
        public_flags[:, state_number] = [day in state_calendar for day in local_dates]
        data[f"public_holiday_{state}"] = public_flags[:, state_number]
        if include_bridge_days:
            bridge_flags[:, state_number] = [
                day not in state_calendar and (
                    (day.weekday() == 0 and day + timedelta(days=1) in state_calendar)
                    or (day.weekday() == 4 and day - timedelta(days=1) in state_calendar)
                )
                for day in local_dates
            ]
            data[f"bridge_day_{state}"] = bridge_flags[:, state_number]
    data["is_national_public_holiday"] = public_flags.all(axis=1)
    data["public_holiday_state_share"] = public_flags.mean(axis=1)
    data["public_holiday_share"] = public_flags @ weights if weights is not None else np.nan
    school_flags, school_known = _school_features(
        local_dates, school_holidays, school_holiday_coverage
    )
    for state_number, state in enumerate(STATE_CODES):
        flags = pd.array(school_flags[:, state_number], dtype="boolean")
        flags[~school_known[:, state_number]] = pd.NA
        data[f"school_holiday_{state}"] = flags
    all_school_known = school_known.all(axis=1)
    data["school_holiday_known_state_share"] = school_known.mean(axis=1)
    school_share = np.full(len(local), np.nan)
    if weights is not None:
        school_share[all_school_known] = school_flags[all_school_known] @ weights
    data["school_holiday_share"] = school_share
    if include_bridge_days:
        data["bridge_day_state_share"] = bridge_flags.mean(axis=1)
        data["bridge_day_share"] = bridge_flags @ weights if weights is not None else np.nan
    result = pd.DataFrame(data, index=utc_index)
    result.attrs.update({
        "calendar_timezone": GERMAN_TIMEZONE,
        "public_holiday_scope": _PUBLIC_HOLIDAY_LIMITATION,
        "holiday_package_version": holidays.__version__,
        "school_holiday_scope": "Caller-provided inclusive date intervals; unknown outside declared coverage.",
        "state_weights": dict(zip(STATE_CODES, weights.tolist())) if weights is not None else None,
        "state_weights_provenance": "Caller-supplied; no default economic weights.",
        "bridge_day_rule": "Monday before Tuesday holiday / Friday after Thursday holiday" if include_bridge_days else None,
    })
    return result
