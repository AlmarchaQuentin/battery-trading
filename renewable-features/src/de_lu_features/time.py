"""Explicit UTC interval handling. Naive timestamps are never guessed."""

from typing import Any

import pandas as pd


def require_aware_timestamp(value: Any, name: str = "timestamp") -> pd.Timestamp:
    """Return an aware instant in UTC, rejecting missing or naive values."""
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError(f"{name} must be a non-missing timezone-aware timestamp")
    return timestamp.tz_convert("UTC")


def aware_utc_series(series: pd.Series, name: str = "timestamp") -> pd.Series:
    """Parse offset-bearing timestamps, including mixed DST offsets, as UTC."""
    values = [require_aware_timestamp(value, name) for value in series]
    return pd.Series(pd.DatetimeIndex(values, tz="UTC"), index=series.index, name=series.name)


def require_delivery_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Validate a unique, increasing, aware index and normalize to UTC."""
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("delivery index must be a timezone-aware DatetimeIndex")
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("delivery index must be non-missing, unique and increasing")
    return index.tz_convert("UTC").rename("delivery_start_utc")


def validate_interval(interval: str | pd.Timedelta) -> pd.Timedelta:
    """Only hourly and quarter-hourly delivery intervals are supported."""
    duration = pd.Timedelta(interval)
    if duration not in (pd.Timedelta(hours=1), pd.Timedelta(minutes=15)):
        raise ValueError("interval must be '1h' or '15min'")
    return duration
