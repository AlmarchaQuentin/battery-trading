"""Small local snapshots and explicit point-in-time forecast selection.

Retrieval time, model issue time, and public availability are different facts.
This module never manufactures historical availability from a delivery date.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

import pandas as pd

from .time import aware_utc_series, require_aware_timestamp

FORECAST_COLUMNS = (
    "region_id", "delivery_start_utc", "issued_at_utc", "available_at_utc",
    "data_kind", "source",
)
AVAILABILITY_BASES = {"publication_verified", "retrieval_observed", "captured_response", "archive_unknown"}


def _required_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    if not frame.columns.is_unique:
        raise ValueError("Column names must be unique")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def _utc_column(series: pd.Series, name: str, *, allow_missing: bool = False) -> pd.Series:
    """Validate each input before UTC conversion; utc=True alone accepts naive input."""
    if allow_missing:
        result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
        mask = series.notna() & series.ne("")
        if mask.any():
            result.loc[mask] = aware_utc_series(series.loc[mask], name)
        return result
    return aware_utc_series(series, name)


def select_forecast_vintage(records: pd.DataFrame, cutoff: Any) -> pd.DataFrame:
    """Choose the latest verified forecast available by an explicit cutoff.

    Each row is one region and delivery interval, with meteorological columns.
    The input must contain forecasts only; observations and unverified archive
    rows are rejected rather than silently filtered. All provenance times must
    be timezone aware. Available time must be at least the model issue time.
    A genuinely captured response may lack provider issue metadata, provided
    availability_basis='captured_response' and captured_at_utc=available_at_utc.

    A source is chosen by latest available time and then issue time. Conflicting
    rows at the same selected vintage are ambiguous and raise ValueError. Exact
    duplicate rows are harmless and are removed. Missing region/interval coverage
    remains visible for the caller to check against its expected delivery grid.
    """
    _required_columns(records, FORECAST_COLUMNS)
    cutoff_utc = require_aware_timestamp(cutoff, "cutoff").tz_convert("UTC")
    if records.attrs.get("provenance", {}).get("availability_basis") == "archive_unknown":
        raise ValueError("Snapshot historical availability is unknown; verify it before selection")
    result = records.copy()
    if not result["data_kind"].eq("forecast").all():
        raise ValueError("Forecast selection accepts forecast rows only; observations are forbidden")
    identifiers = ["region_id", "source"] + (["technology"] if "technology" in result else [])
    for column in identifiers:
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{column} must contain nonempty identifiers")
    for column in ("delivery_start_utc", "available_at_utc"):
        result[column] = _utc_column(result[column], column)
    result["issued_at_utc"] = _utc_column(result["issued_at_utc"], "issued_at_utc", allow_missing=True)
    captured = pd.Series(False, index=result.index)
    if "availability_basis" in result:
        verified = result["availability_basis"].isin({"publication_verified", "retrieval_observed", "captured_response"})
        if not verified.all():
            raise ValueError("Archive availability is unknown; supply verified available_at_utc")
        captured = result["availability_basis"].eq("captured_response")
    if captured.any():
        _required_columns(result, ("captured_at_utc",))
        result["captured_at_utc"] = _utc_column(result["captured_at_utc"], "captured_at_utc", allow_missing=True)
        if result.loc[captured, "captured_at_utc"].isna().any() or not result.loc[
            captured, "captured_at_utc"
        ].eq(result.loc[captured, "available_at_utc"]).all():
            raise ValueError("captured_response requires captured_at_utc exactly equal to available_at_utc")
    if (result["issued_at_utc"].isna() & ~captured).any():
        raise ValueError("Missing issued_at_utc requires verified captured_response provenance")
    if "point_in_time_verified" in result and not result["point_in_time_verified"].eq(True).all():
        raise ValueError("Rows explicitly marked unverified cannot enter point-in-time selection")
    if (result["issued_at_utc"] > result["available_at_utc"]).any():
        raise ValueError("issued_at_utc must not be after available_at_utc")
    result = result.loc[result["available_at_utc"] <= cutoff_utc].drop_duplicates()
    delivery_keys = ["region_id"] + (["technology"] if "technology" in result else []) + ["delivery_start_utc"]
    vintage_keys = [*delivery_keys, "available_at_utc", "issued_at_utc"]
    if result.duplicated(vintage_keys, keep=False).any():
        raise ValueError("Conflicting rows share a region, delivery interval and forecast vintage")
    result = result.sort_values(
        [*delivery_keys, "available_at_utc", "issued_at_utc"],
        kind="stable", na_position="first",
    )
    result = result.drop_duplicates(delivery_keys, keep="last")
    result.attrs["selected_cutoff_utc"] = cutoff_utc.isoformat()
    return result.reset_index(drop=True)


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".provenance.json")


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _write_snapshot(path: Path, payload: bytes, provenance: dict[str, Any]) -> dict[str, Any]:
    provenance = dict(provenance, schema_version=1, sha256=hashlib.sha256(payload).hexdigest())
    encoded = (json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    # Each replacement is atomic. The checksum makes interrupted or concurrent
    # replacements of the two files fail closed when they are next read.
    _atomic_write(path, payload)
    _atomic_write(_sidecar_path(path), encoded)
    return provenance


def write_snapshot_csv(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    source: str,
    data_kind: Literal["forecast", "observation", "capacity", "calendar"],
    availability_basis: Literal["publication_verified", "retrieval_observed", "captured_response", "archive_unknown"],
    retrieved_at_utc: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a small CSV with a checksum and explicit provenance JSON sidecar.

    Timestamp columns named *_utc are strictly timezone aware and serialized
    in UTC. Missing timestamps may be saved to retain unknown archival metadata,
    but such forecast rows cannot pass select_forecast_vintage. The CSV contains
    ordinary columns; callers should reset a delivery index before exporting.
    Neither retrieval time nor the sidecar declares row-level publication time.
    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("CSV snapshot path must end in .csv")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a nonempty description or URL")
    if data_kind not in {"forecast", "observation", "capacity", "calendar"}:
        raise ValueError("Unsupported data_kind")
    if availability_basis not in AVAILABILITY_BASES:
        raise ValueError("Unsupported availability_basis")
    _required_columns(frame, ())
    result = frame.copy()
    if isinstance(result.index, pd.DatetimeIndex) or result.index.name is not None:
        raise ValueError("Reset meaningful indexes into columns before writing a CSV snapshot")
    if "data_kind" in result and not result["data_kind"].eq(data_kind).all():
        raise ValueError("Row data_kind differs from snapshot data_kind")
    timestamp_columns = [name for name in result if isinstance(name, str) and name.endswith("_utc")]
    for column in timestamp_columns:
        result[column] = _utc_column(result[column], column, allow_missing=True)
    retrieved = pd.Timestamp.now(tz="UTC") if retrieved_at_utc is None else require_aware_timestamp(
        retrieved_at_utc, "retrieved_at_utc"
    ).tz_convert("UTC")
    provenance = {
        "source": source,
        "data_kind": data_kind,
        "retrieved_at_utc": retrieved.isoformat(),
        "availability_basis": availability_basis,
        "row_count": len(result),
        "timestamp_columns": timestamp_columns,
        "string_columns": [name for name in result if pd.api.types.is_string_dtype(result[name].dtype)
                           or result[name].dtype == object],
        "columns": list(result.columns),
        "metadata": metadata or {},
    }
    payload = result.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return _write_snapshot(path, payload, provenance)


def read_snapshot_csv(path: str | Path) -> pd.DataFrame:
    """Read and verify a snapshot, attaching its provenance as DataFrame attrs."""
    path = Path(path)
    provenance = json.loads(_sidecar_path(path).read_text(encoding="utf-8"))
    if provenance.get("schema_version") != 1:
        raise ValueError("Unsupported snapshot schema_version")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != provenance.get("sha256"):
        raise ValueError("Snapshot checksum mismatch; CSV and provenance do not match")
    require_aware_timestamp(provenance["retrieved_at_utc"], "retrieved_at_utc")
    if provenance.get("availability_basis") not in AVAILABILITY_BASES:
        raise ValueError("Unsupported snapshot availability_basis")
    dtype = {column: "str" for column in provenance.get("string_columns", [])}
    result = pd.read_csv(io.BytesIO(payload), dtype=dtype, keep_default_na=False, na_values=[""])
    if list(result.columns) != provenance["columns"] or len(result) != provenance["row_count"]:
        raise ValueError("Snapshot schema or row count differs from provenance")
    for column in provenance["timestamp_columns"]:
        result[column] = _utc_column(result[column], column, allow_missing=True)
    result.attrs["provenance"] = provenance
    return result


def fetch_entsoe_snapshot(
    start: Any,
    end: Any,
    path: str | Path,
    *,
    data_kind: Literal["forecast", "observation"],
) -> dict[str, Any]:
    """Fetch a bounded DE-LU ENTSO-E raw XML snapshot using ENTSOE_API_KEY.

    Requires the optional ``entsoe-py`` package. Up to 31 days may be requested
    explicitly. Forecasts use the day-ahead A01 process. Raw XML is retained so
    document publication and revision metadata can be inspected later. A modern
    API query of historical deliveries is NOT a verified historical forecast
    vintage; the sidecar records availability_basis='archive_unknown'. No issue
    or historical availability timestamp is inferred from this response.

    API reference: https://github.com/EnergieID/entsoe-py
    """
    start_utc = require_aware_timestamp(start, "start").tz_convert("UTC")
    end_utc = require_aware_timestamp(end, "end").tz_convert("UTC")
    if end_utc <= start_utc or end_utc - start_utc > pd.Timedelta(days=31):
        raise ValueError("Request must cover a positive period of at most 31 days")
    if data_kind not in {"forecast", "observation"}:
        raise ValueError("data_kind must be forecast or observation")
    path = Path(path)
    if path.suffix.lower() != ".xml":
        raise ValueError("ENTSO-E raw snapshot path must end in .xml")
    api_key = os.environ.get("ENTSOE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set ENTSOE_API_KEY in your environment; do not put it in source code")
    try:
        from entsoe import EntsoeRawClient
    except ImportError as exc:
        raise ImportError("Install the optional entsoe-py dependency to fetch ENTSO-E data") from exc
    client = EntsoeRawClient(api_key=api_key)
    if data_kind == "forecast":
        xml = client.query_wind_and_solar_forecast(
            "DE_LU", start=start_utc, end=end_utc, process_type="A01"
        )
    else:
        xml = client.query_generation("DE_LU", start=start_utc, end=end_utc)
    if not isinstance(xml, str) or not xml.lstrip().startswith("<"):
        raise ValueError("ENTSO-E did not return an XML document")
    provenance = {
        "source": "https://transparency.entsoe.eu/",
        "data_kind": data_kind,
        "retrieved_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "availability_basis": "archive_unknown",
        "point_in_time_verified": False,
        "format": "raw_xml",
        "query": {
            "area": "DE_LU", "start_utc": start_utc.isoformat(), "end_utc": end_utc.isoformat(),
            "document_type": "A69" if data_kind == "forecast" else "A75",
            "process_type": "A01" if data_kind == "forecast" else "A16",
        },
        "note": "Retrieved now; historical issue and pre-auction availability are not verified.",
    }
    return _write_snapshot(path, xml.encode("utf-8"), provenance)
