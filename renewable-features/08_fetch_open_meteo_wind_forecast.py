"""Fetch an hourly, auction-time ECMWF forecast for occupied German wind cells.

Run after scripts 01 and 02 have created the turbine and 10 km grid CSVs.
The script requests one fixed ECMWF IFS 9 km run through Open-Meteo's Single
Runs API, stores the CSV plus compressed raw replies and a provenance manifest.
It estimates wind at each cell's capacity-weighted hub height from forecast
wind at 10, 100 and 200 m; this is a log-height interpolation, not a model field.

Install: pip install pandas
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


DOWNLOADS = Path.home() / "Downloads"
MAP_DIR = DOWNLOADS / "German wind map"
GRID_FILE = MAP_DIR / "German wind grid 10km.csv"
TURBINE_FILE = MAP_DIR / "Wind turbines with grid.csv"
OUTPUT_DIR = MAP_DIR / "Open-Meteo forecasts"
ENDPOINT = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"
MODEL_LABEL = "ECMWF IFS HRES 9 km"
VARIABLES = (
    "wind_speed_10m,wind_speed_100m,wind_speed_200m,"
    "wind_direction_100m,wind_direction_200m,"
    "temperature_2m,dew_point_2m,surface_pressure"
)
WIND_LEVELS_M = (10.0, 100.0, 200.0)
BATCH_SIZE = 25
REQUEST_PAUSE_SECONDS = 2.5
HOURS_AHEAD = 72
MAX_RESPONSE_BYTES = 8_000_000
R_DRY = 287.05
R_VAPOUR = 461.495
GRAVITY = 9.80665


def default_run(now: datetime) -> datetime:
    """Choose a recent fixed IFS cycle normally available before the auction.

    The 00 UTC cycle is preferred once it has had time to become available.
    Before then, use yesterday's 18 UTC cycle. Open-Meteo notes global-model
    processing commonly takes 4–6 hours; this is a planning rule, not a service
    availability guarantee. An explicit --run can override it.
    """
    now = now.astimezone(timezone.utc)
    today_00 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return today_00 if now >= today_00 + timedelta(hours=6) else today_00 - timedelta(hours=6)


def parse_run(value: str | None) -> datetime:
    if value is None:
        return default_run(datetime.now(timezone.utc))
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("--run must include a UTC timezone, e.g. 2026-10-04T18:00Z")
    parsed = parsed.astimezone(timezone.utc)
    if parsed.minute or parsed.second or parsed.hour not in (0, 6, 12, 18):
        raise ValueError("ECMWF IFS runs must use 00, 06, 12 or 18 UTC")
    return parsed


def load_locations() -> pd.DataFrame:
    if not GRID_FILE.exists() or not TURBINE_FILE.exists():
        raise FileNotFoundError("Run 01 and 02 first; the mapped grid and turbines CSVs are required.")
    grid = pd.read_csv(GRID_FILE)
    turbines = pd.read_csv(TURBINE_FILE)
    required_grid = {"cell_id", "turbine_count", "capacity_mw", "center_latitude",
                     "center_longitude", "bundesland", "weighted_hub_height_m",
                     "land_elevation_mean_m", "fleet_classification"}
    required_turbines = {"cell_id", "mastr_id", "latitude", "longitude", "capacity_mw",
                         "hub_height_m", "wind_location"}
    if not required_grid.issubset(grid.columns) or not required_turbines.issubset(turbines.columns):
        raise ValueError("Input CSV columns do not match the outputs of scripts 01–02.")

    occupied = grid.loc[grid.turbine_count > 0].copy()
    turbines = turbines.loc[turbines.cell_id.notna()].copy()
    turbines["latitude"] = pd.to_numeric(turbines.latitude, errors="coerce")
    turbines["longitude"] = pd.to_numeric(turbines.longitude, errors="coerce")
    turbines["capacity_mw"] = pd.to_numeric(turbines.capacity_mw, errors="coerce")
    turbines["hub_height_m"] = pd.to_numeric(turbines.hub_height_m, errors="coerce")
    turbines = turbines.dropna(subset=["latitude", "longitude"])
    turbines = turbines[turbines.wind_location.isin(["onshore", "offshore"])]

    # One representative location and capacity-weighted hub height per cell.
    grouped = []
    for (cell_id, wind_location), rows in turbines.groupby(["cell_id", "wind_location"], sort=False):
        grouped.append({
            "cell_id": cell_id,
            "wind_location": wind_location,
            "request_latitude": rows.latitude.mean(),
            "request_longitude": rows.longitude.mean(),
            "unit_count_with_coordinates": len(rows),
        })
    sites = pd.DataFrame(grouped)
    locations = sites.merge(occupied, on="cell_id", how="inner", validate="many_to_one")
    if locations.empty:
        raise ValueError("No occupied grid cells have turbine coordinates and recognized on/offshore labels.")
    return locations.sort_values(["wind_location", "cell_id"]).reset_index(drop=True)


def download(url: str) -> tuple[bytes, datetime]:
    request = urllib.request.Request(url, headers={"User-Agent": "German-wind-forecast/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ValueError("Open-Meteo response exceeded the 8 MB safety limit.")
            return body, datetime.now(timezone.utc)
        except urllib.error.HTTPError as exc:
            detail = exc.read(500).decode("utf-8", errors="replace")
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 4:
                raise RuntimeError(f"Open-Meteo HTTP {exc.code}: {detail}") from exc
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else 30.0 * (attempt + 1)
                except ValueError:
                    delay = 30.0 * (attempt + 1)
                print(f"Open-Meteo rate limit; retrying in {delay:.0f} seconds.", flush=True)
            else:
                delay = 1.0 * (attempt + 1)
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 4:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError("Unreachable retry state")


def choose_hub_wind(speed_10: float, speed_100: float, speed_200: float, height: float) -> float | None:
    """Interpolate forecast speed linearly in log(height) between model levels."""
    if not math.isfinite(height) or height < 10 or height > 200:
        return None
    if height <= 100:
        low_z, high_z, low_speed, high_speed = 10.0, 100.0, speed_10, speed_100
    else:
        low_z, high_z, low_speed, high_speed = 100.0, 200.0, speed_100, speed_200
    fraction = math.log(height / low_z) / math.log(high_z / low_z)
    return low_speed + fraction * (high_speed - low_speed)


def air_density(temperature_c: float, dew_point_c: float, pressure_hpa: float,
                hub_height_m: float) -> tuple[float, float]:
    """Return moist-air density at ground and estimated turbine hub height."""
    temp_k = temperature_c + 273.15
    dew_k = dew_point_c + 273.15
    pressure_pa = pressure_hpa * 100.0
    vapour_pa = 611.2 * math.exp(17.67 * (dew_k - 273.15) / (dew_k - 29.65))
    vapour_pa = min(max(vapour_pa, 0.0), pressure_pa * 0.99)

    def density_at(pressure: float) -> float:
        vapour = min(vapour_pa, pressure * 0.99)
        return (pressure - vapour) / (R_DRY * temp_k) + vapour / (R_VAPOUR * temp_k)

    rho_ground = density_at(pressure_pa)
    if not math.isfinite(hub_height_m) or hub_height_m < 0:
        return rho_ground, math.nan
    # Hydrostatic pressure reduction; temperature and humidity are held constant
    # because this model has no directly requested 100 m thermodynamic profile.
    virtual_temp = temp_k * (1.0 + 0.61 * (0.622 * vapour_pa / max(pressure_pa - vapour_pa, 1.0)))
    hub_pressure = pressure_pa * math.exp(-GRAVITY * hub_height_m / (R_DRY * virtual_temp))
    return rho_ground, density_at(hub_pressure)


def locations_in_response(payload: object, count: int) -> list[dict]:
    if isinstance(payload, dict):
        responses = [payload]
    elif isinstance(payload, list):
        responses = payload
    else:
        raise ValueError("Unexpected Open-Meteo JSON response shape.")
    if len(responses) != count or any(not isinstance(item, dict) for item in responses):
        raise ValueError(f"Expected {count} location responses, received {len(responses)}.")
    return responses


def collect(run: datetime, locations: pd.DataFrame, hours: int) -> tuple[pd.DataFrame, list[dict]]:
    records: list[dict] = []
    receipts: list[dict] = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = OUTPUT_DIR / "raw_responses"
    raw_dir.mkdir(exist_ok=True)
    run_tag = run.strftime("%Y%m%dT%H00Z")

    for wind_location, group in locations.groupby("wind_location", sort=True):
        use_sea = wind_location == "offshore"
        for batch_number, offset in enumerate(range(0, len(group), BATCH_SIZE), start=1):
            batch = group.iloc[offset:offset + BATCH_SIZE]
            latitudes = ",".join(f"{value:.6f}" for value in batch.request_latitude)
            longitudes = ",".join(f"{value:.6f}" for value in batch.request_longitude)
            elevations = ",".join(
                "0" if use_sea or pd.isna(value) else f"{float(value):.1f}"
                for value in batch.land_elevation_mean_m
            )
            parameters = {
                "latitude": latitudes,
                "longitude": longitudes,
                "elevation": elevations,
                "hourly": VARIABLES,
                "models": MODEL,
                "run": run.strftime("%Y-%m-%dT%H:%M"),
                # Single Runs requires forecast_hours relative to the run;
                # start_hour/end_hour are rejected by this endpoint.
                "forecast_hours": hours + 1,
                "timezone": "UTC",
                "timeformat": "iso8601",
                "wind_speed_unit": "ms",
                "temperature_unit": "celsius",
                "cell_selection": "sea" if use_sea else "land",
            }
            url = ENDPOINT + "?" + urllib.parse.urlencode(parameters)
            raw_name = f"{run_tag}_{wind_location}_{batch_number:03d}.json.gz"
            raw_path = raw_dir / raw_name
            if raw_path.exists():
                body = gzip.decompress(raw_path.read_bytes())
                retrieved = datetime.fromtimestamp(raw_path.stat().st_mtime, timezone.utc)
            else:
                body, retrieved = download(url)
                raw_path.write_bytes(gzip.compress(body, mtime=0))
                time.sleep(REQUEST_PAUSE_SECONDS)
                print(f"  {wind_location}: {min(offset + len(batch), len(group)):,}/{len(group):,} cells downloaded.", flush=True)
            payload = json.loads(body)
            responses = locations_in_response(payload, len(batch))
            digest = hashlib.sha256(body).hexdigest()
            receipts.append({
                "wind_location": wind_location,
                "batch": batch_number,
                "cell_count": len(batch),
                "request_url": url,
                "retrieved_at_utc": retrieved.isoformat(),
                "sha256_uncompressed_response": digest,
                "raw_response_file": f"raw_responses/{raw_name}",
            })

            for site, response in zip(batch.itertuples(index=False), responses):
                hourly = response.get("hourly", {})
                units = response.get("hourly_units", {})
                if units.get("wind_speed_10m") != "m/s" or units.get("wind_speed_100m") != "m/s" or units.get("wind_speed_200m") != "m/s":
                    raise ValueError("Open-Meteo wind speed units were missing or not m/s.")
                if units.get("temperature_2m") != "°C" or units.get("dew_point_2m") != "°C" or units.get("surface_pressure") != "hPa":
                    raise ValueError("Open-Meteo temperature/pressure units were missing or unexpected.")
                hourly_times = hourly.get("time", [])
                expected = [run + timedelta(hours=i) for i in range(hours + 1)]
                parsed_times = []
                for value in hourly_times:
                    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                    parsed_times.append(parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc))
                if parsed_times != expected:
                    raise ValueError(f"Unexpected hourly time range for {site.cell_id}; requested run {run.isoformat()}.")
                variable_names = VARIABLES.split(",")
                for name in variable_names:
                    if not isinstance(hourly.get(name), list) or len(hourly[name]) != len(expected):
                        raise ValueError(f"Missing/misaligned forecast variable {name} for {site.cell_id}.")

                for index, valid_at in enumerate(parsed_times):
                    speed_10 = float(hourly["wind_speed_10m"][index])
                    speed_100 = float(hourly["wind_speed_100m"][index])
                    speed_200 = float(hourly["wind_speed_200m"][index])
                    temperature = float(hourly["temperature_2m"][index])
                    dew_point = float(hourly["dew_point_2m"][index])
                    pressure = float(hourly["surface_pressure"][index])
                    height = float(site.weighted_hub_height_m) if pd.notna(site.weighted_hub_height_m) else math.nan
                    rho_ground, rho_hub = air_density(temperature, dew_point, pressure, height)
                    records.append({
                        "cell_id": site.cell_id,
                        "wind_location": site.wind_location,
                        "forecast_valid_at_utc": valid_at.isoformat(),
                        "forecast_run_utc": run.isoformat(),
                        "turbine_count": int(site.turbine_count),
                        "capacity_mw": float(site.capacity_mw),
                        "bundesland": site.bundesland,
                        "cell_center_latitude": float(site.center_latitude),
                        "cell_center_longitude": float(site.center_longitude),
                        "weather_request_latitude": float(site.request_latitude),
                        "weather_request_longitude": float(site.request_longitude),
                        "weather_grid_latitude": response.get("latitude"),
                        "weather_grid_longitude": response.get("longitude"),
                        "weather_grid_elevation_m": response.get("elevation"),
                        "weighted_hub_height_m": height,
                        "wind_speed_10m_ms": speed_10,
                        "wind_speed_100m_ms": speed_100,
                        "wind_speed_200m_ms": speed_200,
                        "wind_direction_100m_deg": hourly["wind_direction_100m"][index],
                        "wind_direction_200m_deg": hourly["wind_direction_200m"][index],
                        "wind_speed_at_weighted_hub_estimate_ms": choose_hub_wind(speed_10, speed_100, speed_200, height),
                        "temperature_2m_c": temperature,
                        "dew_point_2m_c": dew_point,
                        "surface_pressure_hpa": pressure,
                        "air_density_near_surface_kg_m3": rho_ground,
                        "air_density_at_hub_estimate_kg_m3": rho_hub,
                        "weather_model": MODEL_LABEL,
                        "retrieved_at_utc": retrieved.isoformat(),
                    })
    return pd.DataFrame(records), receipts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Explicit ECMWF UTC cycle, e.g. 2026-10-04T18:00Z; default chooses 00Z after ~06Z, otherwise previous 18Z.")
    parser.add_argument("--hours", type=int, default=HOURS_AHEAD, help="Forecast span from the run initialization (1–90 h; default 72).")
    args = parser.parse_args()
    if not 1 <= args.hours <= 90:
        parser.error("--hours must be from 1 to 90 so the output remains hourly.")
    run = parse_run(args.run)
    retrieved_at = datetime.now(timezone.utc)
    locations = load_locations()
    print(f"Requesting {len(locations):,} occupied cells with {MODEL_LABEL}, run {run:%Y-%m-%d %H:%M UTC}.")
    print(f"Forecast window: {run:%Y-%m-%d %H:%M UTC} to {run + timedelta(hours=args.hours):%Y-%m-%d %H:%M UTC}.")
    forecasts, receipts = collect(run, locations, args.hours)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_tag = run.strftime("%Y%m%dT%H00Z")
    snapshot_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = OUTPUT_DIR / f"German wind hourly forecast {run_tag} captured {snapshot_tag}.csv"
    metadata_path = csv_path.with_suffix(".metadata.json")
    forecasts.to_csv(csv_path, index=False, encoding="utf-8-sig")
    forecast_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    retrieved_at = datetime.now(timezone.utc)
    auction_cutoff = datetime.now(ZoneInfo("Europe/Berlin")).replace(hour=12, minute=0, second=0, microsecond=0)
    metadata = {
        "source": "Open-Meteo Single Runs API",
        "endpoint": ENDPOINT,
        "model_id": MODEL,
        "model_label": MODEL_LABEL,
        "model_run_initialization_utc": run.isoformat(),
        "retrieved_at_utc": retrieved_at.isoformat(),
        "run_initialization_is_not_publication_time": True,
        "capture_precedes_today_day_ahead_gate_closure": retrieved_at.astimezone(ZoneInfo("Europe/Berlin")) < auction_cutoff,
        "day_ahead_gate_closure_local_reference": "12:00 Europe/Berlin; check applicable market calendar/rules",
        "forecast_hours_from_run": args.hours,
        "forecast_csv_sha256": forecast_hash,
        "occupied_cells_with_coordinates": int(len(locations)),
        "onshore_cells": int((locations.wind_location == "onshore").sum()),
        "offshore_cells": int((locations.wind_location == "offshore").sum()),
        "cells_missing_known_hub_height": int(locations.weighted_hub_height_m.isna().sum()),
        "rows": int(len(forecasts)),
        "hourly_variables_requested": VARIABLES.split(","),
        "wind_speed_levels_m": list(WIND_LEVELS_M),
        "hub_speed_method": "Log-height interpolation between 10, 100 and 200 m model forecast levels; no stability correction.",
        "hub_density_method": "Moist-air ideal-gas density using 2 m temperature/dew point and surface pressure, with hydrostatic pressure adjustment to hub height and constant temperature/humidity.",
        "spatial_method": "Average turbine coordinates within each occupied cell; Open-Meteo returns its selected weather-grid coordinates separately.",
        "raw_response_receipts": receipts,
        "licence_attribution": "Open-Meteo weather data are CC BY 4.0; credit Open-Meteo and underlying model providers and identify modifications. Verify current terms for commercial use.",
        "documentation": [
            "https://open-meteo.com/en/docs/single-runs-api",
            "https://open-meteo.com/en/docs/ecmwf-api",
            "https://open-meteo.com/en/docs/model-updates",
            "https://open-meteo.com/en/pricing",
        ],
        "notes": [
            "The chosen 00/18 UTC fixed run provides a coherent, archived model vintage; the live best-match API can mix runs/models and does not preserve a single run.",
            "retrieved_at_utc proves when this script obtained the response; it does not prove the run became available at that time in every market user's system.",
            "The default cycle selection uses a 6-hour global-model processing buffer, based on typical documentation, not a guaranteed release time.",
            "The 10 km cell is represented by the mean coordinates of its registered turbine sites; the actual model grid can be several kilometres away.",
            "Forecast values are model-grid forecasts, not local turbine measurements or generation forecasts.",
        ],
        "input_files": [str(GRID_FILE), str(TURBINE_FILE)],
        "output_csv": str(csv_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(forecasts):,} hourly cell rows to: {csv_path}")
    print(f"Saved run, availability and source details to: {metadata_path}")
    print(f"Cells: {metadata['onshore_cells']:,} onshore, {metadata['offshore_cells']:,} offshore; retrieval before today's 12:00 Berlin gate closure: {metadata['capture_precedes_today_day_ahead_gate_closure']}.")


if __name__ == "__main__":
    main()
