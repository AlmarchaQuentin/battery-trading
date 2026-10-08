"""Capacity-weighted regional wind and solar generation baselines.

Power is interval-average MW; solar capacity is DC MWp. These illustrative fleet
parameters require calibration on training data before use in a trading model.
No weather observations, retrospective capacity snapshots, or unverified
forecast availability are accepted by the forecasting entry point.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .data import select_forecast_vintage
from .time import (
    aware_utc_series,
    require_aware_timestamp,
    require_delivery_index,
    validate_interval,
)

TECHNOLOGIES = ("wind_onshore", "wind_offshore", "solar")


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    if not frame.columns.is_unique:
        raise ValueError("Column names must be unique")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def _numeric(series: pd.Series, name: str, lower: float, upper: float = np.inf) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"{name} must be numeric, not boolean")
    values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < lower).any() or (values > upper).any():
        raise ValueError(f"{name} must be finite and between {lower} and {upper}")
    return values


def assign_grid_regions(installations: pd.DataFrame, cell_degrees: float = 0.5) -> pd.DataFrame:
    """Assign stable lat/lon grid cells, separating fleets by technology later.

    The grid is a simple baseline, not an administrative boundary or equal-area
    partition. Offshore sites can therefore retain their real marine locations.
    Missing coordinates must be repaired or excluded with a reported capacity
    coverage calculation before calling this function.
    """
    if not np.isfinite(cell_degrees) or not 0 < cell_degrees <= 5:
        raise ValueError("cell_degrees must be finite and in (0, 5]")
    _require_columns(installations, ["latitude", "longitude"])
    result = installations.copy()
    lat = _numeric(result.latitude, "latitude", -90, 90)
    lon = _numeric(result.longitude, "longitude", -180, 180)
    lat_cells = np.floor((lat + 90) / cell_degrees).astype(int)
    lon_cells = np.floor((lon + 180) / cell_degrees).astype(int)
    result["region_id"] = [f"grid_{cell_degrees:g}_{a}_{b}" for a, b in zip(lat_cells, lon_cells)]
    return result


def aggregate_capacity(installations: pd.DataFrame, as_of: str | pd.Timestamp) -> pd.DataFrame:
    """Aggregate a normalized, German-only installation snapshot known as of an instant.

    Required columns: installation_id, region_id, technology, capacity_mw,
    latitude, longitude, commissioned_at_utc, known_at_utc. Optional
    retired_at_utc is exclusive. All instants must contain UTC offsets.
    known_at_utc means genuine snapshot/publication availability, not the
    commissioning date. One row per installation; versioned snapshots should
    be selected before this call. Wind uses electrical MW; solar uses DC MWp.
    """
    cutoff = require_aware_timestamp(as_of, "as_of")
    if installations.attrs.get("provenance", {}).get("availability_basis") == "archive_unknown":
        raise ValueError("Retrospective capacity availability is unknown; use a dated verified snapshot")
    columns = ["installation_id", "region_id", "technology", "capacity_mw", "latitude", "longitude",
               "commissioned_at_utc", "known_at_utc"]
    _require_columns(installations, columns)
    frame = installations.copy()
    for column in ("installation_id", "region_id"):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{column} must be non-missing and non-empty")
    if frame.installation_id.duplicated().any():
        raise ValueError("Duplicate installation_id; select one snapshot row per installation")
    if not frame.technology.isin(TECHNOLOGIES).all():
        raise ValueError(f"technology must be one of {TECHNOLOGIES}")
    frame["capacity_mw"] = _numeric(frame.capacity_mw, "capacity_mw", 0)
    if frame.capacity_mw.eq(0).any():
        raise ValueError("capacity_mw must be strictly positive")
    frame["latitude"] = _numeric(frame.latitude, "latitude", -90, 90)
    frame["longitude"] = _numeric(frame.longitude, "longitude", -180, 180)
    for column in ("commissioned_at_utc", "known_at_utc"):
        frame[column] = aware_utc_series(frame[column], column)
    if "retired_at_utc" in frame:
        present = frame.retired_at_utc.notna()
        retired = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        retired.loc[present] = aware_utc_series(frame.loc[present, "retired_at_utc"], "retired_at_utc")
        if (retired[present] <= frame.loc[present, "commissioned_at_utc"]).any():
            raise ValueError("retirement must follow commissioning")
        active = retired.isna() | (retired > cutoff)
    else:
        active = pd.Series(True, index=frame.index)
    active &= (frame.known_at_utc <= cutoff) & (frame.commissioned_at_utc <= cutoff)
    frame = frame.loc[active]
    rows = []
    for (region, technology), group in frame.groupby(["region_id", "technology"], sort=True):
        weight = group.capacity_mw.to_numpy()
        rows.append({
            "region_id": region, "technology": technology, "capacity_mw": float(weight.sum()),
            "latitude": float(np.average(group.latitude, weights=weight)),
            "longitude": float(np.average(group.longitude, weights=weight)),
            "installation_count": len(group), "available_at_utc": group.known_at_utc.max(),
            "capacity_as_of_utc": cutoff,
        })
    return pd.DataFrame(rows, columns=["region_id", "technology", "capacity_mw", "latitude", "longitude",
                                      "installation_count", "available_at_utc", "capacity_as_of_utc"])


@dataclass(frozen=True)
class WindModel:
    """Generic cubic fleet curve; parameters are assumptions, not measured Germany values."""

    cut_in_ms: float = 3.0
    rated_ms: float = 12.0
    cut_out_ms: float = 25.0
    hub_height_m: float = 100.0
    shear_exponent: float = 0.14
    availability: float = 0.95
    curtailment_fraction: float = 0.0
    density_correction: bool = False

    def __post_init__(self) -> None:
        numeric = [value for key, value in asdict(self).items() if key != "density_correction"]
        if not np.isfinite(numeric).all():
            raise ValueError("Wind model parameters must be finite")
        if not 0 <= self.cut_in_ms < self.rated_ms < self.cut_out_ms:
            raise ValueError("Require 0 <= cut-in < rated < cut-out speeds")
        if self.hub_height_m <= 0 or not 0 <= self.shear_exponent <= 1:
            raise ValueError("Invalid hub height or shear exponent")
        if not 0 <= self.availability <= 1 or not 0 <= self.curtailment_fraction <= 1:
            raise ValueError("availability and curtailment_fraction must be in [0, 1]")

    def capacity_factor(self, wind_speed_ms: np.ndarray) -> np.ndarray:
        """Map non-negative hub-height m/s to bounded pre-loss output fraction."""
        speed = np.asarray(wind_speed_ms, dtype=float)
        if not np.isfinite(speed).all() or (speed < 0).any():
            raise ValueError("wind speed must be finite and non-negative")
        ramp = (speed ** 3 - self.cut_in_ms ** 3) / (self.rated_ms ** 3 - self.cut_in_ms ** 3)
        return np.where((speed >= self.cut_in_ms) & (speed < self.cut_out_ms), np.clip(ramp, 0, 1), 0)


@dataclass(frozen=True)
class SolarModel:
    """GHI/horizontal PV baseline, or optional pvlib transposition for a tilted fleet.

    Solar capacity is DC MWp. DC/AC ratio sets the AC clipping ceiling. The
    default 0-degree tilt intentionally needs only GHI and temperature; it is
    a crude proxy. Nonzero tilt requires DNI, DHI and the optional solar extra.
    """

    tilt_deg: float = 0.0
    azimuth_deg: float = 180.0
    temperature_coefficient: float = -0.004
    noct_c: float = 45.0
    system_loss_fraction: float = 0.14
    inverter_efficiency: float = 0.96
    dc_ac_ratio: float = 1.2
    availability: float = 0.98
    curtailment_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Solar model parameters must be finite")
        if not 0 <= self.tilt_deg <= 90 or not 0 <= self.azimuth_deg < 360:
            raise ValueError("Invalid tilt or azimuth")
        if not -0.02 <= self.temperature_coefficient <= 0 or not 20 <= self.noct_c <= 80:
            raise ValueError("Invalid temperature coefficient or NOCT")
        if self.dc_ac_ratio <= 0:
            raise ValueError("dc_ac_ratio must be positive")
        for value in (self.system_loss_fraction, self.inverter_efficiency, self.availability,
                      self.curtailment_fraction):
            if not 0 <= value <= 1:
                raise ValueError("Loss, efficiency, availability and curtailment fractions must be in [0, 1]")


def _solar_power(weather: pd.DataFrame, capacity: pd.Series, model: SolarModel,
                 duration: pd.Timedelta) -> np.ndarray:
    _require_columns(weather, ["ghi_wm2", "temperature_c"])
    ghi = _numeric(weather.ghi_wm2, "ghi_wm2", 0, 1600)
    ambient = _numeric(weather.temperature_c, "temperature_c", -80, 70)
    poa = ghi
    if model.tilt_deg != 0:
        _require_columns(weather, ["dni_wm2", "dhi_wm2"])
        dni = _numeric(weather.dni_wm2, "dni_wm2", 0, 1600)
        dhi = _numeric(weather.dhi_wm2, "dhi_wm2", 0, 1600)
        try:
            import pvlib
        except ImportError as exc:
            raise ImportError("Tilted PV requires pip install 'de-lu-features[solar]'") from exc
        midpoint = pd.DatetimeIndex(weather.delivery_start_utc) + duration / 2
        position = pvlib.solarposition.get_solarposition(midpoint, capacity.latitude, capacity.longitude)
        poa = np.asarray(pvlib.irradiance.get_total_irradiance(
            model.tilt_deg, model.azimuth_deg, position.apparent_zenith.to_numpy(),
            position.azimuth.to_numpy(), dni, ghi, dhi, model="isotropic"
        )["poa_global"])
        poa = np.where(position.apparent_zenith.to_numpy() >= 90, 0, poa)
    cell_temperature = ambient + (model.noct_c - 20) * poa / 800
    dc_fraction = poa / 1000 * np.maximum(0, 1 + model.temperature_coefficient * (cell_temperature - 25))
    ac_fraction = np.minimum(dc_fraction * (1 - model.system_loss_fraction) * model.inverter_efficiency,
                             1 / model.dc_ac_ratio)
    return capacity.capacity_mw * ac_fraction * model.availability * (1 - model.curtailment_fraction)


def predict_generation(
    weather: pd.DataFrame,
    capacity: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    delivery_index: pd.DatetimeIndex,
    interval: str = "1h",
    *,
    onshore_model: WindModel | None = None,
    offshore_model: WindModel | None = None,
    solar_model: SolarModel | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (national, regional) MW forecasts for a specified delivery grid.

    Weather rows must carry issue/availability times and forecast provenance;
    meteorological variables ideally are interval means: wind_speed_100m_ms,
    ghi_wm2, temperature_c. The live collector explicitly labels instantaneous
    wind/temperature/pressure proxies at interval end. delivery_end_utc prevents mixing
    of hourly and quarter-hourly inputs. No interpolation fills missing regions.
    Regional weather is keyed by (region_id, technology) when that column is
    present, otherwise a region can share a representative point across fleets.
    Capacity requires all three technologies so a missing fleet is never zeroed.
    All model parameters, including calibration, must be chosen before cutoff.
    """
    cutoff = require_aware_timestamp(cutoff, "cutoff")
    index = require_delivery_index(delivery_index)
    duration = validate_interval(interval)
    if index.empty or (len(index) > 1 and not (index[1:] - index[:-1] == duration).all()):
        raise ValueError("delivery_index must be non-empty and match interval")
    if not (index.floor(duration) == index).all():
        raise ValueError("delivery_index must align with the UTC delivery interval grid")
    if cutoff >= index.min():
        raise ValueError("Forecast cutoff must precede every delivery interval")
    _require_columns(capacity, ["region_id", "technology", "capacity_mw", "latitude", "longitude",
                               "available_at_utc", "capacity_as_of_utc"])
    capacity = capacity.copy()
    if capacity.duplicated(["region_id", "technology"]).any():
        raise ValueError("Capacity contains duplicate region/technology pairs")
    if set(capacity.technology) != set(TECHNOLOGIES):
        raise ValueError("Capacity must include wind_onshore, wind_offshore and solar explicitly")
    if capacity.region_id.isna().any() or capacity.region_id.astype(str).str.strip().eq("").any():
        raise ValueError("Capacity region_id must be non-missing")
    for column in ("available_at_utc", "capacity_as_of_utc"):
        capacity[column] = aware_utc_series(capacity[column], column)
        if (capacity[column] > cutoff).any():
            raise ValueError(f"{column} exceeds forecast cutoff; retrospective capacity is not allowed")
    if (capacity.available_at_utc > capacity.capacity_as_of_utc).any():
        raise ValueError("Capacity cannot be available after its declared as-of instant")
    capacity["capacity_mw"] = _numeric(capacity.capacity_mw, "capacity_mw", np.finfo(float).tiny)
    capacity["latitude"] = _numeric(capacity.latitude, "latitude", -90, 90)
    capacity["longitude"] = _numeric(capacity.longitude, "longitude", -180, 180)
    _require_columns(weather, ["delivery_end_utc"])
    selected = select_forecast_vintage(weather, cutoff)
    selected["delivery_end_utc"] = aware_utc_series(selected.delivery_end_utc, "delivery_end_utc")
    if not ((selected.delivery_end_utc - selected.delivery_start_utc) == duration).all():
        raise ValueError("Weather delivery intervals do not match requested interval")
    selected = selected.loc[selected.delivery_start_utc.isin(index)]
    if "technology" not in selected:
        centroids = capacity.groupby("region_id")[["latitude", "longitude"]].nunique()
        if centroids.gt(1).any(axis=1).any():
            raise ValueError("Different fleet centroids in one region require technology-specific weather")
    onshore = onshore_model or WindModel()
    offshore = offshore_model or WindModel(rated_ms=13, shear_exponent=0.10)
    solar = solar_model or SolarModel()
    frames = []
    for _, fleet in capacity.iterrows():
        mask = selected.region_id.eq(fleet.region_id)
        if "technology" in selected:
            mask &= selected.technology.eq(fleet.technology)
        regional_weather = selected.loc[mask].sort_values("delivery_start_utc").copy()
        if not pd.DatetimeIndex(regional_weather.delivery_start_utc).equals(index):
            raise ValueError(f"Missing or duplicate weather intervals for {fleet.region_id}/{fleet.technology}")
        for coordinate in ("latitude", "longitude"):
            column = f"requested_{coordinate}"
            if column in regional_weather:
                values = _numeric(regional_weather[column], column, -180, 180)
                if not np.allclose(values, fleet[coordinate], rtol=0, atol=1e-6):
                    raise ValueError(f"Weather requested_{coordinate} differs from the fleet centroid")
        if fleet.technology == "solar":
            power = _solar_power(regional_weather, fleet, solar, duration)
        else:
            _require_columns(regional_weather, ["wind_speed_100m_ms"])
            model = onshore if fleet.technology == "wind_onshore" else offshore
            speed = _numeric(regional_weather.wind_speed_100m_ms, "wind_speed_100m_ms", 0, 100)
            hub_speed = speed * (model.hub_height_m / 100) ** model.shear_exponent
            equivalent_speed = hub_speed
            if model.density_correction:
                _require_columns(regional_weather, ["temperature_c", "pressure_pa"])
                temp = _numeric(regional_weather.temperature_c, "temperature_c", -80, 70)
                pressure = _numeric(regional_weather.pressure_pa, "pressure_pa", 30000, 110000)
                density = pressure / (287.05 * (temp + 273.15))
                equivalent_speed = hub_speed * (density / 1.225) ** (1 / 3)
            # Cut-out responds to physical wind speed, not the density-equivalent speed.
            factor = model.capacity_factor(np.minimum(equivalent_speed, np.nextafter(model.cut_out_ms, 0)))
            factor = np.where((hub_speed < model.cut_in_ms) | (hub_speed >= model.cut_out_ms), 0, factor)
            power = fleet.capacity_mw * factor * model.availability * (1 - model.curtailment_fraction)
        if not np.isfinite(power).all() or (power < 0).any():
            raise ValueError("Computed generation contains missing, nonfinite or negative power")
        out = regional_weather[["region_id", "delivery_start_utc", "delivery_end_utc",
                                "issued_at_utc", "available_at_utc", "source"]].copy()
        out["technology"] = fleet.technology
        out["generation_mw"] = power
        out["capacity_mw"] = fleet.capacity_mw
        out["capacity_available_at_utc"] = fleet.available_at_utc
        frames.append(out)
    regional = pd.concat(frames, ignore_index=True)
    national = regional.pivot_table(index="delivery_start_utc", columns="technology", values="generation_mw",
                                    aggfunc="sum").reindex(index)
    national.columns = [f"{technology}_mw" for technology in national.columns]
    national = national[[f"{technology}_mw" for technology in TECHNOLOGIES]]
    national["total_renewables_mw"] = national.sum(axis=1)
    national["delivery_end_utc"] = index + duration
    national["forecast_cutoff_utc"] = cutoff
    national.attrs["model_parameters"] = {"onshore": asdict(onshore), "offshore": asdict(offshore),
                                          "solar": asdict(solar)}
    return national, regional
