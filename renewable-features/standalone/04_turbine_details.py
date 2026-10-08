"""Add MaStR source details and capacity-weighted summaries to mapped turbines.

No retirement date or turbine power curve is inferred. An optional user-reviewed
curve registry must identify the exact manufacturer/model/capacity/rotor variant.
This helper reads source CSVs but does not write files or download data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_COLUMNS = {
    "MaStR-Nr. der Einheit": "mastr_id",
    "Bundesland": "bundesland",
    "Ort": "locality",
    "Inbetriebnahmedatum der Einheit": "source_commissioning_date",
    "Datum der endgültigen Stilllegung": "decommissioning_date",
}
VARIANT_COLUMNS = ["manufacturer", "model", "capacity_mw", "rotor_diameter_m"]
CURVE_COLUMNS = [*VARIANT_COLUMNS, "speed_ms", "power_fraction", "source"]


def model_variant_key(manufacturer, model, capacity_mw, rotor_diameter_m):
    """Use the full recorded variant; missing attributes remain explicitly null."""
    values = [None if pd.isna(value) else value for value in
              (manufacturer, model, capacity_mw, rotor_diameter_m)]
    for position in (2, 3):
        if values[position] is not None:
            values[position] = float(values[position])
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_curve_registry(registry):
    """Validate explicit sourced curves for exact recorded turbine variants.

    CSV/DataFrame columns: manufacturer, model, capacity_mw, rotor_diameter_m,
    speed_ms, power_fraction, source. Manufacturer and model spelling must match
    the MaStR row exactly: aliases must be reviewed and entered explicitly.
    Each curve needs at least two distinct speeds and one consistent source.
    Missing points are absent observations, never invented zero-power points.
    Published curves can exceed nominal power slightly; preserve those points
    instead of clipping their normalized fractions to one.
    """
    curves = pd.read_csv(registry) if isinstance(registry, (str, Path)) else registry.copy()
    missing = set(CURVE_COLUMNS).difference(curves.columns)
    if missing:
        raise ValueError(f"Curve registry missing columns: {sorted(missing)}")
    for column in ("manufacturer", "model", "source"):
        if curves[column].isna().any() or curves[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Curve {column} must be recorded explicitly")
    for column in ("capacity_mw", "rotor_diameter_m", "speed_ms", "power_fraction"):
        curves[column] = pd.to_numeric(curves[column], errors="raise")
        if not np.isfinite(curves[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Curve {column} must contain finite values")
    if (curves[["capacity_mw", "rotor_diameter_m"]] <= 0).any().any():
        raise ValueError("Curve rated capacity and rotor diameter must be positive")
    if (curves.speed_ms < 0).any() or (curves.power_fraction < 0).any():
        raise ValueError("Curve speeds and power fractions must be nonnegative")
    curves["model_variant_key"] = [model_variant_key(*row) for row in
                                   curves[VARIANT_COLUMNS].itertuples(index=False, name=None)]
    curves = curves.drop_duplicates()
    if curves.duplicated(["model_variant_key", "speed_ms"]).any():
        raise ValueError("Conflicting curve values share a turbine variant and wind speed")
    for _, group in curves.groupby("model_variant_key", sort=False):
        if len(group) < 2 or group.source.nunique() != 1:
            raise ValueError("Each curve requires at least two speeds and one unambiguous source")
    return curves.sort_values(["model_variant_key", "speed_ms"]).reset_index(drop=True)


def enrich_turbines(turbines, raw_files, curve_registry=None):
    """Join source state/locality/dates by MaStR ID without dropping turbines.

    Blank source decommissioning dates become NaT with status 'not_recorded'.
    They do not prove a retirement date or future operating lifetime. Source
    locality is a registry address locality, separate from a nearest city.
    Curve matches require exact manufacturer, model, rated MW and rotor metres;
    incomplete or unmatched variants retain an explicit unknown status.
    """
    if turbines.mastr_id.isna().any() or turbines.mastr_id.duplicated().any():
        raise ValueError("Turbines require unique nonmissing MaStR IDs")
    sources = pd.concat([
        pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype="string", usecols=list(SOURCE_COLUMNS))
        for path in raw_files
    ], ignore_index=True).rename(columns=SOURCE_COLUMNS).drop_duplicates()
    if sources.mastr_id.isna().any() or sources.mastr_id.duplicated().any():
        raise ValueError("Source details contain missing IDs or conflicting rows for one ID")
    for date in ("source_commissioning_date", "decommissioning_date"):
        sources[date] = pd.to_datetime(sources[date], format="%d/%m/%Y", errors="raise")
    source_ids = set(sources.mastr_id)
    if not set(turbines.mastr_id).issubset(source_ids):
        raise ValueError("Source details do not cover every turbine ID")
    result = turbines.merge(sources, on="mastr_id", how="left", validate="one_to_one", sort=False)
    if "commissioning_date" in result:
        original_date = pd.to_datetime(result.commissioning_date, errors="raise")
        if not original_date.eq(result.source_commissioning_date).all():
            raise ValueError("Cleaned commissioning dates conflict with the original source")
        result["commissioning_date"] = original_date
    else:
        result["commissioning_date"] = result.source_commissioning_date
    result = result.drop(columns="source_commissioning_date")
    result["decommissioning_date_status"] = np.where(
        result.decommissioning_date.notna(), "recorded", "not_recorded"
    )
    result["model_variant_key"] = [model_variant_key(*row) for row in
                                   result[VARIANT_COLUMNS].itertuples(index=False, name=None)]
    result["power_curve_status"] = "not_supplied"
    result["power_curve_source"] = pd.Series(pd.NA, index=result.index, dtype="string")
    if curve_registry is not None:
        curves = load_curve_registry(curve_registry)
        curve_sources = curves.drop_duplicates("model_variant_key").set_index("model_variant_key").source
        matched = result.model_variant_key.isin(curve_sources.index)
        result.loc[matched, "power_curve_status"] = "exact_variant_registry_match"
        result.loc[~matched, "power_curve_status"] = "no_exact_variant_curve"
        result["power_curve_source"] = result.model_variant_key.map(curve_sources).astype("string")
    incomplete = result[VARIANT_COLUMNS].isna().any(axis=1)
    result.loc[incomplete, "power_curve_status"] = "incomplete_variant_metadata"
    return result


def _weighted_summary(group):
    total_capacity = group.capacity_mw.sum()
    summary = {}
    for field, label in (("hub_height_m", "hub_height"), ("rotor_diameter_m", "rotor_diameter")):
        known = group[field].notna()
        known_capacity = group.loc[known, "capacity_mw"].sum()
        summary[f"weighted_{label}_m"] = (
            (group.loc[known, field] * group.loc[known, "capacity_mw"]).sum() / known_capacity
            if known_capacity > 0 else np.nan
        )
        summary[f"{label}_known_capacity_mw"] = known_capacity
        summary[f"{label}_capacity_coverage_pct"] = known_capacity / total_capacity * 100
    summary.update({
        "min_rotor_diameter_m": group.rotor_diameter_m.min(),
        "max_rotor_diameter_m": group.rotor_diameter_m.max(),
        "earliest_commissioning_date": group.commissioning_date.min(),
        "latest_commissioning_date": group.commissioning_date.max(),
        "known_decommissioning_dates": int(group.decommissioning_date.notna().sum()),
        "manufacturer_count": group.manufacturer.nunique(),
        "manufacturers": "; ".join(sorted(group.manufacturer.dropna().astype(str).unique())),
        "model_variant_count": group.model_variant_key.nunique(),
        "matched_curve_turbines": int(group.power_curve_status.eq("exact_variant_registry_match").sum()),
        "matched_curve_capacity_mw": group.loc[
            group.power_curve_status.eq("exact_variant_registry_match"), "capacity_mw"
        ].sum(),
    })
    summary["curve_capacity_coverage_pct"] = summary["matched_curve_capacity_mw"] / total_capacity * 100
    return summary


def summarize_turbines(turbines):
    """Return per-cell weighted details and one row per exact fleet variant/cell.

    Weight averages by MW only where that measured attribute is recorded. The
    coverage percentages state the fraction of total cell MW represented by the
    average. Missing heights/rotors are excluded, never treated as zero. Turbines
    without cell_id cannot contribute to geographical summaries and remain in
    the caller's unlocated output. Input turbines themselves are not modified.
    """
    located = turbines.loc[turbines.cell_id.notna()].copy()
    if (located.capacity_mw <= 0).any() or not np.isfinite(located.capacity_mw).all():
        raise ValueError("Cell capacity weights must be positive finite MW")
    for field in ("hub_height_m", "rotor_diameter_m"):
        known = located[field].dropna()
        if not np.isfinite(known).all() or (known <= 0).any():
            raise ValueError(f"Recorded {field} must be positive and finite")
    records = [{"cell_id": cell, **_weighted_summary(group)} for cell, group in
               located.groupby("cell_id", sort=True)]
    cell_stats = pd.DataFrame.from_records(records)
    model_stats = located.groupby(
        ["cell_id", "model_variant_key", "manufacturer", "model", "capacity_mw", "rotor_diameter_m",
         "power_curve_status", "power_curve_source"], dropna=False, sort=True
    ).agg(
        turbine_count=("mastr_id", "size"), fleet_capacity_mw=("capacity_mw", "sum"),
        min_hub_height_m=("hub_height_m", "min"), max_hub_height_m=("hub_height_m", "max"),
        known_hub_heights=("hub_height_m", "count"),
        earliest_commissioning_date=("commissioning_date", "min"),
        latest_commissioning_date=("commissioning_date", "max"),
    ).reset_index().rename(columns={"capacity_mw": "rated_capacity_mw"})
    return cell_stats, model_stats
