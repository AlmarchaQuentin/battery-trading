"""Merge normalized capacity/forecast snapshots with German calendar features."""

import argparse
import json
from pathlib import Path

import pandas as pd

from de_lu_features.calendar import build_calendar, make_delivery_index
from de_lu_features.data import read_snapshot_csv, write_snapshot_csv
from de_lu_features.renewables import aggregate_capacity, predict_generation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installations", type=Path, required=True, help="Normalized CSV + provenance sidecar")
    parser.add_argument("--weather", type=Path, required=True, help="Normalized forecast CSV + provenance sidecar")
    parser.add_argument("--start", required=True, help="Aware inclusive delivery start")
    parser.add_argument("--end", required=True, help="Aware exclusive delivery end")
    parser.add_argument("--cutoff", required=True, help="Aware information cutoff before delivery")
    parser.add_argument("--interval", choices=["1h", "15min"], default="1h")
    parser.add_argument("--state-weights", type=Path, help="JSON mapping all 16 codes to positive economic weights")
    parser.add_argument("--school-holidays", type=Path, help="CSV state,start_date,end_date (inclusive)")
    parser.add_argument("--school-coverage", type=Path, help="CSV state,start_date,end_date declaring complete lists")
    parser.add_argument("--output", type=Path, default=Path("outputs/features.csv"))
    args = parser.parse_args()
    installation_snapshot = read_snapshot_csv(args.installations)
    capacity = aggregate_capacity(installation_snapshot, args.cutoff)
    weather = read_snapshot_csv(args.weather)
    index = make_delivery_index(args.start, args.end, args.interval)
    generation, regional = predict_generation(weather, capacity, args.cutoff, index, args.interval)
    weights = json.loads(args.state_weights.read_text(encoding="utf-8")) if args.state_weights else None
    school = pd.read_csv(args.school_holidays) if args.school_holidays else None
    coverage = pd.read_csv(args.school_coverage) if args.school_coverage else None
    calendar = build_calendar(index, weights, school, school_holiday_coverage=coverage)
    output = generation.join(calendar).reset_index()
    metadata = {"decision_cutoff_utc": pd.Timestamp(args.cutoff).tz_convert("UTC").isoformat(),
                "calendar": calendar.attrs, "model_parameters": generation.attrs["model_parameters"],
                "weather_snapshot": str(args.weather), "capacity_snapshot": str(args.installations),
                "input_weather_provenance": weather.attrs.get("provenance"),
                "input_capacity_provenance": installation_snapshot.attrs.get("provenance"),
                "synthetic": any(frame.attrs.get("provenance", {}).get("metadata", {}).get("synthetic", False)
                                 for frame in (weather, installation_snapshot))}
    write_snapshot_csv(output, args.output, source="de-lu-features baseline", data_kind="forecast",
                       availability_basis="publication_verified", metadata=metadata)
    write_snapshot_csv(regional, args.output.with_name(args.output.stem + "_regional.csv"),
                       source="de-lu-features baseline", data_kind="forecast",
                       availability_basis="publication_verified", metadata=metadata)
    print(f"Exported {len(output)} delivery intervals to {args.output.resolve()}")


if __name__ == "__main__":
    main()
