"""Run the original wind scripts with portable project-relative data paths.

Examples (from the repository root)::

    python scripts/run_wind_pipeline.py prepare --check
    python scripts/run_wind_pipeline.py prepare
    python scripts/run_wind_pipeline.py inventory
    python scripts/run_wind_pipeline.py forecast --run 2026-10-05T00:00Z --hours 48

Map and inventory reuse available caches and may download missing sources.
Keep the map cache, curve cache, reviewed-source manifest and source receipts
with your shared snapshot to reproduce the same source data. Forecast collection
may contact Open-Meteo even with an explicit cycle; share its saved CSV and
matching metadata manifest for an identical archived result.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib import import_module, util
from pathlib import Path
import sys
from types import ModuleType
from typing import Iterator


SOURCE_ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "prepare": "01_prepare_wind_turbines",
    "map": "02_map_wind_turbines",
    "inventory": "05_inventory_power_curves",
    "proxy": "07_assign_proxy_curves",
    "forecast": "08_fetch_open_meteo_wind_forecast",
}
RAW_NAMES = ("German wind farms.csv", "German wind farms part 2.csv")


def stage_paths(stage: str, root: Path) -> dict[str, object]:
    """Explicit overrides for every input/output global used by each script."""
    raw = [root / "data" / "raw" / name for name in RAW_NAMES]
    cleaned = root / "outputs" / "01_german_wind_turbines_cleaned.csv"
    mapped = root / "outputs" / "02_wind_map"
    curves = root / "outputs" / "05_power_curves"
    return {
        "prepare": {"INPUT_FILES": raw, "OUTPUT_FILE": cleaned},
        "map": {
            "INPUT_FILE": cleaned, "RAW_FILES": raw, "OUTPUT_DIR": mapped,
            "CURVE_REGISTRY": mapped / "Reviewed turbine power curves.csv",
        },
        "inventory": {"INPUT_FILE": cleaned, "OUTPUT_DIR": curves},
        "proxy": {"TURBINE_FILE": cleaned, "DATA_DIR": curves},
        "forecast": {
            "MAP_DIR": mapped, "GRID_FILE": mapped / "German wind grid 10km.csv",
            "TURBINE_FILE": mapped / "Wind turbines with grid.csv",
            "OUTPUT_DIR": mapped / "Open-Meteo forecasts",
        },
    }[stage]


def required_inputs(stage: str, root: Path) -> list[Path]:
    paths = stage_paths(stage, root)
    if stage == "prepare":
        return list(paths["INPUT_FILES"])
    if stage == "map":
        return [paths["INPUT_FILE"], *paths["RAW_FILES"]]
    if stage == "inventory":
        return [paths["INPUT_FILE"]]
    if stage == "proxy":
        return [paths["TURBINE_FILE"], paths["DATA_DIR"] / "Power curve catalogue.csv"]
    return [paths["GRID_FILE"], paths["TURBINE_FILE"]]


def check_inputs(stage: str, root: Path, *, report: bool = False) -> list[Path]:
    """Check local paths only; never import pipeline modules or create files."""
    required = required_inputs(stage, root)
    missing = [path for path in required if not path.is_file()]
    if report:
        print(f"{stage}: input checks under {root}")
        for path in required:
            print(f"  {'MISSING' if path in missing else 'OK'} {path}")
        if stage in {"map", "inventory"}:
            output = stage_paths(stage, root)["OUTPUT_DIR"]
            optional = ([output / "german_states.geojson", output / "cache",
                         output / "Reviewed turbine power curves.csv"] if stage == "map" else [
                output / "Reviewed curve sources.json", *[
                    output / "cache" / name for name in (
                        "oep_rows.json", "oep_metadata.json", "sam_wind_turbines.csv",
                        "SAM_LICENSE.txt",
                    )
                ],
            ])
            for path in optional:
                print(f"  OPTIONAL {'present' if path.exists() else 'absent'} {path}")
            print("  Execution may download missing cache files. Share the complete cache")
            print("  and reviewed-source files to retain your original source snapshot.")
        elif stage == "forecast":
            print("  Execution requires --run and may contact Open-Meteo.")
            print("  Use the archived CSV plus its metadata manifest for identical results.")
        print("  Path checks do not validate CSV schemas, dependencies or cache completeness.")
    return missing


@contextmanager
def standalone_path() -> Iterator[None]:
    path = str(SOURCE_ROOT / "standalone")
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)


def load_stage(stage: str) -> ModuleType:
    """Import without triggering a script's __main__ block."""
    if stage != "forecast":
        with standalone_path():
            return import_module(MODULES[stage])
    source = SOURCE_ROOT / f"{MODULES[stage]}.py"
    spec = util.spec_from_file_location("wind_pipeline_forecast", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load forecast script: {source}")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execute_stage(stage: str, root: Path, *, run: str | None = None, hours: int = 72) -> None:
    missing = check_inputs(stage, root)
    if missing:
        raise FileNotFoundError(
            f"{stage} requires these files (use --check for details):\n"
            + "\n".join(f"  {path}" for path in missing)
        )
    if stage == "forecast" and run is None:
        raise ValueError("forecast requires an explicit --run UTC cycle")
    module = load_stage(stage)
    for name, value in stage_paths(stage, root).items():
        setattr(module, name, value)
    if stage == "prepare":
        module.OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if stage == "inventory":
        reviewed = module.OUTPUT_DIR / "Reviewed curve sources.json"
        if not reviewed.exists():
            configured = SOURCE_ROOT / "config" / "nlr_curated_curve_sources.json"
            module.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            reviewed.write_bytes(configured.read_bytes())
    if stage == "forecast":
        original_argv = sys.argv
        try:
            sys.argv = [MODULES[stage], "--run", run, "--hours", str(hours)]
            module.main()
        finally:
            sys.argv = original_argv
    else:
        module.main()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=MODULES)
    parser.add_argument("--root", type=Path, default=SOURCE_ROOT,
                        help="Base directory for data/ and outputs/ (default: repository root).")
    parser.add_argument("--check", action="store_true",
                        help="Report local input paths only; no imports, downloads or writes.")
    parser.add_argument("--run", help="Forecast only: explicit ECMWF UTC cycle, e.g. 2026-10-05T00:00Z.")
    parser.add_argument("--hours", type=int, default=None,
                        help="Forecast only: hours from run initialization (1–90, default 72).")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    if args.stage != "forecast" and (args.run is not None or args.hours is not None):
        parser.error("--run and --hours apply only to forecast")
    hours = args.hours if args.hours is not None else 72
    if not 1 <= hours <= 90:
        parser.error("--hours must be from 1 to 90")
    if args.check:
        return int(bool(check_inputs(args.stage, root, report=True)))
    if args.stage == "forecast" and not args.run:
        parser.error("forecast requires --run to select an explicit ECMWF UTC cycle")
    try:
        execute_stage(args.stage, root, run=args.run, hours=hours)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        parser.exit(1, f"{args.stage}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
