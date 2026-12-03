"""Physics, DST, and no-leakage regression tests for the BESS backtest engine."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "4_battery_trading"))
import bess  # noqa: E402


def test_no_simultaneous_charge_discharge_on_extreme_negative_prices():
    """MILP must never simultaneously charge and discharge to burn energy on negative prices."""
    asset = bess.BESS(power_mw=10.0, energy_mwh=20.0, rte=0.87, degradation_eur_mwh=0.0, cycles_per_day=1.5)
    # Include severe negative prices (-500 EUR/MWh) alongside positive peaks
    prices = np.array([-500.0] * 16 + [-150.0] * 16 + [20.0] * 32 + [180.0] * 16 + [60.0] * 16)
    c, d = bess.milp_schedule(prices, asset)

    assert np.all(c >= 0) and np.all(d >= 0)
    assert np.all(c <= asset.power_mw + 1e-6)
    assert np.all(d <= asset.power_mw + 1e-6)
    # Strict mutual exclusivity: never both > 0 in the same quarter-hour
    assert not np.any((c > 1e-5) & (d > 1e-5))


def test_symmetric_rte_energy_conservation_and_soc_bounds():
    """SoC trajectory must respect [soc_min, soc_max], end at soc_min, and respect cycle cap."""
    asset = bess.BESS(power_mw=10.0, energy_mwh=20.0, rte=0.87, degradation_eur_mwh=15.0, cycles_per_day=1.5)
    rng = np.random.default_rng(42)
    prices = np.concatenate([rng.normal(20, 15, 24), rng.normal(-30, 20, 24), rng.normal(140, 25, 24), rng.normal(60, 10, 24)])

    for sched_fn in (bess.milp_schedule, bess.block_schedule):
        c, d = sched_fn(prices, asset)
        eta = asset.eta
        soc = asset.soc_min * asset.energy_mwh + np.cumsum(bess.DT * (eta * c - d / eta))

        assert soc.min() >= asset.soc_min * asset.energy_mwh - 1e-5
        assert soc.max() <= asset.soc_max * asset.energy_mwh + 1e-5
        assert abs(soc[-1] - asset.soc_min * asset.energy_mwh) < 1e-4

        stored_out = bess.DT * d.sum() / eta
        assert stored_out <= asset.cycles_per_day * asset.usable_mwh + 1e-4
        assert not np.any((c > 1e-5) & (d > 1e-5))


def test_backtest_dst_days_and_no_simultaneous_dispatch():
    """Backtest data includes 92-slot spring-forward and 100-slot fall-back DST days and zero burn slots."""
    bp_path = REPO_ROOT / "3_model" / "backtest_predictions.csv"
    df = bess.load_backtest(bp_path)

    # Both DST transition days in the 2025-10 -> 2026-10 backtest must be complete
    fall_back = df[df["date"] == pd.Timestamp("2025-10-26")]
    spring_fwd = df[df["date"] == pd.Timestamp("2026-03-29")]
    assert len(fall_back) == 100 and fall_back["complete_day"].all()
    assert len(spring_fwd) == 92 and spring_fwd["complete_day"].all()

    asset = bess.BESS()
    daily, slots = bess.run_backtest(df, asset, strategy=bess.OPTIMISED)
    assert len(daily) >= 363
    assert not ((slots["fc_charge"] > 1e-5) & (slots["fc_discharge"] > 1e-5)).any()


def test_no_hardcoded_api_keys_or_personal_paths_in_tracked_files():
    """Ensure no hardcoded API key UUID or personal Windows path remains in any notebook or source file."""
    import re
    key_pattern = re.compile(r'ENTSOE_API_KEY\s*=\s*["\'][0-9a-fA-F-]{20,}["\']')
    user_path_pattern = re.compile(r'[A-Za-z]:\\Users\\')
    skip_dirs = {".venv", "venv", ".git", ".ipynb_checkpoints", "__pycache__"}
    for ext in ("*.ipynb", "*.py"):
        for path in REPO_ROOT.rglob(ext):
            if any(part in skip_dirs for part in path.parts) or path.name == "test_bess.py":
                continue
            text = path.read_text(encoding="utf-8")
            assert not key_pattern.search(text), f"Hardcoded API key found in {path}"
            assert not user_path_pattern.search(text), f"Hardcoded Windows path found in {path}"


def test_d2_fuel_lag_when_local_files_present():
    """When local Bloomberg and training files exist, verify fuel/carbon prices are strictly D-2 lagged."""
    bb_path = REPO_ROOT / "1_data_retrieval" / "historical_prices" / "bloomberg_data.xlsx"
    tt_path = REPO_ROOT / "2_final_database" / "training_table.csv"
    if not (bb_path.exists() and tt_path.exists()):
        return

    bb = pd.read_excel(bb_path, index_col=0, parse_dates=True).rename_axis(None)
    tt = pd.read_csv(tt_path, usecols=["timestamp_berlin", "ttf_gas", "api2_coal", "eua_carbon"])
    tt["date"] = pd.to_datetime(tt["timestamp_berlin"], utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    daily_tt = tt.groupby("date")[["ttf_gas", "api2_coal", "eua_carbon"]].first()

    days = pd.date_range(bb.index.min(), daily_tt.index.max(), freq="D")
    expected = bb.reindex(days).ffill().shift(2).rename(columns={
        "TTFGDAHD BCFV Index": "ttf_gas",
        "API21MON Index": "api2_coal",
        "MO1 Comdty": "eua_carbon",
    })
    aligned = expected.reindex(daily_tt.index)
    np.testing.assert_allclose(daily_tt.to_numpy(), aligned.to_numpy(), rtol=0, atol=1e-6)
