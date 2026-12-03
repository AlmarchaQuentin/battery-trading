"""Physics, DST, overnight carry, risk-aware dispatch, and no-leakage tests."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "4_battery_trading"))
sys.path.insert(0, str(REPO_ROOT / "3_model"))
import bess  # noqa: E402


def test_no_simultaneous_charge_discharge_on_extreme_negative_prices():
    """MILP must never simultaneously charge and discharge to burn energy on negative prices."""
    asset = bess.BESS(power_mw=10.0, energy_mwh=20.0, rte=0.87, degradation_eur_mwh=0.0, cycles_per_day=1.5)
    prices = np.array([-500.0] * 16 + [-150.0] * 16 + [20.0] * 32 + [180.0] * 16 + [60.0] * 16)
    c, d = bess.milp_schedule(prices, asset)

    assert np.all(c >= 0) and np.all(d >= 0)
    assert np.all(c <= asset.power_mw + 1e-6)
    assert np.all(d <= asset.power_mw + 1e-6)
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


def test_overnight_soc_carry_and_final_day_liquidation():
    """With carry_soc=True, cheap late-night energy carries across midnight and liquidates on final day."""
    asset = bess.BESS(power_mw=10.0, energy_mwh=20.0, rte=0.87, degradation_eur_mwh=0.0, cycles_per_day=1.5)
    ts = pd.date_range("2026-05-01 00:00", periods=192, freq="15min", tz="Europe/Berlin")
    # Day 1: expensive afternoon, very cheap late evening (20:00-23:45)
    p1 = np.concatenate([np.full(48, 80.0), np.full(32, 120.0), np.full(16, 10.0)])
    # Day 2: very expensive early morning (00:00-04:00), moderate rest of day
    p2 = np.concatenate([np.full(16, 180.0), np.full(80, 60.0)])
    prices = np.concatenate([p1, p2])

    df = pd.DataFrame({
        "ts": ts,
        "time": ts.tz_localize(None),
        "date": ts.tz_localize(None).normalize(),
        "hour": ts.hour + ts.minute / 60.0,
        "da_price": prices,
        "forecast": prices,
        "complete_day": True,
    })

    daily, slots = bess.run_backtest(df, asset, strategy=bess.OPTIMISED, carry_soc=True)
    # Day 1 should carry inventory overnight above soc_min
    assert daily.iloc[0]["fc_end_soc_pct"] > asset.soc_min + 0.1
    # Final day must liquidate cleanly back to soc_min
    assert abs(daily.iloc[-1]["fc_end_soc_pct"] - asset.soc_min) < 1e-4
    # SoC stays strictly inside [soc_min, soc_max] across all slots
    assert slots["fc_soc"].min() >= asset.soc_min * asset.energy_mwh - 1e-4
    assert slots["fc_soc"].max() <= asset.soc_max * asset.energy_mwh + 1e-4
    assert not ((slots["fc_charge"] > 1e-5) & (slots["fc_discharge"] > 1e-5)).any()


def test_uncertainty_aware_dispatch_scales_back_noisy_cycling():
    """Widening bid-ask spread with [q10, q90] should reduce cycling when uncertainty exceeds spread."""
    asset = bess.BESS(power_mw=10.0, energy_mwh=20.0, rte=0.87, degradation_eur_mwh=10.0, cycles_per_day=1.5)
    ts = pd.date_range("2026-06-01 00:00", periods=96, freq="15min", tz="Europe/Berlin")
    fcst = np.concatenate([np.full(48, 60.0), np.full(48, 95.0)])
    df = pd.DataFrame({
        "ts": ts,
        "time": ts.tz_localize(None),
        "date": ts.tz_localize(None).normalize(),
        "hour": ts.hour + ts.minute / 60.0,
        "da_price": fcst,
        "forecast": fcst,
        "forecast_q10": fcst - 35.0,
        "forecast_q90": fcst + 35.0,
        "complete_day": True,
    })

    d_det, _ = bess.run_backtest(df, asset, strategy=bess.OPTIMISED, risk_aversion=0.0)
    d_risk, s_risk = bess.run_backtest(df, asset, strategy=bess.OPTIMISED, risk_aversion=0.8)
    assert d_risk["fc_cycles"].iloc[0] < d_det["fc_cycles"].iloc[0]
    assert not ((s_risk["fc_charge"] > 1e-5) & (s_risk["fc_discharge"] > 1e-5)).any()


def test_backtest_dst_days_and_no_simultaneous_dispatch():
    """Backtest data includes 92-slot spring-forward and 100-slot fall-back DST days and zero burn slots."""
    bp_path = REPO_ROOT / "3_model" / "backtest_predictions.csv"
    df = bess.load_backtest(bp_path)

    fall_back = df[df["date"] == pd.Timestamp("2025-10-26")]
    spring_fwd = df[df["date"] == pd.Timestamp("2026-03-29")]
    assert len(fall_back) == 100 and fall_back["complete_day"].all()
    assert len(spring_fwd) == 92 and spring_fwd["complete_day"].all()

    asset = bess.BESS()
    daily, slots = bess.run_backtest(df, asset, strategy=bess.OPTIMISED)
    assert len(daily) >= 363
    assert not ((slots["fc_charge"] > 1e-5) & (slots["fc_discharge"] > 1e-5)).any()

    # Smoke-test analytics helpers on a 30-day slice
    sub = df[df["date"] <= df["date"].min() + pd.Timedelta(days=30)]
    uplift = bess.compute_hourly_uplift(sub, asset)
    assert uplift["pf_15m"] >= uplift["pf_60m"] - 1e-3
    risk = bess.compute_risk_metrics(daily)
    assert risk["cvar_5pct"] <= risk["var_5pct"] + 1e-6


def test_feature_engineering_has_zero_future_leakage():
    """Mutating day D+1 inputs must not alter any engineered feature on day D."""
    import pytest
    pytest.importorskip("holidays")
    pytest.importorskip("sklearn")
    pytest.importorskip("lightgbm")
    import forecast_pipeline as fp

    ts = pd.date_range("2026-03-01 00:00", periods=3 * 96, freq="15min", tz="Europe/Berlin")
    base = pd.DataFrame({
        "timestamp_berlin": ts.astype(str),
        "da_price": np.linspace(40.0, 120.0, len(ts)),
        "quarter_hour": ts.hour * 4 + ts.minute // 15,
        "weekday": ts.weekday,
        "month": ts.month,
        "is_15min": 1,
        "load_forecast_mw": 55000.0 + 5000.0 * np.sin(np.arange(len(ts)) / 10.0),
        "wind_onshore_forecast_mw": 10000.0,
        "wind_offshore_forecast_mw": 3000.0,
        "solar_forecast_mw": np.maximum(0.0, 15000.0 * np.sin(np.arange(len(ts)) * np.pi / 48.0)),
        "residual_load_mw": 35000.0 + 3000.0 * np.cos(np.arange(len(ts)) / 8.0),
        "price_yesterday": 75.0,
        "price_last_week": 70.0,
        "yesterday_mean": 75.0,
        "yesterday_min": 40.0,
        "yesterday_max": 110.0,
        "ttf_gas": 40.0,
        "api2_coal": 110.0,
        "eua_carbon": 70.0,
    })

    mutated = base.copy()
    day3 = slice(2 * 96, 3 * 96)
    mutated.loc[day3, "da_price"] = 9999.0
    mutated.loc[day3, "residual_load_mw"] = 999999.0
    mutated.loc[day3, "solar_forecast_mw"] = 888888.0

    f_base = fp.engineer_features(base).iloc[:2 * 96][fp.ALL_FEATURES]
    f_mut = fp.engineer_features(mutated).iloc[:2 * 96][fp.ALL_FEATURES]
    pd.testing.assert_frame_equal(f_base, f_mut)


def test_no_hardcoded_api_keys_or_personal_paths_in_tracked_files():
    """Ensure no hardcoded API key UUID or personal Windows path remains in any notebook or source file."""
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
