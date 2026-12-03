"""Walk-forward DE-LU day-ahead electricity price forecasting pipeline.

Builds strictly D-1 11:00 CET leak-free fundamental and daily-profile features from
`2_final_database/training_table.csv`, then runs a 1-year weekly-refit walk-forward
backtest comparing:
  * Naive benchmarks (D-1, D-7)
  * LEAR (per-hour LASSO Estimated AutoRegressive benchmark, Lago & Weron 2021)
  * LightGBM (L1 point forecast + q10/q90 quantile intervals)
  * Walk-forward Ensemble (LEAR + LightGBM)

Also computes exact TreeSHAP attributions (Trebbien et al. 2022) across market regimes.
"""
from pathlib import Path

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_FEATURES = [
    "quarter_hour", "weekday", "month", "is_15min",
    "load_forecast_mw", "wind_onshore_forecast_mw", "wind_offshore_forecast_mw",
    "solar_forecast_mw", "residual_load_mw",
    "price_yesterday", "price_last_week", "yesterday_mean", "yesterday_min", "yesterday_max",
    "ttf_gas", "api2_coal", "eua_carbon",
]

ENGINEERED_FEATURES = [
    # Calendar & German holidays
    "is_weekend", "is_de_holiday", "is_bridge_day",
    "sin_qh", "cos_qh", "sin_doy", "cos_doy",
    # Intra-day TSO fundamental shape & ramps (computed strictly within delivery day D)
    "wind_total_mw", "res_share",
    "rl_daily_mean", "rl_daily_min", "rl_daily_max", "rl_daily_std",
    "rl_minus_daily_mean", "rl_daily_rank",
    "solar_daily_max", "wind_daily_mean",
    "rl_ramp_1h", "rl_ramp_next_1h", "solar_ramp_1h",
    "rl_prev_1h", "rl_next_1h",
    # Thermal merit-order marginal cost proxies (from D-2 lagged fuels & EUA)
    "ccgt_srmc", "coal_srmc", "fuel_switch_spread", "min_thermal_srmc",
    # Additional price lags & volatility (known by D-1 11:00 CET)
    "price_2d_ago", "price_3d_ago", "yesterday_spread", "yesterday_std",
    "price_yesterday_vs_mean",
]

ALL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES
TARGET = "da_price"

# Feature display labels for SHAP & dashboard charts
FEATURE_LABELS = {
    "residual_load_mw": "Residual load (MW)",
    "rl_minus_daily_mean": "Residual load vs. daily mean",
    "rl_daily_rank": "Residual load daily rank",
    "rl_daily_mean": "Daily mean residual load",
    "rl_daily_max": "Daily peak residual load",
    "rl_daily_min": "Daily trough residual load",
    "rl_daily_std": "Daily residual load std",
    "rl_ramp_1h": "Residual load 1h ramp",
    "rl_ramp_next_1h": "Residual load next-1h ramp",
    "rl_prev_1h": "Residual load (t - 1h)",
    "rl_next_1h": "Residual load (t + 1h)",
    "load_forecast_mw": "TSO load forecast",
    "wind_onshore_forecast_mw": "Onshore wind forecast",
    "wind_offshore_forecast_mw": "Offshore wind forecast",
    "wind_total_mw": "Total wind forecast",
    "wind_daily_mean": "Daily mean wind",
    "solar_forecast_mw": "Solar forecast",
    "solar_daily_max": "Daily peak solar",
    "solar_ramp_1h": "Solar 1h ramp",
    "res_share": "Renewable share of load",
    "ccgt_srmc": "CCGT marginal cost (D-2)",
    "coal_srmc": "Coal marginal cost (D-2)",
    "fuel_switch_spread": "Gas-coal switch spread (D-2)",
    "min_thermal_srmc": "Min thermal SRMC (D-2)",
    "ttf_gas": "TTF gas (D-2)",
    "api2_coal": "API2 coal (D-2)",
    "eua_carbon": "EUA carbon (D-2)",
    "price_yesterday": "DA price (D-1)",
    "price_2d_ago": "DA price (D-2)",
    "price_3d_ago": "DA price (D-3)",
    "price_last_week": "DA price (D-7)",
    "yesterday_mean": "Yesterday mean price",
    "yesterday_min": "Yesterday min price",
    "yesterday_max": "Yesterday max price",
    "yesterday_spread": "Yesterday price range",
    "yesterday_std": "Yesterday price std",
    "price_yesterday_vs_mean": "Yesterday intraday shape",
    "quarter_hour": "Quarter-hour of day",
    "weekday": "Day of week",
    "month": "Month",
    "is_15min": "15-min MTU regime",
    "is_weekend": "Weekend",
    "is_de_holiday": "German public holiday",
    "is_bridge_day": "German bridge day",
    "sin_qh": "Intraday cycle (sin)",
    "cos_qh": "Intraday cycle (cos)",
    "sin_doy": "Seasonal cycle (sin)",
    "cos_doy": "Seasonal cycle (cos)",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly D-1 11:00 CET leak-free features to the training table."""
    out = df.copy()
    out["timestamp_berlin"] = pd.to_datetime(out["timestamp_berlin"], utc=True).dt.tz_convert("Europe/Berlin")
    out["time"] = out["timestamp_berlin"].dt.tz_localize(None)
    out["date"] = out["time"].dt.normalize()
    out["hour"] = out["timestamp_berlin"].dt.hour

    # --- Calendar & German public holidays / bridge days ---
    years = sorted(out["date"].dt.year.unique().tolist())
    de_holidays = set(holidays.Germany(years=years).keys())
    dates_py = out["date"].dt.date
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["is_de_holiday"] = dates_py.isin(de_holidays).astype(int)

    next_day_hol = (out["date"] + pd.Timedelta(days=1)).dt.date.isin(de_holidays)
    prev_day_hol = (out["date"] - pd.Timedelta(days=1)).dt.date.isin(de_holidays)
    out["is_bridge_day"] = (
        ((out["weekday"] == 0) & next_day_hol) | ((out["weekday"] == 4) & prev_day_hol)
    ).astype(int)

    out["sin_qh"] = np.sin(2.0 * np.pi * out["quarter_hour"] / 96.0)
    out["cos_qh"] = np.cos(2.0 * np.pi * out["quarter_hour"] / 96.0)
    doy = out["timestamp_berlin"].dt.dayofyear
    out["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    # --- Delivery-day TSO fundamental shape & ramps (strictly within each delivery day D) ---
    out["wind_total_mw"] = out["wind_onshore_forecast_mw"] + out["wind_offshore_forecast_mw"]
    out["res_share"] = (out["wind_total_mw"] + out["solar_forecast_mw"]) / out["load_forecast_mw"].clip(lower=1.0)

    grp = out.groupby("date", sort=False)
    out["rl_daily_mean"] = grp["residual_load_mw"].transform("mean")
    out["rl_daily_min"] = grp["residual_load_mw"].transform("min")
    out["rl_daily_max"] = grp["residual_load_mw"].transform("max")
    out["rl_daily_std"] = grp["residual_load_mw"].transform("std").fillna(0.0)
    out["rl_minus_daily_mean"] = out["residual_load_mw"] - out["rl_daily_mean"]
    out["rl_daily_rank"] = grp["residual_load_mw"].rank(pct=True)

    out["solar_daily_max"] = grp["solar_forecast_mw"].transform("max")
    out["wind_daily_mean"] = grp["wind_total_mw"].transform("mean")

    # Neighboring-hour context and ramps: strictly within day D (no cross-day peeking into D+1)
    out["rl_prev_1h"] = grp["residual_load_mw"].transform(lambda s: s.shift(4).bfill())
    out["rl_next_1h"] = grp["residual_load_mw"].transform(lambda s: s.shift(-4).ffill())
    out["rl_ramp_1h"] = out["residual_load_mw"] - out["rl_prev_1h"]
    out["rl_ramp_next_1h"] = out["rl_next_1h"] - out["residual_load_mw"]
    solar_prev_1h = grp["solar_forecast_mw"].transform(lambda s: s.shift(4).bfill())
    out["solar_ramp_1h"] = out["solar_forecast_mw"] - solar_prev_1h

    # --- Thermal merit-order marginal cost proxies (from strictly D-2 lagged fuels & EUA) ---
    # CCGT: 55% LHV efficiency, 0.202 tCO2/MWh_th -> 0.367 tCO2/MWh_e
    out["ccgt_srmc"] = out["ttf_gas"] / 0.55 + (0.202 / 0.55) * out["eua_carbon"]
    # Hard coal: 40% efficiency, 0.340 tCO2/MWh_th, API2 USD/t -> EUR/MWh_th (6.98 MWh_th/t, 1.08 EUR/USD proxy)
    coal_eur_mwhth = out["api2_coal"] / (1.08 * 6.98)
    out["coal_srmc"] = coal_eur_mwhth / 0.40 + (0.340 / 0.40) * out["eua_carbon"]
    out["fuel_switch_spread"] = out["ccgt_srmc"] - out["coal_srmc"]
    out["min_thermal_srmc"] = np.minimum(out["ccgt_srmc"], out["coal_srmc"])

    # --- Multi-day price lags & volatility (all cleared before D-1 11:00 CET) ---
    wall_grid = pd.date_range(out["time"].min(), out["time"].max(), freq="15min")
    price_by_wall = (
        out.groupby("time")[TARGET].mean()
        .reindex(wall_grid)
        .ffill(limit=4)
    )
    out["price_2d_ago"] = (out["time"] - pd.Timedelta(days=2)).map(price_by_wall).fillna(out["price_yesterday"])
    out["price_3d_ago"] = (out["time"] - pd.Timedelta(days=3)).map(price_by_wall).fillna(out["price_yesterday"])

    daily_std = out.groupby("date")[TARGET].std().fillna(0.0)
    out["yesterday_std"] = (out["date"] - pd.Timedelta(days=1)).map(daily_std).fillna(0.0)
    out["yesterday_spread"] = out["yesterday_max"] - out["yesterday_min"]
    out["price_yesterday_vs_mean"] = out["price_yesterday"] - out["yesterday_mean"]

    return out


def fit_predict_lear(train: pd.DataFrame, test: pd.DataFrame, features: list[str], alpha: float = 0.5) -> np.ndarray:
    """Per-hour LASSO Estimated AutoRegressive (LEAR) benchmark (Lago & Weron 2021)."""
    preds = np.empty(len(test), dtype=float)
    X_tr_all = train[features].to_numpy()
    y_tr_all = train[TARGET].to_numpy()
    h_tr = train["hour"].to_numpy()

    X_te_all = test[features].to_numpy()
    h_te = test["hour"].to_numpy()

    for h in range(24):
        te_mask = h_te == h
        if not te_mask.any():
            continue
        tr_mask = h_tr == h
        pipe = make_pipeline(
            StandardScaler(),
            Lasso(alpha=alpha, max_iter=1500, tol=1e-3, random_state=42),
        )
        pipe.fit(X_tr_all[tr_mask], y_tr_all[tr_mask])
        preds[te_mask] = pipe.predict(X_te_all[te_mask])
    return preds


def train_lgbm(train: pd.DataFrame, features: list[str], objective: str = "l1", alpha: float | None = None, n_estimators: int = 500):
    params = dict(
        objective=objective,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(train[features], train[TARGET])
    return model


def timing_metrics(df: pd.DataFrame, pred_col: str) -> tuple[float, float]:
    high_ok, low_ok = [], []
    for _, d in df.groupby("date"):
        rh, rl = d.loc[d[TARGET].idxmax()], d.loc[d[TARGET].idxmin()]
        gh, gl = d.loc[d[pred_col].idxmax()], d.loc[d[pred_col].idxmin()]
        high_ok.append(abs(rh["time"].hour - gh["time"].hour) <= 1)
        low_ok.append(abs(rl["time"].hour - gl["time"].hour) <= 1)
    return float(np.mean(high_ok)), float(np.mean(low_ok))


def run_walk_forward(
    training_csv: Path = REPO_ROOT / "2_final_database" / "training_table.csv",
    out_dir: Path = REPO_ROOT / "3_model",
    test_days: int = 365,
    refit_every: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(training_csv)
    df = engineer_features(raw)
    data = df[df[TARGET].notna()].dropna(subset=ALL_FEATURES).reset_index(drop=True)

    last_day = data["date"].max()
    first_day = last_day - pd.Timedelta(days=test_days - 1)

    weeks = []
    shap_chunks = []
    week_start = first_day

    # Track past out-of-sample predictions to fit strictly causal ensemble weights
    past_y, past_lgbm, past_lear = [], [], []

    while week_start <= last_day:
        week_end = week_start + pd.Timedelta(days=refit_every)
        train = data[data["date"] < week_start]
        test = data[(data["date"] >= week_start) & (data["date"] < week_end)].copy()
        if test.empty:
            week_start = week_end
            continue

        # 1. LEAR (per-hour LASSO benchmark)
        lear_pred = fit_predict_lear(train, test, ALL_FEATURES, alpha=0.5)

        # 2. LightGBM point (L1 / q50) + quantile intervals (q10, q90)
        lgbm_med = train_lgbm(train, ALL_FEATURES, objective="l1", n_estimators=500)
        lgbm_q10 = train_lgbm(train, ALL_FEATURES, objective="quantile", alpha=0.10, n_estimators=300)
        lgbm_q90 = train_lgbm(train, ALL_FEATURES, objective="quantile", alpha=0.90, n_estimators=300)

        lgbm_pred = lgbm_med.predict(test[ALL_FEATURES])
        q10_pred = lgbm_q10.predict(test[ALL_FEATURES])
        q90_pred = lgbm_q90.predict(test[ALL_FEATURES])

        # Enforce non-crossing quantiles cleanly
        q10_clean = np.minimum(q10_pred, lgbm_pred)
        q90_clean = np.maximum(q90_pred, lgbm_pred)

        # 3. Causal walk-forward Ensemble weight (grid search minimizing past OOS MAE)
        if len(past_y) >= 4:
            y_hist = np.concatenate(past_y)
            l_hist = np.concatenate(past_lgbm)
            r_hist = np.concatenate(past_lear)
            grid_w = np.linspace(0.5, 1.0, 21)
            maes = [np.mean(np.abs(y_hist - (w * l_hist + (1.0 - w) * r_hist))) for w in grid_w]
            w_lgbm = float(grid_w[int(np.argmin(maes))])
        else:
            w_lgbm = 0.80

        ens_pred = w_lgbm * lgbm_pred + (1.0 - w_lgbm) * lear_pred

        # 4. Exact TreeSHAP contributions for the out-of-sample week (last col is base value)
        contrib = lgbm_med.predict(test[ALL_FEATURES], pred_contrib=True)
        shap_chunks.append(contrib[:, :-1])

        test["forecast_lear"] = lear_pred
        test["forecast_lgbm"] = lgbm_pred
        test["forecast_ensemble"] = ens_pred
        test["forecast"] = ens_pred  # primary forecast
        test["forecast_q10"] = q10_clean
        test["forecast_q90"] = q90_clean
        test["ensemble_w_lgbm"] = w_lgbm
        weeks.append(test)

        past_y.append(test[TARGET].to_numpy())
        past_lgbm.append(lgbm_pred)
        past_lear.append(lear_pred)
        if len(weeks) % 10 == 0 or week_end > last_day:
            print(f"Completed week {len(weeks):02d} ({week_start.date()}) | w_lgbm={w_lgbm:.2f}", flush=True)

        week_start = week_end

    backtest = pd.concat(weeks, ignore_index=True)
    shap_matrix = np.vstack(shap_chunks)

    # --- Save enriched public-only backtest_predictions.csv (zero Bloomberg data) ---
    out_cols = [
        "timestamp_berlin", "time", "date", TARGET,
        "forecast", "forecast_ensemble", "forecast_lgbm", "forecast_lear",
        "forecast_q10", "forecast_q90",
        "price_yesterday", "price_last_week",
        "load_forecast_mw", "wind_total_mw", "solar_forecast_mw", "residual_load_mw",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    backtest[out_cols].to_csv(out_dir / "backtest_predictions.csv", index=False)

    # --- Save TreeSHAP regime attribution summary ---
    actual = backtest[TARGET].to_numpy()
    neg_mask = actual < 0.0
    p90 = np.quantile(actual, 0.90)
    peak_mask = actual >= p90

    shap_rows = []
    for i, feat in enumerate(ALL_FEATURES):
        vals = shap_matrix[:, i]
        shap_rows.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "mean_abs_shap": float(np.mean(np.abs(vals))),
            "mean_shap_neg_prices": float(np.mean(vals[neg_mask])) if neg_mask.any() else 0.0,
            "mean_shap_peak_prices": float(np.mean(vals[peak_mask])) if peak_mask.any() else 0.0,
        })
    shap_df = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.to_csv(out_dir / "shap_summary.csv", index=False)

    # --- Compute & save model comparison table ---
    p10 = np.quantile(actual, 0.10)
    low_mask = actual <= p10
    high_mask = actual >= p90
    cov80 = float(np.mean((actual >= backtest["forecast_q10"].to_numpy()) & (actual <= backtest["forecast_q90"].to_numpy())))

    comp_rows = []
    for name, col in [
        ("Ensemble (LEAR + LightGBM)", "forecast_ensemble"),
        ("LightGBM (enhanced)", "forecast_lgbm"),
        ("LEAR (per-hour LASSO)", "forecast_lear"),
        ("Naive: yesterday (D-1)", "price_yesterday"),
        ("Naive: last week (D-7)", "price_last_week"),
    ]:
        err = backtest[TARGET].to_numpy() - backtest[col].to_numpy()
        peak_1h, trough_1h = timing_metrics(backtest, col)
        comp_rows.append({
            "model": name,
            "column": col,
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae_cheapest_10pct": float(np.mean(np.abs(err[low_mask]))),
            "mae_expensive_10pct": float(np.mean(np.abs(err[high_mask]))),
            "peak_within_1h": peak_1h,
            "trough_within_1h": trough_1h,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    print(f"Saved backtest ({len(backtest):,} rows), shap_summary.csv, model_comparison.csv")
    print(f"80% Quantile interval empirical coverage: {cov80:.1%} (mean w_lgbm={backtest['ensemble_w_lgbm'].mean():.2f})")
    print(comp_df[["model", "mae", "rmse", "peak_within_1h", "trough_within_1h"]].to_string(index=False))
    print("\nTop 10 TreeSHAP drivers:")
    print(shap_df.head(10)[["label", "mean_abs_shap", "mean_shap_neg_prices", "mean_shap_peak_prices"]].to_string(index=False))
    return backtest, comp_df, shap_df


if __name__ == "__main__":
    run_walk_forward()
