"""BESS spread-capture & merchant valuation dashboard.

Run from this folder (so the theme in .streamlit/ is picked up):
    cd 4_battery_trading
    uv run python -m streamlit run app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bess as engine  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[1] / "3_model"
DATA_PATH = MODEL_DIR / "backtest_predictions.csv"
COMP_PATH = MODEL_DIR / "model_comparison.csv"
SHAP_PATH = MODEL_DIR / "shap_summary.csv"

# ---------------------------------------------------------------- design tokens
SURFACE = "#fcfcfb"
PAGE = "#f9f9f7"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BORDER = "rgba(11,11,11,0.10)"
FC = "#2a78d6"      # schedule locked on the forecast / forecast price
PF = "#eb6834"      # perfect foresight / actual price
TEAL = "#1f8a70"    # secondary accent (15-min uplift / positive SHAP)
GOOD = "#006300"
CRITICAL = "#d03b3b"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

FC_NAME = "Locked schedule"
PF_NAME = "Perfect foresight"

MODEL_OPTIONS = [
    ("Ensemble (LEAR + LightGBM)", "forecast_ensemble"),
    ("LightGBM (enhanced)", "forecast_lgbm"),
    ("LEAR (per-hour LASSO)", "forecast_lear"),
    ("Naive: yesterday (D-1)", "price_yesterday"),
]

st.set_page_config(
    page_title="BESS Spread Capture · DE-LU",
    page_icon=":material/battery_charging_full:",
    layout="wide",
)

st.markdown(f"""
<style>
  .stApp {{ background: {PAGE}; }}
  .block-container {{ padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1400px; }}
  html, body, [class*="css"] {{ font-family: {FONT}; }}
  h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
  .hdr-eyebrow {{ color: {MUTED}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }}
  .hdr-title {{ color: {INK}; font-size: 1.9rem; font-weight: 700; margin: 0.15rem 0 0.25rem; }}
  .hdr-sub {{ color: {INK_2}; font-size: 0.95rem; margin-bottom: 1.1rem; }}
  .spec-strip {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1.2rem; }}
  .spec {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; padding: 0.45rem 0.8rem; }}
  .spec-k {{ color: {MUTED}; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; }}
  .spec-v {{ color: {INK}; font-size: 0.95rem; font-weight: 600; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.75rem; margin-bottom: 1.4rem; }}
  .kpi-grid.six {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .kpi-grid.four {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
  @media (max-width: 900px) {{ .kpi-grid.six, .kpi-grid.four {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .kpi-value .unit {{ font-size: 0.95rem; font-weight: 500; color: {INK_2}; margin-left: 2px; }}
  .kpi {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 0.95rem 1.1rem; }}
  .kpi.hero {{ border-top: 3px solid {FC}; }}
  .kpi.accent {{ border-top: 3px solid {TEAL}; }}
  .kpi-label {{ color: {INK_2}; font-size: 0.8rem; font-weight: 500; }}
  .kpi-value {{ color: {INK}; font-size: 1.6rem; font-weight: 700; margin: 0.2rem 0 0.1rem; }}
  .kpi-sub {{ color: {MUTED}; font-size: 0.78rem; }}
  .kpi-sub .good {{ color: {GOOD}; font-weight: 600; }}
  .kpi-sub .bad {{ color: {CRITICAL}; font-weight: 600; }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: baseline; }}
  .section-note {{ color: {INK_2}; font-size: 0.88rem; margin: -0.4rem 0 0.6rem; }}
  .callout {{ background: {SURFACE}; border-left: 3px solid {FC}; border-top: 1px solid {BORDER}; border-right: 1px solid {BORDER}; border-bottom: 1px solid {BORDER}; border-radius: 0 8px 8px 0; padding: 0.85rem 1.05rem; margin: 0.8rem 0 1.2rem; color: {INK_2}; font-size: 0.88rem; }}
  div[data-testid="stTabs"] button p {{ font-size: 0.93rem; font-weight: 600; }}
  section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers

def eur(x, decimals=0):
    if pd.isna(x):
        return "–"
    sign = "−" if x < 0 else ""
    return f"{sign}€{abs(x):,.{decimals}f}"


def pct(x, decimals=1):
    return "–" if pd.isna(x) else f"{x * 100:.{decimals}f}%"


def style(fig, height=380, legend=True):
    fig.update_layout(
        template="none",
        height=height,
        margin=dict(l=12, r=16, t=78 if legend else 48, b=12),
        font=dict(family=FONT, size=12, color=INK_2),
        paper_bgcolor=SURFACE,
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=INK_2)),
        title=dict(x=0.01, xanchor="left", y=0.985, yref="container", yanchor="top",
                   font=dict(size=15, color=INK)),
        barcornerradius=4,
        bargap=0.25,
        bargroupgap=0.08,
    )
    fig.update_xaxes(automargin=True, title_standoff=10, showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS,
                     tickfont=dict(color=MUTED), title_font=dict(color=INK_2))
    fig.update_yaxes(automargin=True, title_standoff=10, gridcolor=GRID, zeroline=True, zerolinecolor=AXIS, zerolinewidth=1,
                     linecolor=AXIS, tickfont=dict(color=MUTED), title_font=dict(color=INK_2))
    return fig


def card(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})


def kpi(label, value, sub="", hero=False, accent=False):
    cls = " hero" if hero else (" accent" if accent else "")
    return (f'<div class="kpi{cls}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def swatch(color):
    return f'<span class="swatch" style="background:{color}"></span>'


@st.cache_data(show_spinner=False)
def load():
    return engine.load_backtest(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_optional_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner="Running backtest…")
def backtest(power, energy, rte, degradation, cycles, soc_min, soc_max, strategy,
             always_trade, exclude_incomplete, forecast_col, carry_soc, risk_aversion):
    asset = engine.BESS(power_mw=power, energy_mwh=energy, rte=rte, degradation_eur_mwh=degradation,
                        cycles_per_day=cycles, soc_min=soc_min, soc_max=soc_max)
    return engine.run_backtest(
        load(), asset, strategy=strategy, always_trade=always_trade,
        exclude_incomplete=exclude_incomplete, forecast_col=forecast_col,
        carry_soc=carry_soc, risk_aversion=risk_aversion,
    )


@st.cache_data(show_spinner="Computing 15-min vs 60-min uplift…")
def cached_uplift(power, energy, rte, degradation, cycles, soc_min, soc_max, strategy,
                  forecast_col, carry_soc, risk_aversion, start_iso, end_iso):
    df = load()
    mask = (df["date"].dt.date >= pd.Timestamp(start_iso).date()) & (df["date"].dt.date <= pd.Timestamp(end_iso).date())
    asset = engine.BESS(power_mw=power, energy_mwh=energy, rte=rte, degradation_eur_mwh=degradation,
                        cycles_per_day=cycles, soc_min=soc_min, soc_max=soc_max)
    return engine.compute_hourly_uplift(
        df[mask], asset, strategy=strategy, forecast_col=forecast_col,
        carry_soc=carry_soc, risk_aversion=risk_aversion,
    )


@st.cache_data(show_spinner="Evaluating 1h / 2h / 4h merchant sizing…")
def cached_valuation(power, rte, degradation, cycles, soc_min, soc_max,
                     capex_kw, capex_kwh, opex_kw, life_yr, wacc,
                     forecast_col, carry_soc, risk_aversion, start_iso, end_iso):
    df = load()
    mask = (df["date"].dt.date >= pd.Timestamp(start_iso).date()) & (df["date"].dt.date <= pd.Timestamp(end_iso).date())
    return engine.compute_merchant_valuation(
        df[mask], power_mw=power, rte=rte, degradation_eur_mwh=degradation,
        cycles_per_day=cycles, soc_min=soc_min, soc_max=soc_max,
        capex_eur_kw=capex_kw, capex_eur_kwh=capex_kwh, opex_eur_kw_yr=opex_kw,
        asset_life_yr=life_yr, discount_rate=wacc, forecast_col=forecast_col,
        carry_soc=carry_soc, risk_aversion=risk_aversion,
    )


# ---------------------------------------------------------------- sidebar
raw = load()
first_day, last_day = raw["date"].min().date(), raw["date"].max().date()
available_models = [(lbl, col) for lbl, col in MODEL_OPTIONS if col in raw.columns]
if not available_models:
    available_models = [("LightGBM", "forecast")]
has_quantiles = ("forecast_q10" in raw.columns) and ("forecast_q90" in raw.columns)

with st.sidebar:
    st.markdown("### Asset")
    power = st.number_input("Power (MW)", 1.0, 500.0, 10.0, 1.0)
    duration = st.select_slider("Duration (h)", options=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0], value=2.0)
    rte = st.slider("Round-trip efficiency (%)", 70, 100, 87) / 100
    soc_lo, soc_hi = st.slider("State-of-charge window (%)", 0, 100, (10, 90), 5,
                               help="The battery is kept inside this band (10–90% default).")
    soc_min, soc_max = soc_lo / 100, max(soc_hi, soc_lo + 5) / 100
    degradation = st.number_input("Degradation cost (€/MWh discharged)", 0.0, 100.0, 0.0, 5.0,
                                  help="Throughput wear charged on every MWh delivered to the grid. Typical LFP range: €15–25/MWh.")

    st.markdown("### Forecast & Strategy")
    model_labels = [lbl for lbl, _ in available_models]
    selected_model_label = st.selectbox("Price forecast model", model_labels, index=0)
    forecast_col = dict(available_models)[selected_model_label]

    strategy_label = st.radio(
        "Dispatch rule",
        ["Optimised schedule (MILP)", "Simple block rule"],
        help="Optimised: sparse mixed-integer linear programme (HiGHS) with binary exclusivity "
             "(zero simultaneous charge/discharge on negative prices). "
             "Simple block rule: one contiguous charge block and later discharge block.",
    )
    strategy = engine.BLOCK if strategy_label.startswith("Simple") else engine.OPTIMISED
    cycles = 1.0
    carry_soc = False
    risk_aversion = 0.0
    always_trade = False
    if strategy == engine.OPTIMISED:
        cycles = st.select_slider("Max cycles per day", options=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], value=1.5)
        carry_soc = st.toggle(
            "Carry SoC overnight",
            value=False,
            help="Allow stored energy to carry across midnight using a causal continuation shadow value "
                 "(estimated solely from day D's D-1 forecast median), with final-day liquidation.",
        )
        if has_quantiles:
            risk_aversion = st.slider(
                "Uncertainty risk aversion (α)",
                0.0, 1.0, 0.0, 0.1,
                help="Uses walk-forward [q10, q90] quantile intervals to widen the internal bid-ask "
                     "spread in uncertain slots: c_sig = fcst + α(q90 − fcst), d_sig = fcst − α(fcst − q10).",
            )
    else:
        always_trade = not st.toggle("Skip days where the forecast spread doesn't cover losses", value=True)

    st.markdown("### Period")
    period = st.date_input("Delivery days", (first_day, last_day), first_day, last_day)
    exclude_incomplete = st.checkbox("Exclude days with missing quarter-hours", value=True)

energy = power * duration
usable = energy * (soc_max - soc_min)
daily_all, slots_all = backtest(
    power, energy, rte, degradation, cycles, soc_min, soc_max, strategy,
    always_trade, exclude_incomplete, forecast_col, carry_soc, risk_aversion,
)

start, end = (period if isinstance(period, tuple) and len(period) == 2 else (first_day, last_day))
mask = (daily_all["date"].dt.date >= start) & (daily_all["date"].dt.date <= end)
daily = daily_all[mask].reset_index(drop=True)
slots = slots_all[slots_all["date"].isin(daily["date"])]
raw_period = raw[raw["date"].isin(daily["date"])]

if daily.empty:
    st.warning("No delivery days in the selected period.")
    st.stop()

# ---------------------------------------------------------------- header
n_days = len(daily)
fc_total, pf_total = daily["fc_pnl"].sum(), daily["pf_pnl"].sum()
capture = fc_total / pf_total if pf_total > 0 else np.nan

st.markdown(f"""
<div class="hdr-eyebrow">Merchant BESS valuation · German day-ahead power (DE-LU)</div>
<div class="hdr-title">Battery arbitrage backtest</div>
<div class="hdr-sub">A {power:g} MW / {energy:g} MWh battery scheduled daily at 11:00 CET on D−1 using
<b>{selected_model_label}</b>, settled on 15-minute ENTSO-E clearing prices and benchmarked against
perfect foresight. {daily['date'].min():%d %b %Y} – {daily['date'].max():%d %b %Y} · {n_days} delivery days.</div>
""", unsafe_allow_html=True)

specs = [
    ("Power", f"{power:g} MW AC"),
    ("Energy", f"{energy:g} MWh · {duration:g} h"),
    ("Round-trip eff.", f"{rte:.0%} (√RTE/leg)"),
    ("SoC window", f"{soc_min:.0%} – {soc_max:.0%}"),
    ("Degradation", f"€{degradation:g}/MWh"),
    ("Cycles / day", f"≤ {cycles:g}"),
    ("Overnight SoC", "Carried" if carry_soc else "Reset daily"),
    ("Dispatch", strategy_label),
]
st.markdown('<div class="spec-strip">' + "".join(
    f'<div class="spec"><div class="spec-k">{k}</div><div class="spec-v">{v}</div></div>' for k, v in specs
) + "</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- KPIs
traded = daily["fc_traded"]
win_rate = (daily.loc[traded, "fc_pnl"] > 0).mean() if traded.any() else np.nan
fc_spread = (daily["fc_avg_sell"] - daily["fc_avg_buy"]).dropna().mean()
pf_spread = (daily["pf_avg_sell"] - daily["pf_avg_buy"]).dropna().mean()
spread_capture = fc_spread / pf_spread if pf_spread else np.nan
per_mw_year = fc_total / power / n_days * 365

st.markdown('<div class="kpi-grid six">' + "".join([
    kpi("Spread captured", pct(capture), "of perfect-foresight PnL", hero=True),
    kpi(f"{swatch(FC)}Locked schedule PnL", eur(fc_total),
        f"{eur(fc_total / n_days)}/day · {eur(per_mw_year)}/MW/yr"),
    kpi(f"{swatch(PF)}Perfect foresight PnL", eur(pf_total), f"{eur(pf_total / n_days)}/day"),
    kpi("Value lost to forecast error", eur(pf_total - fc_total),
        f"{pct(1 - capture)} of available PnL"),
    kpi("Avg. realised price spread", f'€{fc_spread:,.1f}<span class="unit">/MWh</span>',
        f"vs €{pf_spread:,.1f}/MWh with hindsight · {pct(spread_capture, 0)}"),
    kpi("Cycles per day", f"{daily['fc_cycles'].mean():.2f}",
        f"vs {daily['pf_cycles'].mean():.2f} hindsight · "
        f'<span class="{"good" if win_rate >= 0.9 else "bad"}">{pct(win_rate, 0)}</span> days profitable'),
]) + "</div>", unsafe_allow_html=True)

tab_overview, tab_day, tab_commercial, tab_timing, tab_forecast, tab_data = st.tabs([
    "Performance & risk",
    "Daily explorer",
    "15-min uplift & merchant sizing",
    "Dispatch timing",
    "Forecast quality & SHAP",
    "Data & method",
])

# ---------------------------------------------------------------- tab 1: performance & risk
with tab_overview:
    cum = daily[["date"]].assign(fc=daily["fc_pnl"].cumsum(), pf=daily["pf_pnl"].cumsum())
    fig = go.Figure()
    fig.add_scatter(x=cum["date"], y=cum["pf"], name=PF_NAME, line=dict(color=PF, width=2),
                    hovertemplate="%{y:,.0f} €<extra>" + PF_NAME + "</extra>")
    fig.add_scatter(x=cum["date"], y=cum["fc"], name=FC_NAME, line=dict(color=FC, width=2),
                    fill="tonexty", fillcolor="rgba(137,135,129,0.12)",
                    hovertemplate="%{y:,.0f} €<extra>" + FC_NAME + "</extra>")
    for col, shift in [("pf", 9), ("fc", -9)]:
        fig.add_annotation(x=cum["date"].iloc[-1], y=cum[col].iloc[-1], text=f"<b>{eur(cum[col].iloc[-1])}</b>",
                           showarrow=False, xanchor="left", xshift=6, yshift=shift, font=dict(color=INK, size=12))
    fig.update_layout(title_text="Cumulative PnL", hovermode="x unified")
    fig.update_yaxes(title="€", tickformat=",.0f")
    st.markdown('<p class="section-note">The shaded gap is the value lost to forecast error.</p>',
                unsafe_allow_html=True)
    card(style(fig, 390).update_layout(margin_r=90))

    monthly = (daily.assign(month=daily["date"].dt.to_period("M").dt.to_timestamp())
               .groupby("month").agg(fc=("fc_pnl", "sum"), pf=("pf_pnl", "sum"), days=("date", "size")))
    monthly["capture"] = monthly["fc"] / monthly["pf"]

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        fig.add_bar(x=monthly.index, y=monthly["fc"], name=FC_NAME, marker_color=FC,
                    hovertemplate="%{x|%b %Y}<br>%{y:,.0f} €<extra>" + FC_NAME + "</extra>")
        fig.add_bar(x=monthly.index, y=monthly["pf"], name=PF_NAME, marker_color=PF,
                    hovertemplate="%{x|%b %Y}<br>%{y:,.0f} €<extra>" + PF_NAME + "</extra>")
        fig.update_layout(title_text="Monthly PnL", barmode="group")
        fig.update_xaxes(tickformat="%b<br>%Y", dtick="M1")
        fig.update_yaxes(title="€", tickformat=",.0f")
        card(style(fig, 350))
    with c2:
        fig = go.Figure()
        fig.add_bar(x=monthly.index, y=monthly["capture"] * 100, marker_color=FC,
                    text=[f"{v:.0%}" for v in monthly["capture"]], textposition="outside",
                    textfont=dict(color=INK_2, size=11), cliponaxis=False,
                    hovertemplate="%{x|%b %Y}<br>%{y:.1f}% captured<extra></extra>")
        fig.add_hline(y=capture * 100, line=dict(color=MUTED, width=1, dash="dot"))
        fig.update_layout(title_text=f"Monthly spread capture · period {capture:.1%} (dotted)")
        fig.update_xaxes(tickformat="%b", dtick="M1", tickfont=dict(size=10))
        lo = max(0, np.nanmin(monthly["capture"]) * 100 - 15)
        fig.update_yaxes(title="% of perfect foresight", range=[lo, 105], ticksuffix="%")
        card(style(fig, 350, legend=False))

    # --- Risk & Regime Analytics ---
    st.markdown("#### Desk risk & market regime breakdown")
    risk = engine.compute_risk_metrics(daily)
    st.markdown('<div class="kpi-grid four">' + "".join([
        kpi("Daily PnL volatility", eur(risk["std_daily_pnl"]),
            f"mean {eur(risk['mean_daily_pnl'])}/day"),
        kpi("5% Daily VaR", eur(risk["var_5pct"]),
            "5th percentile daily PnL"),
        kpi("5% Daily CVaR (ES)", eur(risk["cvar_5pct"]),
            f"worst day: {eur(risk['worst_day'])}"),
        kpi("Max cumulative drawdown", eur(risk["max_drawdown"]),
            f"{pct(risk['pct_negative_days'])} negative-PnL days"),
    ]) + "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        reg = risk["regimes"]
        st.dataframe(
            reg, hide_index=True, width="stretch",
            column_config={
                "regime": st.column_config.TextColumn("Market regime"),
                "days": st.column_config.NumberColumn("Days", format="%d"),
                "avg_fc_pnl": st.column_config.NumberColumn("Avg. locked PnL (€/day)", format="%.0f"),
                "avg_pf_pnl": st.column_config.NumberColumn("Avg. hindsight PnL (€/day)", format="%.0f"),
                "capture": st.column_config.ProgressColumn("Capture", format="percent", min_value=0, max_value=1),
                "avg_cycles": st.column_config.NumberColumn("Cycles/day", format="%.2f"),
            },
        )
    with c2:
        lim = [min(0, daily["fc_pnl"].min()), daily["pf_pnl"].max() * 1.05]
        fig = go.Figure()
        fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=AXIS, width=1, dash="dash"),
                        hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=daily["pf_pnl"], y=daily["fc_pnl"], mode="markers",
                        marker=dict(color=FC, size=7, opacity=0.72, line=dict(color=SURFACE, width=1)),
                        customdata=np.stack([daily["date"].dt.strftime("%a %d %b %Y"), daily["capture"] * 100], -1),
                        hovertemplate="%{customdata[0]}<br>Perfect: %{x:,.0f} €<br>Locked: %{y:,.0f} €"
                                      "<br>Captured: %{customdata[1]:.0f}%<extra></extra>", showlegend=False)
        fig.update_layout(title_text="Daily PnL: locked schedule vs perfect foresight")
        fig.update_xaxes(title="Perfect-foresight PnL (€/day)", range=lim, showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title="Locked-schedule PnL (€/day)", range=lim)
        card(style(fig, 320, legend=False))

# ---------------------------------------------------------------- tab 2: daily explorer
with tab_day:
    pick_cols = st.columns([3, 2])
    with pick_cols[0]:
        jump = st.segmented_control(
            "Jump to",
            ["Latest", "Best capture", "Worst capture", "Largest spread", "Most negative price"],
            default="Latest",
        )
    ranked = daily.dropna(subset=["capture"])
    min_price_day = slots.loc[slots["da_price"].idxmin(), "date"] if not slots.empty else daily["date"].iloc[-1]
    default_day = {
        "Best capture": ranked.loc[ranked["capture"].idxmax(), "date"] if not ranked.empty else daily["date"].iloc[-1],
        "Worst capture": ranked.loc[ranked["capture"].idxmin(), "date"] if not ranked.empty else daily["date"].iloc[-1],
        "Largest spread": daily.loc[daily["pf_pnl"].idxmax(), "date"],
        "Most negative price": min_price_day,
    }.get(jump or "Latest", daily["date"].iloc[-1])
    with pick_cols[1]:
        day = st.date_input("Delivery day", default_day.date(), daily["date"].min().date(),
                            daily["date"].max().date(), key=f"day_{jump}")
    day = pd.Timestamp(day)
    if day not in set(daily["date"]):
        st.info("No backtest result for this day (missing data or outside the period).")
        st.stop()

    d = daily.loc[daily["date"] == day].iloc[0]
    s = slots[slots["date"] == day]
    r_day = raw_period[raw_period["date"] == day]

    st.markdown('<div class="kpi-grid">' + "".join([
        kpi("Spread captured", pct(d["capture"]), d["date"].strftime("%A %d %B %Y"), hero=True),
        kpi(f"{swatch(FC)}Locked schedule", eur(d["fc_pnl"]),
            f"buy €{d['fc_avg_buy']:.1f} → sell €{d['fc_avg_sell']:.1f}" if d["fc_traded"] else "no trade"),
        kpi(f"{swatch(PF)}Perfect foresight", eur(d["pf_pnl"]),
            f"buy €{d['pf_avg_buy']:.1f} → sell €{d['pf_avg_sell']:.1f}" if d["pf_traded"] else "no trade"),
        kpi("Expected PnL (on forecast)", eur(d["expected_pnl"]),
            f"realised − expected: {eur(d['fc_pnl'] - d['expected_pnl'])}"),
        kpi("Slot overlap with hindsight", f"{pct(d['charge_overlap'], 0)} / {pct(d['discharge_overlap'], 0)}",
            "charge / discharge energy"),
    ]) + "</div>", unsafe_allow_html=True)

    if {"solar_forecast_mw", "wind_total_mw", "residual_load_mw"}.issubset(r_day.columns) and not r_day.empty:
        st.markdown(
            f'<p class="section-note">TSO day-ahead fundamentals for {day:%d %b %Y}: '
            f'Peak solar <b>{r_day["solar_forecast_mw"].max() / 1e3:.1f} GW</b> · '
            f'Avg wind <b>{r_day["wind_total_mw"].mean() / 1e3:.1f} GW</b> · '
            f'Residual load <b>{r_day["residual_load_mw"].min() / 1e3:.1f} – {r_day["residual_load_mw"].max() / 1e3:.1f} GW</b>.</p>',
            unsafe_allow_html=True,
        )

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.64, 0.36])

    def shade(power_col, sign, label):
        on = (s[power_col] * sign > 0).to_numpy()
        times = s["ts"].to_numpy()
        k = 0
        while k < len(on):
            if on[k]:
                j = k
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                x1 = times[j] + pd.Timedelta(minutes=15)
                fig.add_vrect(x0=times[k], x1=x1, fillcolor=MUTED, opacity=0.16 if sign < 0 else 0.32,
                              line_width=0, layer="below", row=1, col=1)
                fig.add_annotation(x=times[k] + (x1 - times[k]) / 2, y=1, yref="y domain", text=label,
                                   showarrow=False, yanchor="bottom", font=dict(size=11, color=INK_2), row=1, col=1)
                k = j + 1
            else:
                k += 1

    # Optional 80% quantile prediction band [q10, q90]
    if has_quantiles and not r_day.empty and forecast_col != "price_yesterday":
        fig.add_scatter(x=r_day["ts"], y=r_day["forecast_q90"], line=dict(width=0),
                        showlegend=False, hoverinfo="skip", row=1, col=1)
        fig.add_scatter(x=r_day["ts"], y=r_day["forecast_q10"], name="80% interval (q10–q90)",
                        fill="tonexty", fillcolor="rgba(42,120,214,0.12)", line=dict(width=0),
                        hovertemplate="q10: %{y:.1f} €/MWh<extra></extra>", row=1, col=1)

    fig.add_scatter(x=s["ts"], y=s["da_price"], name="Actual price", line=dict(color=PF, width=2, shape="hv"),
                    hovertemplate="%{y:.2f} €/MWh<extra>Actual</extra>", row=1, col=1)
    fig.add_scatter(x=s["ts"], y=s["forecast"], name="Forecast price", line=dict(color=FC, width=2, dash="dot"),
                    hovertemplate="%{y:.2f} €/MWh<extra>Forecast</extra>", row=1, col=1)
    fig.add_scatter(x=s["ts"], y=s["fc_soc"] / energy * 100, name=FC_NAME + " SoC",
                    line=dict(color=FC, width=2, shape="hv"),
                    hovertemplate="%{y:.0f}%<extra>" + FC_NAME + "</extra>", row=2, col=1)
    fig.add_scatter(x=s["ts"], y=s["pf_soc"] / energy * 100, name=PF_NAME + " SoC",
                    line=dict(color=PF, width=2, dash="dash", shape="hv"), showlegend=True,
                    hovertemplate="%{y:.0f}%<extra>" + PF_NAME + "</extra>", row=2, col=1)
    shade("fc_power", -1, "Charge")
    shade("fc_power", 1, "Discharge")
    style(fig, 560)
    fig.update_layout(hovermode="x unified", margin=dict(t=92),
                      title_text=f"Price, forecast band, and state of charge · {day:%A %d %B %Y}")
    fig.update_yaxes(title="Price (€/MWh)", row=1, col=1)
    for level in (soc_min, soc_max):
        fig.add_hline(y=level * 100, line=dict(color=MUTED, width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(title="State of charge", range=[0, 100], dtick=25, ticksuffix="%", row=2, col=1)
    fig.update_xaxes(tickformat="%H:%M", dtick=2 * 3600 * 1000, row=2, col=1)
    st.markdown('<p class="section-note">Grey bands mark locked charge (light) and discharge (dark) quarter-hours; '
                'blue ribbon shows the walk-forward 80% prediction interval.</p>', unsafe_allow_html=True)
    card(fig)

# ---------------------------------------------------------------- tab 3: 15-min uplift & merchant sizing
with tab_commercial:
    st.markdown("#### 1 · Value of Germany's Oct 2025 15-minute SDAC transition")
    st.markdown(
        '<p class="section-note">Compares native 15-minute optimisation against the exact same days averaged to '
        'hourly (60-min) prices—measuring how much extra arbitrage the 15-min MTU unlocked, and how much of that '
        'sub-hourly bonus is captured vs. lost to ramp-hour forecast noise.</p>',
        unsafe_allow_html=True,
    )
    uplift = cached_uplift(
        power, energy, rte, degradation, cycles, soc_min, soc_max, strategy,
        forecast_col, carry_soc, risk_aversion, str(start), str(end),
    )

    st.markdown('<div class="kpi-grid four">' + "".join([
        kpi("Perfect-foresight 15-min uplift", f"+{pct(uplift['pf_uplift_pct'])}",
            f"{eur(uplift['pf_15m'])} vs {eur(uplift['pf_60m'])} hourly", accent=True),
        kpi("Locked-forecast 15-min uplift", f"+{pct(uplift['fc_uplift_pct'])}",
            f"{eur(uplift['fc_15m'])} vs {eur(uplift['fc_60m'])} hourly", hero=True),
        kpi("Sub-hourly bonus captured", pct(uplift["bonus_captured_pct"]),
            f"{eur(uplift['fc_15m'] - uplift['fc_60m'])} of {eur(uplift['pf_15m'] - uplift['pf_60m'])} extra value"),
        kpi("Extra revenue per MW/yr", eur((uplift["fc_15m"] - uplift["fc_60m"]) / power / n_days * 365),
            "annualised 15-min forecast uplift"),
    ]) + "</div>", unsafe_allow_html=True)

    d15_m = uplift["daily_15m"].assign(m=uplift["daily_15m"]["date"].dt.to_period("M").dt.to_timestamp()).groupby("m").agg(
        fc15=("fc_pnl", "sum"), pf15=("pf_pnl", "sum"))
    d60_m = uplift["daily_60m"].assign(m=uplift["daily_60m"]["date"].dt.to_period("M").dt.to_timestamp()).groupby("m").agg(
        fc60=("fc_pnl", "sum"), pf60=("pf_pnl", "sum"))
    um = d15_m.join(d60_m)
    um["pf_bonus"] = um["pf15"] - um["pf60"]
    um["fc_bonus"] = um["fc15"] - um["fc60"]

    fig = go.Figure()
    fig.add_bar(x=um.index, y=um["pf_bonus"], name="Available 15-min bonus (hindsight)", marker_color=PF,
                hovertemplate="%{x|%b %Y}<br>+%{y:,.0f} €<extra>Hindsight bonus</extra>")
    fig.add_bar(x=um.index, y=um["fc_bonus"], name="Captured 15-min bonus (locked forecast)", marker_color=TEAL,
                hovertemplate="%{x|%b %Y}<br>+%{y:,.0f} €<extra>Captured bonus</extra>")
    fig.update_layout(title_text="Monthly 15-minute vs. hourly-averaged arbitrage bonus (€)", barmode="group")
    fig.update_xaxes(tickformat="%b<br>%Y", dtick="M1")
    fig.update_yaxes(title="Extra PnL (€)", tickformat=",.0f")
    card(style(fig, 340))

    st.markdown("---")
    st.markdown("#### 2 · Merchant BESS sizing & tolling comparison (1h vs 2h vs 4h)")
    st.markdown(
        '<p class="section-note">Evaluates the classic merchant BESS investment trade-off: longer duration increases '
        'revenue per kW-year and forecast capture, but lowers revenue per kWh-year of battery capex.</p>',
        unsafe_allow_html=True,
    )
    in_cols = st.columns(5)
    with in_cols[0]:
        capex_kw = st.number_input("Power Capex (€/kW)", 50.0, 400.0, 120.0, 10.0)
    with in_cols[1]:
        capex_kwh = st.number_input("Energy Capex (€/kWh)", 80.0, 500.0, 200.0, 10.0)
    with in_cols[2]:
        opex_kw = st.number_input("Fixed Opex (€/kW/yr)", 0.0, 40.0, 8.0, 1.0)
    with in_cols[3]:
        wacc = st.number_input("Discount rate / WACC (%)", 2.0, 15.0, 8.0, 0.5) / 100.0
    with in_cols[4]:
        tolling_floor = st.number_input("German tolling floor (€/kW/yr)", 30.0, 180.0, 90.0, 5.0)

    val_df = cached_valuation(
        power, rte, degradation, cycles, soc_min, soc_max,
        capex_kw, capex_kwh, opex_kw, 12, wacc,
        forecast_col, carry_soc, risk_aversion, str(start), str(end),
    )

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        labels = [f"{h:g} h ({h * power:g} MWh)" for h in val_df["duration_h"]]
        fig.add_bar(x=labels, y=val_df["rev_eur_kw_yr"], name="Revenue (€/kW-yr)", marker_color=FC,
                    offsetgroup=0, hovertemplate="%{x}<br>€%{y:.1f}/kW-yr<extra></extra>")
        fig.add_bar(x=labels, y=val_df["rev_eur_kwh_yr"], name="Revenue (€/kWh-yr)", marker_color=TEAL,
                    offsetgroup=1, secondary_y=True, hovertemplate="%{x}<br>€%{y:.1f}/kWh-yr<extra></extra>")
        fig.add_hline(y=tolling_floor, line=dict(color=PF, width=1.5, dash="dash"),
                      annotation_text=f"Tolling floor €{tolling_floor:.0f}/kW-yr",
                      annotation_font=dict(color=PF, size=11), annotation_position="top left")
        fig.update_layout(title_text="Duration trade-off: €/kW-yr vs €/kWh-yr (DA-only)", barmode="group")
        fig.update_yaxes(title_text="€/kW-yr", secondary_y=False)
        fig.update_yaxes(title_text="€/kWh-yr", secondary_y=True, showgrid=False)
        card(style(fig, 350))
    with c2:
        disp = val_df.copy()
        disp["duration_h"] = disp["duration_h"].map(lambda h: f"{h:g} h")
        st.dataframe(
            disp[["duration_h", "rev_eur_kw_yr", "rev_eur_kwh_yr", "capture", "cycles_day", "payback_yr", "npv_eur"]],
            hide_index=True, width="stretch",
            column_config={
                "duration_h": st.column_config.TextColumn("Duration"),
                "rev_eur_kw_yr": st.column_config.NumberColumn("€/kW-yr", format="%.1f"),
                "rev_eur_kwh_yr": st.column_config.NumberColumn("€/kWh-yr", format="%.1f"),
                "capture": st.column_config.ProgressColumn("Capture", format="percent", min_value=0, max_value=1),
                "cycles_day": st.column_config.NumberColumn("Cycles/d", format="%.2f"),
                "payback_yr": st.column_config.NumberColumn("Payback (yr)", format="%.1f"),
                "npv_eur": st.column_config.NumberColumn("12y NPV (€)", format="%.0f"),
            },
        )
        st.markdown(
            f'<div class="callout"><b>Commercial note (Germany):</b> Standalone DA arbitrage is only Layer 1 of '
            f'a German merchant BESS stack (~30–50% of full-stack revenue alongside Intraday continuous trading and '
            f'FCR/aFRR ancillary services). Under <b>§ 118 Abs. 6 EnWG</b>, new German BESS assets commissioned '
            f'before Aug 2029 benefit from a 20-year grid-fee (<i>Netzentgelte</i>) exemption; if grid fees apply, '
            f'net merchant EBITDA takes an additional volumetric haircut. Set degradation to <b>€15–25/MWh</b> in '
            f'the sidebar to inspect realistic net LFP economics.</div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------- tab 4: dispatch timing
with tab_timing:
    st.markdown('<p class="section-note">Energy-weighted hour of charging and discharging each day. '
                'Close distributions mean the forecast places trades at the right time of day.</p>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    for col, leg, title in [(c1, "charge_hour", "Charging hour"), (c2, "discharge_hour", "Discharging hour")]:
        with col:
            fig = go.Figure()
            for prefix, color, name in [("fc", FC, FC_NAME), ("pf", PF, PF_NAME)]:
                counts = np.floor(daily[f"{prefix}_{leg}"].dropna()).value_counts().reindex(range(24), fill_value=0)
                fig.add_bar(x=counts.index, y=counts.values, name=name, marker_color=color,
                            hovertemplate="%{x}:00–%{x}:59<br>%{y} days<extra>" + name + "</extra>")
            fig.update_layout(title_text=title, barmode="group")
            fig.update_xaxes(title="Hour of day (Berlin)", dtick=2, range=[-0.6, 23.6])
            fig.update_yaxes(title="Days")
            card(style(fig, 340))

    seasonal = daily.assign(month=daily["date"].dt.to_period("M").dt.to_timestamp()).groupby("month").agg(
        fc_c=("fc_charge_hour", "mean"), pf_c=("pf_charge_hour", "mean"),
        fc_d=("fc_discharge_hour", "mean"), pf_d=("pf_discharge_hour", "mean"),
        co=("charge_overlap", "mean"), do=("discharge_overlap", "mean"))

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for key, color, name, dash in [("pf_c", PF, PF_NAME, "solid"), ("fc_c", FC, FC_NAME, "solid"),
                                       ("pf_d", PF, None, "dot"), ("fc_d", FC, None, "dot")]:
            fig.add_scatter(x=seasonal.index, y=seasonal[key], mode="lines+markers",
                            name=name or "", showlegend=name is not None, legendgroup=color,
                            line=dict(color=color, width=2, dash=dash), marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                            hovertemplate="%{y:.1f} h<extra>" + ("charge" if key.endswith("c") else "discharge") + "</extra>")
        for key, label in [("pf_c", "charge"), ("pf_d", "discharge")]:
            fig.add_annotation(x=seasonal.index[-1], y=seasonal[key].iloc[-1], text=label, showarrow=False,
                               xanchor="left", xshift=8, font=dict(color=INK_2, size=11))
        fig.update_layout(title_text="Average dispatch hour by month")
        fig.update_xaxes(tickformat="%b", dtick="M1", tickfont=dict(size=10))
        fig.update_yaxes(title="Hour of day", range=[0, 24], dtick=4)
        card(style(fig, 340).update_layout(margin_r=80))
    with c2:
        fig = go.Figure()
        fig.add_bar(x=seasonal.index, y=seasonal["co"] * 100, name="Charge", marker_color=FC,
                    hovertemplate="%{x|%b %Y}<br>%{y:.0f}%<extra>Charge</extra>")
        fig.add_bar(x=seasonal.index, y=seasonal["do"] * 100, name="Discharge", marker_color="#1c5cab",
                    hovertemplate="%{x|%b %Y}<br>%{y:.0f}%<extra>Discharge</extra>")
        fig.update_layout(title_text="Quarter-hours matching hindsight", barmode="group")
        fig.update_xaxes(tickformat="%b", dtick="M1", tickfont=dict(size=10))
        fig.update_yaxes(title="% of energy in the same slots", range=[0, 100], ticksuffix="%")
        card(style(fig, 340))

# ---------------------------------------------------------------- tab 5: forecast quality & SHAP
with tab_forecast:
    err = slots["forecast"] - slots["da_price"]
    mae, rmse, bias = err.abs().mean(), np.sqrt((err ** 2).mean()), err.mean()
    corr = daily[["forecast_range", "actual_range"]].corr().iloc[0, 1]
    cov80 = np.nan
    if has_quantiles and not raw_period.empty:
        cov80 = ((raw_period["da_price"] >= raw_period["forecast_q10"]) &
                 (raw_period["da_price"] <= raw_period["forecast_q90"])).mean()

    st.markdown('<div class="kpi-grid">' + "".join([
        kpi("MAE", f"€{mae:.2f}<span class=\"unit\">/MWh</span>", selected_model_label),
        kpi("RMSE", f"€{rmse:.2f}<span class=\"unit\">/MWh</span>", "penalises large misses"),
        kpi("Bias", f"{'+' if bias >= 0 else '−'}€{abs(bias):.2f}<span class=\"unit\">/MWh</span>", "forecast − actual"),
        kpi("Daily range correlation", f"{corr:.2f}", "forecast vs actual max − min"),
        kpi("80% interval coverage", pct(cov80), "actual inside [q10, q90]"),
    ]) + "</div>", unsafe_allow_html=True)

    comp_df = load_optional_csv(COMP_PATH)
    if comp_df is not None:
        st.markdown("#### Walk-forward model benchmark (full 1-year out-of-sample)")
        st.dataframe(
            comp_df[["model", "mae", "rmse", "mae_cheapest_10pct", "mae_expensive_10pct", "peak_within_1h", "trough_within_1h"]],
            hide_index=True, width="stretch",
            column_config={
                "model": st.column_config.TextColumn("Model"),
                "mae": st.column_config.NumberColumn("MAE (€/MWh)", format="%.2f"),
                "rmse": st.column_config.NumberColumn("RMSE (€/MWh)", format="%.2f"),
                "mae_cheapest_10pct": st.column_config.NumberColumn("MAE cheapest 10%", format="%.1f"),
                "mae_expensive_10pct": st.column_config.NumberColumn("MAE peak 10%", format="%.1f"),
                "peak_within_1h": st.column_config.ProgressColumn("Peak ≤ 1 h", format="percent", min_value=0, max_value=1),
                "trough_within_1h": st.column_config.ProgressColumn("Trough ≤ 1 h", format="percent", min_value=0, max_value=1),
            },
        )

    shap_df = load_optional_csv(SHAP_PATH)
    if shap_df is not None:
        st.markdown("#### Explainable AI: Exact TreeSHAP price drivers (Trebbien et al. 2022)")
        top12 = shap_df.head(12).iloc[::-1]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(
                y=top12["label"], x=top12["mean_abs_shap"], orientation="h", marker_color=FC,
                hovertemplate="%{y}<br>Mean |SHAP|: €%{x:.2f}/MWh<extra></extra>",
            ))
            fig.update_layout(title_text="Top 12 global price drivers (mean |SHAP|)")
            fig.update_xaxes(title="Mean |SHAP| impact (€/MWh)")
            card(style(fig, 400, legend=False))
        with c2:
            fig = go.Figure()
            fig.add_bar(y=top12["label"], x=top12["mean_shap_neg_prices"], orientation="h",
                        name="Negative-price slots (< €0)", marker_color=TEAL,
                        hovertemplate="%{y}<br>Neg. prices: %{x:+.1f} €/MWh<extra></extra>")
            fig.add_bar(y=top12["label"], x=top12["mean_shap_peak_prices"], orientation="h",
                        name="Top-10% peak slots", marker_color=PF,
                        hovertemplate="%{y}<br>Peak slots: %{x:+.1f} €/MWh<extra></extra>")
            fig.update_layout(title_text="Signed SHAP impact by market regime (€/MWh)", barmode="group")
            fig.update_xaxes(title="Mean signed SHAP (€/MWh)")
            card(style(fig, 400))

    c1, c2 = st.columns(2)
    with c1:
        by_hour = slots.assign(h=np.floor(slots["hour"]).astype(int), ae=err.abs()).groupby("h")["ae"].mean()
        fig = go.Figure(go.Bar(x=by_hour.index, y=by_hour.values, marker_color=FC,
                               hovertemplate="%{x}:00<br>MAE %{y:.1f} €/MWh<extra></extra>"))
        fig.update_layout(title_text="Forecast error by hour of day")
        fig.update_xaxes(title="Hour of day (Berlin)", dtick=2)
        fig.update_yaxes(title="MAE (€/MWh)")
        card(style(fig, 340, legend=False))
    with c2:
        m = max(daily["forecast_range"].max(), daily["actual_range"].max()) * 1.05
        fig = go.Figure()
        fig.add_scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=AXIS, width=1, dash="dash"),
                        hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=daily["actual_range"], y=daily["forecast_range"], mode="markers",
                        marker=dict(color=FC, size=7, opacity=0.75, line=dict(color=SURFACE, width=1)),
                        customdata=daily["date"].dt.strftime("%a %d %b %Y"),
                        hovertemplate="%{customdata}<br>Actual %{x:.0f} €/MWh<br>Forecast %{y:.0f} €/MWh<extra></extra>")
        fig.update_layout(title_text="Daily price range: forecast vs actual")
        fig.update_xaxes(title="Actual max − min (€/MWh)", range=[0, m], showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title="Forecast max − min (€/MWh)", range=[0, m])
        card(style(fig, 340, legend=False))

    fig = go.Figure()
    fig.add_scatter(x=daily["date"], y=daily["value_lost"], mode="lines", line=dict(color=FC, width=2),
                    hovertemplate="%{x|%a %d %b %Y}<br>%{y:,.0f} € lost<extra></extra>")
    fig.update_layout(title_text="Daily value lost to forecast error")
    fig.update_yaxes(title="€ / day", tickformat=",.0f")
    card(style(fig, 280, legend=False))

# ---------------------------------------------------------------- tab 6: data & method
with tab_data:
    table = daily[["date", "fc_pnl", "pf_pnl", "capture", "fc_avg_buy", "fc_avg_sell",
                   "pf_avg_buy", "pf_avg_sell", "fc_charge_hour", "fc_discharge_hour", "expected_pnl"]]
    st.dataframe(
        table, hide_index=True, width="stretch", height=420,
        column_config={
            "date": st.column_config.DateColumn("Day", format="ddd DD MMM YYYY"),
            "fc_pnl": st.column_config.NumberColumn("Forecast PnL (€)", format="%.0f"),
            "pf_pnl": st.column_config.NumberColumn("Perfect PnL (€)", format="%.0f"),
            "capture": st.column_config.ProgressColumn("Captured", format="percent", min_value=0, max_value=1),
            "fc_avg_buy": st.column_config.NumberColumn("Fcst buy €/MWh", format="%.1f"),
            "fc_avg_sell": st.column_config.NumberColumn("Fcst sell €/MWh", format="%.1f"),
            "pf_avg_buy": st.column_config.NumberColumn("Perfect buy €/MWh", format="%.1f"),
            "pf_avg_sell": st.column_config.NumberColumn("Perfect sell €/MWh", format="%.1f"),
            "fc_charge_hour": st.column_config.NumberColumn("Charge hour", format="%.2f"),
            "fc_discharge_hour": st.column_config.NumberColumn("Discharge hour", format="%.2f"),
            "expected_pnl": st.column_config.NumberColumn("Expected PnL (€)", format="%.0f"),
        },
    )
    st.download_button("Download daily results (CSV)", daily.to_csv(index=False).encode(),
                       "bess_backtest_daily.csv", "text/csv")

    st.markdown(f"""
#### Methodology
- **Forecasting stack** (`3_model/forecast_pipeline.py`) – strictly walk-forward (weekly expanding refit)
  comparing **LEAR** (per-hour LASSO benchmark, Lago & Weron 2021), **LightGBM** (L1 + q10/q90 quantiles),
  and a causal **walk-forward Ensemble** with exact **TreeSHAP** attributions (Trebbien et al. 2022).
- **Features known by 11:00 CET on D−1** – calendar, German public holidays & bridge days, delivery-day
  TSO load/wind/solar/residual-load levels, within-day residual-load rank & 1h ramps, multi-day lagged DA
  prices (D−1, D−2, D−3, D−7), and thermal merit-order SRMC proxies (CCGT & coal marginal costs from `D−2`
  lagged TTF gas, API2 coal, and EUA carbon closes).
- **Optimised (MILP)** – a sparse mixed-integer linear programme (SciPy HiGHS) chooses grid-side AC
  charge/discharge power per quarter-hour under {power:g} MW AC rating, {soc_min:.0%}–{soc_max:.0%} SoC
  ({usable:g} MWh usable of {energy:g} MWh), ≤ {cycles:g} cycles/day, and binary mutual exclusivity
  (no simultaneous charge & discharge during negative prices).
- **Overnight SoC carry** – when enabled, end-of-day stored energy is valued using a causal continuation
  shadow price (estimated solely from day D's D−1 forecast median) and carried across midnight, with
  perfect foresight evaluated on a rolling 48h horizon and final-day liquidation.
- **Uncertainty-aware dispatch** – when α > 0, walk-forward `[q10, q90]` intervals widen the internal
  bid-ask spread in high-uncertainty quarter-hours so the MILP scales back marginal cycling.
- **Efficiency** – {rte:.0%} round-trip, split symmetrically (√RTE = {np.sqrt(rte):.1%}) across charge
  and discharge legs on grid-side AC flows.
- **Limits** – day-ahead only (intraday re-optimisation and FCR/aFRR ancillary stacking are the next layers);
  ENTSO-E `A01` day-ahead series reflect the final TSO day-ahead revision; price-taker assumption.
""")
