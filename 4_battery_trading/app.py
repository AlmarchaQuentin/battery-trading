"""BESS spread-capture dashboard.

Run from this folder (so the theme in .streamlit/ is picked up):
    cd 4_battery_trading
    streamlit run app.py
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

DATA_PATH = Path(__file__).resolve().parents[1] / "3_model" / "backtest_predictions.csv"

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
GOOD = "#006300"
CRITICAL = "#d03b3b"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

FC_NAME = "Locked schedule"
PF_NAME = "Perfect foresight"

st.set_page_config(
    page_title="BESS Spread Capture",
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
  @media (max-width: 900px) {{ .kpi-grid.six {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .kpi-value .unit {{ font-size: 0.95rem; font-weight: 500; color: {INK_2}; margin-left: 2px; }}
  .kpi {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 0.95rem 1.1rem; }}
  .kpi.hero {{ border-top: 3px solid {FC}; }}
  .kpi-label {{ color: {INK_2}; font-size: 0.8rem; font-weight: 500; }}
  .kpi-value {{ color: {INK}; font-size: 1.6rem; font-weight: 700; margin: 0.2rem 0 0.1rem; }}
  .kpi-sub {{ color: {MUTED}; font-size: 0.78rem; }}
  .kpi-sub .good {{ color: {GOOD}; font-weight: 600; }}
  .kpi-sub .bad {{ color: {CRITICAL}; font-weight: 600; }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: baseline; }}
  .section-note {{ color: {INK_2}; font-size: 0.88rem; margin: -0.4rem 0 0.6rem; }}
  div[data-testid="stTabs"] button p {{ font-size: 0.95rem; font-weight: 600; }}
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


def kpi(label, value, sub="", hero=False):
    return (f'<div class="kpi{" hero" if hero else ""}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def swatch(color):
    return f'<span class="swatch" style="background:{color}"></span>'


@st.cache_data(show_spinner=False)
def load():
    return engine.load_backtest(DATA_PATH)


@st.cache_data(show_spinner="Running backtest…")
def backtest(power, energy, rte, degradation, cycles, soc_min, soc_max, strategy, always_trade, exclude_incomplete):
    asset = engine.BESS(power_mw=power, energy_mwh=energy, rte=rte, degradation_eur_mwh=degradation,
                        cycles_per_day=cycles, soc_min=soc_min, soc_max=soc_max)
    return engine.run_backtest(load(), asset, strategy, always_trade, exclude_incomplete)


# ---------------------------------------------------------------- sidebar
raw = load()
first_day, last_day = raw["date"].min().date(), raw["date"].max().date()

with st.sidebar:
    st.markdown("### Asset")
    power = st.number_input("Power (MW)", 1.0, 500.0, 10.0, 1.0)
    duration = st.select_slider("Duration (h)", options=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0], value=2.0)
    rte = st.slider("Round-trip efficiency (%)", 70, 100, 87) / 100
    soc_lo, soc_hi = st.slider("State-of-charge window (%)", 0, 100, (10, 90), 5,
                               help="The battery is kept inside this band; each day starts and ends at the lower bound.")
    soc_min, soc_max = soc_lo / 100, max(soc_hi, soc_lo + 5) / 100
    degradation = st.number_input("Degradation cost (€/MWh discharged)", 0.0, 100.0, 0.0, 1.0,
                                  help="Throughput cost charged on every MWh sold back to the grid.")

    st.markdown("### Strategy")
    strategy_label = st.radio(
        "Dispatch rule",
        ["Optimised schedule (MILP)", "Simple block rule"],
        help="Optimised: mixed-integer linear programme (HiGHS) choosing any quarter-hours under the power, "
             "SoC, cycle, and no-simultaneous-charge/discharge limits. "
             "Simple block rule: one cycle, charge in the cheapest contiguous window and discharge in the "
             "most expensive later window.",
    )
    strategy = engine.BLOCK if strategy_label.startswith("Simple") else engine.OPTIMISED
    cycles = 1.0
    if strategy == engine.OPTIMISED:
        cycles = st.select_slider("Max cycles per day", options=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], value=1.5)
    always_trade = False
    if strategy == engine.BLOCK:
        always_trade = not st.toggle("Skip days where the forecast spread doesn't cover losses", value=True)

    st.markdown("### Period")
    period = st.date_input("Delivery days", (first_day, last_day), first_day, last_day)
    exclude_incomplete = st.checkbox("Exclude days with missing quarter-hours", value=True)

energy = power * duration
usable = energy * (soc_max - soc_min)
daily_all, slots_all = backtest(power, energy, rte, degradation, cycles, soc_min, soc_max, strategy,
                                always_trade, exclude_incomplete)

start, end = (period if isinstance(period, tuple) and len(period) == 2 else (first_day, last_day))
mask = (daily_all["date"].dt.date >= start) & (daily_all["date"].dt.date <= end)
daily = daily_all[mask].reset_index(drop=True)
slots = slots_all[slots_all["date"].isin(daily["date"])]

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
<div class="hdr-sub">A {power:g} MW / {energy:g} MWh battery, scheduled each day from the price forecast and locked at
11:00 CET on D-1, ahead of the 12:00 CET auction. Its revenue is compared with the perfect-foresight bound
on ENTSO-E clearing prices. {daily['date'].min():%d %b %Y} – {daily['date'].max():%d %b %Y} · {n_days} delivery days.</div>
""", unsafe_allow_html=True)

specs = [
    ("Power", f"{power:g} MW"),
    ("Energy", f"{energy:g} MWh · {duration:g} h"),
    ("Round-trip eff.", f"{rte:.0%}"),
    ("SoC window", f"{soc_min:.0%} – {soc_max:.0%}"),
    ("Usable energy", f"{usable:g} MWh"),
    ("Cycles / day", f"≤ {cycles:g}"),
    ("Schedule locked", "11:00 CET, D-1"),
    ("Prices", "ENTSO-E DE-LU day-ahead, 15 min"),
    ("Dispatch", strategy_label),
]
st.markdown('<div class="spec-strip">' + "".join(
    f'<div class="spec"><div class="spec-k">{k}</div><div class="spec-v">{v}</div></div>' for k, v in specs
) + "</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- KPIs
traded = daily["fc_traded"]
win_rate = (daily.loc[traded, "fc_pnl"] > 0).mean() if traded.any() else np.nan
fc_spread = (daily["fc_avg_sell"] - daily["fc_avg_buy"])[traded].mean()
pf_spread = (daily["pf_avg_sell"] - daily["pf_avg_buy"])[daily["pf_traded"]].mean()
spread_capture = fc_spread / pf_spread if pf_spread else np.nan
per_mw_year = fc_total / power / n_days * 365

st.markdown('<div class="kpi-grid six">' + "".join([
    kpi("Spread captured", pct(capture),
        f"of perfect-foresight PnL", hero=True),
    kpi(f"{swatch(FC)}Locked schedule PnL", eur(fc_total),
        f"{eur(fc_total / n_days)} per day · {eur(per_mw_year)}/MW/yr"),
    kpi(f"{swatch(PF)}Perfect foresight PnL", eur(pf_total), f"{eur(pf_total / n_days)} per day"),
    kpi("Value lost to forecast error", eur(pf_total - fc_total),
        f"{pct(1 - capture)} of the available PnL"),
    kpi("Avg. price spread captured", f'€{fc_spread:,.1f}<span class="unit">/MWh</span>',
        f"vs €{pf_spread:,.1f}/MWh with hindsight · {pct(spread_capture, 0)}"),
    kpi("Cycles per day", f"{daily['fc_cycles'].mean():.2f}",
        f"vs {daily['pf_cycles'].mean():.2f} with hindsight · "
        f'<span class="{"good" if win_rate >= 0.9 else "bad"}">{pct(win_rate, 0)}</span> of traded days profitable'),
]) + "</div>", unsafe_allow_html=True)

tab_overview, tab_day, tab_timing, tab_forecast, tab_data = st.tabs(
    ["Performance", "Daily explorer", "Dispatch timing", "Forecast quality", "Data & method"]
)

# ---------------------------------------------------------------- performance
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
    fig.update_layout(title_text="Cumulative PnL",
                      hovermode="x unified")
    fig.update_yaxes(title="€", tickformat=",.0f")
    st.markdown('<p class="section-note">The shaded gap is the value lost to forecast error.</p>',
                unsafe_allow_html=True)
    card(style(fig, 400).update_layout(margin_r=90))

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
        fig.update_layout(title_text="Monthly PnL",
                          barmode="group")
        fig.update_xaxes(tickformat="%b<br>%Y", dtick="M1")
        fig.update_yaxes(title="€", tickformat=",.0f")
        card(style(fig, 360))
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
        card(style(fig, 360, legend=False))

    c1, c2 = st.columns(2)
    with c1:
        cap = daily["capture"].dropna().clip(-0.5, 1.0) * 100
        fig = go.Figure(go.Histogram(x=cap, xbins=dict(start=-50, end=100.01, size=5), marker_color=FC,
                                     marker_line=dict(color=SURFACE, width=2),
                                     hovertemplate="%{x}%: %{y} days<extra></extra>"))
        fig.add_vline(x=daily["capture"].median() * 100, line=dict(color=INK_2, width=1, dash="dot"),
                      annotation_text=f"median {daily['capture'].median():.0%}",
                      annotation_font=dict(color=INK_2, size=11), annotation_position="top left")
        fig.update_layout(title_text="Daily capture distribution")
        fig.update_xaxes(title="Daily spread captured (%) · clipped to [−50, 100]", ticksuffix="%")
        fig.update_yaxes(title="Days")
        card(style(fig, 360, legend=False))
    with c2:
        lim = [min(0, daily["fc_pnl"].min()), daily["pf_pnl"].max() * 1.05]
        fig = go.Figure()
        fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=AXIS, width=1, dash="dash"),
                        hoverinfo="skip", showlegend=False)
        fig.add_annotation(x=lim[1], y=lim[1], text="100% captured", showarrow=False, xanchor="right",
                           yanchor="bottom", font=dict(color=MUTED, size=11))
        fig.add_scatter(x=daily["pf_pnl"], y=daily["fc_pnl"], mode="markers",
                        marker=dict(color=FC, size=8, opacity=0.75, line=dict(color=SURFACE, width=1)),
                        customdata=np.stack([daily["date"].dt.strftime("%a %d %b %Y"), daily["capture"] * 100], -1),
                        hovertemplate="%{customdata[0]}<br>Perfect: %{x:,.0f} €<br>Forecast: %{y:,.0f} €"
                                      "<br>Captured: %{customdata[1]:.0f}%<extra></extra>", showlegend=False)
        fig.update_layout(title_text="Daily PnL: forecast vs perfect foresight")
        fig.update_xaxes(title="Perfect-foresight PnL (€/day)", range=lim, showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title="Locked-schedule PnL (€/day)", range=lim)
        card(style(fig, 360, legend=False))

# ---------------------------------------------------------------- daily explorer
with tab_day:
    pick_cols = st.columns([3, 2])
    with pick_cols[0]:
        jump = st.segmented_control(
            "Jump to", ["Latest", "Best capture", "Worst capture", "Largest spread"], default="Latest",
        )
    ranked = daily.dropna(subset=["capture"])
    default_day = {
        "Best capture": ranked.loc[ranked["capture"].idxmax(), "date"] if not ranked.empty else daily["date"].iloc[-1],
        "Worst capture": ranked.loc[ranked["capture"].idxmin(), "date"] if not ranked.empty else daily["date"].iloc[-1],
        "Largest spread": daily.loc[daily["pf_pnl"].idxmax(), "date"],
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

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.64, 0.36])

    # shade the locked schedule's charge / discharge quarter-hours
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
                      title_text=f"Price and state of charge · {day:%A %d %B %Y}")
    fig.update_yaxes(title="Price (€/MWh)", row=1, col=1)
    for level in (soc_min, soc_max):
        fig.add_hline(y=level * 100, line=dict(color=MUTED, width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(title="State of charge", range=[0, 100], dtick=25, ticksuffix="%", row=2, col=1)
    fig.update_xaxes(tickformat="%H:%M", dtick=2 * 3600 * 1000, row=2, col=1)
    st.markdown('<p class="section-note">Grey bands mark the quarter-hours the locked schedule charged '
                '(light) and discharged (dark).</p>', unsafe_allow_html=True)
    card(fig)

# ---------------------------------------------------------------- timing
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
        fig.update_layout(title_text="Quarter-hours matching hindsight",
                          barmode="group")
        fig.update_xaxes(tickformat="%b", dtick="M1", tickfont=dict(size=10))
        fig.update_yaxes(title="% of energy in the same slots", range=[0, 100], ticksuffix="%")
        card(style(fig, 340))

# ---------------------------------------------------------------- forecast quality
with tab_forecast:
    err = slots["forecast"] - slots["da_price"]
    mae, rmse, bias = err.abs().mean(), np.sqrt((err ** 2).mean()), err.mean()
    corr = daily[["forecast_range", "actual_range"]].corr().iloc[0, 1]
    st.markdown('<div class="kpi-grid">' + "".join([
        kpi("MAE", f"€{mae:.2f}<span class=\"unit\">/MWh</span>", "mean absolute error, all quarter-hours"),
        kpi("RMSE", f"€{rmse:.2f}<span class=\"unit\">/MWh</span>", "penalises large misses"),
        kpi("Bias", f"{'+' if bias >= 0 else '−'}€{abs(bias):.2f}<span class=\"unit\">/MWh</span>", "forecast − actual"),
        kpi("Daily range correlation", f"{corr:.2f}", "forecast vs actual max − min"),
    ]) + "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        by_hour = slots.assign(h=np.floor(slots["hour"]).astype(int), ae=err.abs()).groupby("h")["ae"].mean()
        fig = go.Figure(go.Bar(x=by_hour.index, y=by_hour.values, marker_color=FC,
                               hovertemplate="%{x}:00<br>MAE %{y:.1f} €/MWh<extra></extra>"))
        fig.update_layout(title_text="Forecast error by hour of day")
        fig.update_xaxes(title="Hour of day (Berlin)", dtick=2)
        fig.update_yaxes(title="MAE (€/MWh)")
        card(style(fig, 360, legend=False))
    with c2:
        m = max(daily["forecast_range"].max(), daily["actual_range"].max()) * 1.05
        fig = go.Figure()
        fig.add_scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=AXIS, width=1, dash="dash"),
                        hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=daily["actual_range"], y=daily["forecast_range"], mode="markers",
                        marker=dict(color=FC, size=8, opacity=0.75, line=dict(color=SURFACE, width=1)),
                        customdata=daily["date"].dt.strftime("%a %d %b %Y"),
                        hovertemplate="%{customdata}<br>Actual %{x:.0f} €/MWh<br>Forecast %{y:.0f} €/MWh<extra></extra>")
        fig.update_layout(title_text="Daily price range: forecast vs actual")
        fig.update_xaxes(title="Actual max − min (€/MWh)", range=[0, m], showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title="Forecast max − min (€/MWh)", range=[0, m])
        card(style(fig, 360, legend=False))

    fig = go.Figure()
    fig.add_scatter(x=daily["date"], y=daily["value_lost"], mode="lines", line=dict(color=FC, width=2),
                    hovertemplate="%{x|%a %d %b %Y}<br>%{y:,.0f} € lost<extra></extra>")
    fig.update_layout(title_text="Daily value lost to forecast error")
    fig.update_yaxes(title="€ / day", tickformat=",.0f")
    card(style(fig, 300, legend=False))

# ---------------------------------------------------------------- data & method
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
- **Data** – `3_model/backtest_predictions.csv`: ENTSO-E DE-LU day-ahead clearing prices and the
  LightGBM model's out-of-sample forecast (weekly re-fit) at 15-minute resolution.
- **Locked schedule** – the delivery-day schedule is optimised on the *forecast* only, as it would be
  when locked at 11:00 CET on D-1 before the 12:00 CET auction, then settled at the *actual* clearing prices.
- **Perfect foresight** – the same optimisation run on the actual prices: the upper bound on what the
  asset could have earned.
- **Optimised (MILP)** – a sparse mixed-integer linear programme (SciPy HiGHS) chooses grid-side AC
  charge/discharge power per quarter-hour, subject to {power:g} MW AC rating, a {soc_min:.0%}–{soc_max:.0%}
  state-of-charge window ({usable:g} MWh usable of {energy:g} MWh), at most {cycles:g} full cycles of usable
  energy per day, binary mutual exclusivity (no simultaneous charge and discharge during negative prices),
  and starting/ending each day at {soc_min:.0%}.
- **Simple block rule** – one cycle: charge in the cheapest contiguous window that fills the usable
  energy, discharge in the most expensive later window.
- **Efficiency** – {rte:.0%} round-trip, split symmetrically (√RTE = {np.sqrt(rte):.1%})
  across charge and discharge legs on grid-side AC flows.
- **Spread captured** = locked-schedule PnL ÷ perfect-foresight PnL over the period.
- **Data alignment** – daily EOD fuel and carbon closes are lagged by 2 calendar days (D−2) so all
  features are known before the 11:00 CET D−1 lock. Note that ENTSO-E A01 day-ahead RES/load series
  reflect the final TSO day-ahead revision.
- **Not modelled** – bid/fill risk, grid fees, ancillary services, intraday re-optimisation,
  state-of-charge carried across days, and capacity fade.
""")
