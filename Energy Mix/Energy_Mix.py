import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from functions import get_day_ahead_price_data
from Energy_type import get_market_fundamentals


# ============================================================
# 1. SETTINGS
# ============================================================

START_DATE = "2026-09-01"
END_DATE = "2026-09-08"

PRICE_REGION = "DE_LU"
GENERATION_REGION = "DE"

OUTPUT_FOLDER = "data"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# 2. DOWNLOAD DATA
# ============================================================

print("Downloading electricity market data...")

prices = get_day_ahead_price_data(
    PRICE_REGION,
    START_DATE,
    END_DATE
)

load, renewables, generation = get_market_fundamentals(
    GENERATION_REGION,
    START_DATE,
    END_DATE
)

print("Download completed!")


# ============================================================
# 3. CLEAN DATA
# ============================================================

# Day-ahead prices
price_df = prices.to_frame(name="Price (EUR/MWh)")

# Load forecast
if isinstance(load, pd.Series):
    load_df = load.to_frame(name="Load forecast (MW)")
else:
    load_df = load.copy()

# Renewable generation forecasts
renewables_df = renewables.copy()

if isinstance(renewables_df, pd.Series):
    renewables_df = renewables_df.to_frame()

# Actual electricity generation
generation_df = generation.copy()

# Flatten MultiIndex columns if necessary
def clean_columns(df):

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):

        df.columns = [
            " - ".join(
                str(value)
                for value in column
                if pd.notna(value) and str(value).strip()
            )
            for column in df.columns
        ]

    else:
        df.columns = df.columns.astype(str)

    return df


load_df = clean_columns(load_df)
renewables_df = clean_columns(renewables_df)
generation_df = clean_columns(generation_df)


# ============================================================
# 4. CLEAN MARKET TABLE
# ============================================================

market = pd.concat(
    [
        price_df,
        load_df,
        renewables_df
    ],
    axis=1
)

market = market.sort_index()

print("\n========== MARKET DATA ==========\n")
print(market.head(20).to_string())

print("\n========== GENERATION DATA ==========\n")
print(generation_df.head(10).to_string())


# ============================================================
# 5. ELECTRICITY PRICE CHART
# ============================================================

fig_prices = go.Figure()

fig_prices.add_trace(
    go.Scatter(
        x=price_df.index,
        y=price_df["Price (EUR/MWh)"],
        mode="lines",
        name="Day-ahead price",
        line=dict(width=2)
    )
)

fig_prices.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Zero price"
)

fig_prices.update_layout(
    title="DE_LU Day-Ahead Electricity Prices",
    xaxis_title="Date",
    yaxis_title="EUR/MWh",
    template="plotly_dark",
    hovermode="x unified",
    height=500
)

fig_prices.show()


# ============================================================
# 6. GENERATION MIX
# ============================================================

# Remove possible non-generation columns
gen_plot = generation_df.select_dtypes(
    include="number"
).copy()

# ENTSO-E may return actual generation and consumption
# columns. Keep generation only to avoid double counting.
generation_columns = [
    col for col in gen_plot.columns
    if "consumption" not in col.lower()
]

gen_plot = gen_plot[generation_columns]

fig_generation = px.area(
    gen_plot,
    x=gen_plot.index,
    y=gen_plot.columns,
    title="German Electricity Generation by Source",
    labels={
        "x": "Date",
        "value": "Generation (MW)",
        "variable": "Energy source"
    }
)

fig_generation.update_layout(
    template="plotly_dark",
    hovermode="x unified",
    height=650,
    legend_title="Generation type"
)

fig_generation.show()


# ============================================================
# 7. RENEWABLE GENERATION FORECAST
# ============================================================

fig_renewables = px.line(
    renewables_df,
    x=renewables_df.index,
    y=renewables_df.columns,
    title="German Wind and Solar Generation Forecast",
    labels={
        "x": "Date",
        "value": "Forecast generation (MW)",
        "variable": "Energy source"
    }
)

fig_renewables.update_layout(
    template="plotly_dark",
    hovermode="x unified",
    height=500
)

fig_renewables.show()


# ============================================================
# 8. ELECTRICITY DEMAND FORECAST
# ============================================================

fig_load = px.line(
    load_df,
    x=load_df.index,
    y=load_df.columns,
    title="German Electricity Demand Forecast",
    labels={
        "x": "Date",
        "value": "Forecast demand (MW)",
        "variable": "Demand"
    }
)

fig_load.update_layout(
    template="plotly_dark",
    hovermode="x unified",
    height=500
)

fig_load.show()


# ============================================================
# 9. PRICE DISTRIBUTION
# ============================================================

fig_distribution = px.histogram(
    price_df,
    x="Price (EUR/MWh)",
    nbins=50,
    title="Distribution of DE_LU Electricity Prices",
    labels={
        "Price (EUR/MWh)": "Electricity price (EUR/MWh)"
    }
)

fig_distribution.update_layout(
    template="plotly_dark",
    height=450
)

fig_distribution.show()


# ============================================================
# 10. DAILY ARBITRAGE SPREADS
# ============================================================

daily = price_df.resample("D").agg(
    min_price=("Price (EUR/MWh)", "min"),
    max_price=("Price (EUR/MWh)", "max"),
    avg_price=("Price (EUR/MWh)", "mean")
)

daily["spread"] = (
    daily["max_price"] - daily["min_price"]
)

fig_spreads = px.bar(
    daily,
    x=daily.index,
    y="spread",
    title="Daily Electricity Price Spread",
    labels={
        "x": "Date",
        "spread": "Maximum - minimum price (EUR/MWh)"
    }
)

fig_spreads.update_layout(
    template="plotly_dark",
    height=450
)

fig_spreads.show()


# ============================================================
# 11. SUMMARY STATISTICS
# ============================================================

summary = pd.DataFrame({
    "Metric": [
        "Average price",
        "Minimum price",
        "Maximum price",
        "Price volatility",
        "Negative-price intervals",
        "Average daily spread"
    ],

    "Value": [
        prices.mean(),
        prices.min(),
        prices.max(),
        prices.std(),
        (prices < 0).sum(),
        daily["spread"].mean()
    ]
})

print("\n========== MARKET SUMMARY ==========\n")
print(summary.to_string(index=False))

# ============================================================
# 12. EXPORT DATA
# ============================================================

price_df.to_csv(
    f"{OUTPUT_FOLDER}/day_ahead_prices.csv"
)

load_df.to_csv(
    f"{OUTPUT_FOLDER}/load_forecast.csv"
)

renewables_df.to_csv(
    f"{OUTPUT_FOLDER}/renewables_forecast.csv"
)

generation_df.to_csv(
    f"{OUTPUT_FOLDER}/actual_generation.csv"
)

market.to_csv(
    f"{OUTPUT_FOLDER}/market_dataset.csv"
)

daily.to_csv(
    f"{OUTPUT_FOLDER}/daily_arbitrage_spreads.csv"
)

summary.to_csv(
    f"{OUTPUT_FOLDER}/market_summary.csv",
    index=False
)

# ============================================================
# 13. SAVE INTERACTIVE CHARTS
# ============================================================

fig_prices.write_html(
    f"{OUTPUT_FOLDER}/electricity_prices.html"
)

fig_generation.write_html(
    f"{OUTPUT_FOLDER}/generation_mix.html"
)

fig_renewables.write_html(
    f"{OUTPUT_FOLDER}/renewable_forecasts.html"
)

fig_load.write_html(
    f"{OUTPUT_FOLDER}/demand_forecast.html"
)

fig_distribution.write_html(
    f"{OUTPUT_FOLDER}/price_distribution.html"
)

fig_spreads.write_html(
    f"{OUTPUT_FOLDER}/daily_spreads.html"
)

print("\nAll datasets and charts exported successfully!")
print(f"Files saved in: {os.path.abspath(OUTPUT_FOLDER)}")