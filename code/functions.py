import pandas as pd
from entsoe import EntsoePandasClient

ENTSOE_API_KEY = "70b23db2-5772-4e23-9774-a5fa6974bcca"


def get_day_ahead_price_data(region_code, start_date, end_date):
    """Day-ahead prices (€/MWh) from ENTSO-E A44. Returns a Series indexed in Europe/Berlin."""
    client = EntsoePandasClient(api_key=ENTSOE_API_KEY)

    start = pd.Timestamp(start_date, tz="Europe/Berlin")
    end = pd.Timestamp(end_date, tz="Europe/Berlin")

    prices = client.query_day_ahead_prices(
        country_code=region_code,
        start=start,
        end=end,
    )
    prices.name = "da_eur_mwh"
    return prices
