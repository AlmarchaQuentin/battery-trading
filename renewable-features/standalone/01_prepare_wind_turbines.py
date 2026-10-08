"""Merge two German MaStR wind exports and retain the essential turbine fields.

Requires pandas: pip install pandas
Run this script to save 'German wind turbines cleaned.csv' in Downloads.
"""

from pathlib import Path

import pandas as pd


DOWNLOADS = Path.home() / "Downloads"
INPUT_FILES = [
    DOWNLOADS / "German wind farms.csv",
    DOWNLOADS / "German wind farms part 2.csv",
]
OUTPUT_FILE = DOWNLOADS / "German wind turbines cleaned.csv"

# Source headings -> concise English column names, in the output order.
COLUMNS = {
    "MaStR-Nr. der Einheit": "mastr_id",
    "Koordinate: Breitengrad (WGS84)": "latitude",
    "Koordinate: Längengrad (WGS84)": "longitude",
    "Bruttoleistung der Einheit": "capacity_mw",
    "Wind an Land oder auf See": "wind_location",
    "Nabenhöhe der Windenergieanlage": "hub_height_m",
    "Rotordurchmesser der Windenergieanlage": "rotor_diameter_m",
    "Hersteller der Windenergieanlage": "manufacturer",
    "Typenbezeichnung": "model",
    "Inbetriebnahmedatum der Einheit": "commissioning_date",
    "Betriebs-Status": "operational_status",
}
NUMERIC_COLUMNS = ["latitude", "longitude", "capacity_mw", "hub_height_m", "rotor_diameter_m"]


def main():
    # MaStR exports use semicolons and decimal commas. Read only the needed fields.
    parts = [
        pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype="string", usecols=list(COLUMNS))
        for path in INPUT_FILES
    ]
    turbines = pd.concat(parts, ignore_index=True).rename(columns=COLUMNS)
    turbines = turbines[list(COLUMNS.values())].drop_duplicates().reset_index(drop=True)

    # Remove identical overlaps; conflicting rows for one ID need manual review.
    if turbines["mastr_id"].isna().any() or turbines["mastr_id"].duplicated().any():
        raise ValueError("Missing MaStR ID or conflicting records for the same turbine.")

    # Missing source values remain blank; invalid numbers raise an error.
    for column in NUMERIC_COLUMNS:
        turbines[column] = pd.to_numeric(turbines[column].str.replace(",", ".", regex=False))
    turbines["capacity_mw"] /= 1000  # Bruttoleistung is the installed capacity in kW.

    turbines["wind_location"] = turbines["wind_location"].replace({
        "Windenergie an Land": "onshore",
        "Windenergie auf See": "offshore",
    })
    turbines["commissioning_date"] = pd.to_datetime(
        turbines["commissioning_date"], format="%d/%m/%Y"
    )

    # Keep every operational status and original manufacturer/model description.
    turbines.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    print(f"Saved {len(turbines):,} unique turbines to {OUTPUT_FILE}")
    print(turbines["wind_location"].value_counts().to_string())


if __name__ == "__main__":
    main()
