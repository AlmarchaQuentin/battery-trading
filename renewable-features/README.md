# DE-LU renewable and calendar features

Minimal runtime for turbine cleaning, geographical mapping, curve inventory,
proxy assignment, fixed-run weather collection and renewable/calendar features.
Run commands from this folder. Use Python 3.12; the reference patch is 3.12.14.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

For other platforms, use `python3.12` and `.venv/bin/python`.

Place the two original inventory exports at:

```text
data/raw/German wind farms.csv
data/raw/German wind farms part 2.csv
```

Then run the wind stages in order:

```powershell
.\.venv\Scripts\python.exe scripts/run_wind_pipeline.py prepare --check
.\.venv\Scripts\python.exe scripts/run_wind_pipeline.py prepare
.\.venv\Scripts\python.exe scripts/run_wind_pipeline.py map
.\.venv\Scripts\python.exe scripts/run_wind_pipeline.py inventory
.\.venv\Scripts\python.exe scripts/run_wind_pipeline.py proxy
```

The launcher uses this folder's `data/` and `outputs/` paths. It seeds the reviewed
curve-source configuration from `config/` on the first inventory run; an existing
reviewed manifest is preserved. Missing geography/catalogue caches are downloaded.
Source URLs and attribution remain in the scripts and source manifest; keep the
source notices and provenance receipts with downloaded data.

Collect weather with an explicit model cycle and horizon, for example:

```powershell
.\.venv\Scripts\python.exe scripts/run_wind_pipeline.py forecast --run 2026-10-05T00:00Z --hours 48
```

To build combined generation and calendar features, supply normalized capacity
and forecast CSVs with their `.provenance.json` sidecars, aware delivery boundaries,
and the information cutoff. View all required arguments with:

```powershell
.\.venv\Scripts\python.exe examples/build_features.py --help
```

Optional tilted-panel PV requires `pip install '.[solar]'`; the default horizontal
PV calculation uses the pinned dependencies. Optional authenticated raw collection
requires `pip install '.[entsoe]'` and a local `ENTSOE_API_KEY` process variable.

Datasets, outputs, credentials, demos and tests are not included. Matching past
results requires the same raw exports, reviewed map registry, cached geography
and curve sources, and saved weather capture. Fresh downloads can change results;
weather capture timestamps and HTML IDs can differ between runs. These features
do not implement battery dispatch or establish forecast accuracy or trading profit.
