# German wind pipeline

Nine Python files for turbine cleaning, geographical mapping, curve inventory,
proxy assignment and fixed-run weather collection: five processing scripts,
three imported helpers and one portable launcher.
Run commands from this folder. Use Python 3.12; the reference patch is 3.12.14.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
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

Datasets, outputs, credentials, demos and tests are not included. Matching past
results requires the same raw exports, reviewed map registry, cached geography
and curve sources, and saved weather capture. Fresh downloads can change results;
weather capture timestamps and HTML IDs can differ between runs.
