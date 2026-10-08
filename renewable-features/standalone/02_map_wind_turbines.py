"""Map Germany's turbines and summarize a fixed 10 x 10 km geographical grid.

Install: pip install pandas numpy scipy folium pyproj shapely pillow pyshp
Run after 01_prepare_wind_turbines.py. Outputs go to Downloads/German wind map.
Keep numbered helpers 03_geographical_data.py and 04_turbine_details.py beside this file.
Public data are downloaded once and cached outside the code folder.
Terrain statistics use 100 fixed sample points per square, not a full raster census.
Squares are 10,000 m in EPSG:3035; ground distances vary slightly with projection.
"""

import base64
import json
import sys
import zlib
from datetime import datetime, timezone
from html import escape
from importlib import import_module
from pathlib import Path
from urllib.request import Request, urlopen

import folium
import numpy as np
import pandas as pd
from branca.colormap import StepColormap
from branca.element import MacroElement, Template
from folium.plugins import FastMarkerCluster
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import box, mapping, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

# import_module supports the numbered filenames used in this code folder.
sys.dont_write_bytecode = True  # Keep the Desktop folder limited to readable source files.
geography = import_module("03_geographical_data")
details = import_module("04_turbine_details")

INPUT_FILE = Path.home() / "Downloads" / "German wind turbines cleaned.csv"
OUTPUT_DIR = Path.home() / "Downloads" / "German wind map"
RAW_FILES = [Path.home() / "Downloads" / name for name in
             ("German wind farms.csv", "German wind farms part 2.csv")]
CURVE_REGISTRY = OUTPUT_DIR / "Reviewed turbine power curves.csv"
CELL_SIZE_M = 10_000
STATES_URL = (
    "https://sgx.geodatenzentrum.de/wfs_vg250?service=WFS&version=2.0.0"
    "&request=GetFeature&typeNames=vg250_lan&outputFormat=application%2Fjson"
    "&srsName=EPSG%3A4326&count=100"
)
TO_GRID = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
TO_MAP = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)


def load_states():
    """Download one small official boundary file, then reuse its local cache."""
    cache = OUTPUT_DIR / "german_states.geojson"
    if not cache.exists():
        with urlopen(Request(STATES_URL, headers={"User-Agent": "German-wind-map/1.0"}), timeout=60) as response:
            content = response.read(10_000_001)
        if len(content) > 10_000_000:
            raise ValueError("Unexpectedly large boundary response.")
        json.loads(content)  # Validate before caching.
        cache.write_bytes(content)
    data = json.loads(cache.read_text(encoding="utf-8"))
    # VG250 contains land and water records: gf=4,bsg=1 selects the 16 land Länder.
    states = {}
    for feature in data["features"]:
        properties = feature["properties"]
        if int(properties["gf"]) != 4 or int(properties["bsg"]) != 1:
            continue
        # Repair occasional source ring intersections and retain polygonal land only.
        geometry = make_valid(transform(TO_GRID.transform, shape(feature["geometry"])))
        if geometry.geom_type == "GeometryCollection":
            geometry = unary_union([part for part in geometry.geoms if part.geom_type in ("Polygon", "MultiPolygon")])
        states[properties["gen"]] = geometry
    if len(states) != 16 or not all(geometry.is_valid for geometry in states.values()):
        raise ValueError("Expected valid land boundaries for all 16 Länder.")
    return states


def prepare_turbines(country):
    """Keep unlocated records separately; assign every located turbine to one cell."""
    turbines = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    turbines = details.enrich_turbines(
        turbines, RAW_FILES, CURVE_REGISTRY if CURVE_REGISTRY.exists() else None
    )
    if turbines["mastr_id"].isna().any() or turbines["mastr_id"].duplicated().any():
        raise ValueError("The cleaned file must contain one unique MaStR ID per turbine.")
    unlocated = turbines[turbines[["latitude", "longitude"]].isna().any(axis=1)].copy()
    located = turbines.drop(index=unlocated.index).copy()
    if located.empty or not (located.latitude.between(-90, 90) & located.longitude.between(-180, 180)).all():
        raise ValueError("No located turbines, or coordinates outside valid latitude/longitude ranges.")
    located["easting_m"], located["northing_m"] = TO_GRID.transform(located.longitude, located.latitude)
    located["grid_x"] = (np.floor(located.easting_m / CELL_SIZE_M) * CELL_SIZE_M).astype(int)
    located["grid_y"] = (np.floor(located.northing_m / CELL_SIZE_M) * CELL_SIZE_M).astype(int)
    located["cell_id"] = "10kmN" + located.grid_y.astype(str) + "E" + located.grid_x.astype(str)
    # Offshore points naturally lie outside land. Flag onshore points for coordinate review.
    from shapely.geometry import Point
    land = prep(country)
    located["coordinate_review"] = [
        kind == "onshore" and not land.covers(Point(x, y))
        for kind, x, y in zip(located.wind_location, located.easting_m, located.northing_m)
    ]
    return located, unlocated


def build_grid(states, country, turbines):
    """Keep whole squares intersecting Germany, plus every occupied offshore/outside cell."""
    minimum_x, minimum_y, maximum_x, maximum_y = country.bounds
    land = prep(country)
    cells = set()
    for x in range(int(minimum_x // CELL_SIZE_M) * CELL_SIZE_M, int(maximum_x), CELL_SIZE_M):
        for y in range(int(minimum_y // CELL_SIZE_M) * CELL_SIZE_M, int(maximum_y), CELL_SIZE_M):
            if land.intersects(box(x, y, x + CELL_SIZE_M, y + CELL_SIZE_M)):
                cells.add((x, y))
    cells.update(zip(turbines.grid_x, turbines.grid_y))

    prepared_states = {name: prep(geometry) for name, geometry in states.items()}
    records, polygons = [], {}
    for x, y in sorted(cells):
        square = box(x, y, x + CELL_SIZE_M, y + CELL_SIZE_M)
        cell_id = f"10kmN{y}E{x}"
        longitude, latitude = TO_MAP.transform(x + CELL_SIZE_M / 2, y + CELL_SIZE_M / 2)
        state_areas = {name: square.intersection(states[name]).area for name, boundary in
                       prepared_states.items() if boundary.intersects(square)}
        records.append({
            "cell_id": cell_id, "easting_m": x, "northing_m": y, "area_km2": CELL_SIZE_M ** 2 / 1e6,
            "center_latitude": latitude, "center_longitude": longitude,
            "laender": ", ".join(name for name, boundary in prepared_states.items() if boundary.intersects(square)),
            "bundesland": max(state_areas, key=state_areas.get) if state_areas else None,
            "german_land_share_pct": round(square.intersection(country).area / CELL_SIZE_M ** 2 * 100, 2),
        })
        polygons[cell_id] = square

    turbines = turbines.assign(
        onshore_count=turbines.wind_location.eq("onshore").astype(int),
        offshore_count=turbines.wind_location.eq("offshore").astype(int),
        onshore_mw=turbines.capacity_mw.where(turbines.wind_location.eq("onshore"), 0),
        offshore_mw=turbines.capacity_mw.where(turbines.wind_location.eq("offshore"), 0),
    )
    summary = turbines.groupby("cell_id").agg(
        turbine_count=("mastr_id", "size"), capacity_mw=("capacity_mw", "sum"),
        onshore_count=("onshore_count", "sum"), offshore_count=("offshore_count", "sum"),
        onshore_mw=("onshore_mw", "sum"), offshore_mw=("offshore_mw", "sum"),
        mean_hub_height_m=("hub_height_m", "mean"), known_hub_heights=("hub_height_m", "count"),
        mean_rotor_diameter_m=("rotor_diameter_m", "mean"), known_rotor_diameters=("rotor_diameter_m", "count"),
        coordinate_review_count=("coordinate_review", "sum"),
    )
    grid = pd.DataFrame(records).set_index("cell_id").join(summary)
    count_columns = ["turbine_count", "onshore_count", "offshore_count", "known_hub_heights",
                     "known_rotor_diameters", "coordinate_review_count"]
    grid[count_columns] = grid[count_columns].fillna(0).astype(int)
    grid[["capacity_mw", "onshore_mw", "offshore_mw"]] = grid[["capacity_mw", "onshore_mw", "offshore_mw"]].fillna(0)
    grid = grid.reset_index()
    weighted, models = details.summarize_turbines(turbines)
    grid = grid.merge(weighted, on="cell_id", how="left", validate="one_to_one")
    grid["fleet_classification"] = np.select(
        [(grid.onshore_count > 0) & (grid.offshore_count > 0), grid.offshore_count > 0,
         grid.onshore_count > 0], ["mixed", "offshore", "onshore"], default="no turbines"
    )
    return grid, polygons, models


def display(value, digits=2):
    """Format missing values, numbers, dates and source strings consistently."""
    if pd.isna(value):
        return "Not recorded"
    if isinstance(value, (float, np.floating)):
        if 0 < abs(value) < 10 ** -digits:
            return f"{value:.6g}"
        return f"{value:,.{digits}f}"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return escape(str(value))


def detail_table(record, fields):
    return '<table class="cell-data">' + "".join(
        f"<tr><th>{label}</th><td>{display(record[field], digits)}</td></tr>"
        for field, label, digits in fields
    ) + "</table>"


def curve_previews(registry):
    """Plot supplied curve points in MW; no extrapolation or invented points."""
    previews = {}
    if not registry.exists():
        return previews
    for key, group in details.load_curve_registry(registry).groupby("model_variant_key"):
        speeds = group.speed_ms.to_numpy()
        power = (group.power_fraction * group.capacity_mw).to_numpy()
        points = " ".join(f"{30 + speed / max(speeds.max(), 1) * 250:.1f},"
                          f"{105 - mw / max(power.max(), .001) * 85:.1f}"
                          for speed, mw in zip(speeds, power))
        source = escape(str(group.source.iloc[0]))
        notes = escape(str(group.curve_notes.iloc[0])) if "curve_notes" in group else "Published model reference."
        reference = escape(str(group.reference_source.iloc[0])) if "reference_source" in group else ""
        previews[key] = (
            '<details><summary>Published reference curve</summary>'
            f'<svg width="300" height="135" viewBox="0 0 300 135" aria-label="Power curve">'
            '<path d="M30 15 V105 H285" fill="none" stroke="#888"/>'
            f'<polyline points="{points}" fill="none" stroke="#185e91" stroke-width="2"/>'
            f'<text x="3" y="12" font-size="10">{power.max():.2f} MW</text>'
            '<text x="20" y="120" font-size="10">0</text>'
            f'<text x="220" y="120" font-size="10">{speeds.max():g} m/s</text></svg>'
            f'<p class="source">{notes}<br>Data: {source}<br>Reference: {reference}</p></details>'
        )
    return previews


def cell_popup(record, turbines, models, curves):
    """Keep cell facts compact; expand model curves and individual turbine rows."""
    geographical = [
        ("cell_id", "Grid cell ID", 0), ("center_latitude", "Centroid latitude", 6),
        ("center_longitude", "Centroid longitude", 6), ("area_km2", "Full square area (km²)", 0),
        ("german_land_share_pct", "German land area in full square (%)", 1),
        ("bundesland", "Bundesland with largest German land area", 0),
        ("laender", "All intersecting Länder", 0),
        ("nearest_city", "Nearest major city", 0), ("nearest_city_country", "City country", 0),
        ("nearest_city_distance_km", "Distance from centroid (km)", 1),
        ("terrain_classification", "Sampled land / coast / sea", 0),
        ("land_elevation_mean_m", "Sampled mean land elevation (m)", 1),
        ("land_elevation_range_m", "Sampled land elevation range (m)", 1),
        ("land_elevation_std_m", "Sampled land elevation standard deviation (m)", 1),
        ("elevation_sample_count", "Valid land elevation sample points", 0),
        ("elevation_eligible_sample_count", "Sample points eligible for land elevation", 0),
        ("elevation_refined_sample_count", "Samples checked at finer DEM resolution", 0),
        ("elevation_review_sample_count", "Uncertain coastal elevation samples excluded", 0),
        ("land_cover_dominant", "Dominant sampled land cover", 0),
        ("tree_cover_pct", "Tree cover samples (%)", 0), ("cropland_pct", "Cropland samples (%)", 0),
        ("built_area_pct", "Built area samples (%)", 0), ("sea_pct", "Sea samples (%)", 0),
        ("water_pct", "Non-ocean water samples (%)", 0), ("other_cover_pct", "Other cover samples (%)", 0),
        ("unknown_cover_pct", "Unknown cover samples (%)", 0),
        ("roughness_proxy", "Terrain roughness proxy", 0),
    ]
    fleet = [
        ("turbine_count", "Number of turbines", 0), ("capacity_mw", "Total installed capacity (MW)", 3),
        ("fleet_classification", "Turbine onshore / offshore classification", 0),
        ("onshore_count", "Onshore turbines", 0), ("offshore_count", "Offshore turbines", 0),
        ("weighted_hub_height_m", "Capacity-weighted hub height (m)", 1),
        ("hub_height_capacity_coverage_pct", "Capacity with recorded hub height (%)", 1),
        ("mean_hub_height_m", "Unweighted mean hub height (m)", 1),
        ("known_hub_heights", "Units with recorded hub height", 0),
        ("weighted_rotor_diameter_m", "Capacity-weighted rotor diameter (m)", 1),
        ("rotor_diameter_capacity_coverage_pct", "Capacity with recorded rotor diameter (%)", 1),
        ("mean_rotor_diameter_m", "Unweighted mean rotor diameter (m)", 1),
        ("known_rotor_diameters", "Units with recorded rotor diameter", 0),
        ("min_rotor_diameter_m", "Smallest rotor diameter (m)", 1),
        ("max_rotor_diameter_m", "Largest rotor diameter (m)", 1),
        ("earliest_commissioning_date", "Earliest commissioning", 0),
        ("latest_commissioning_date", "Latest commissioning", 0),
        ("known_decommissioning_dates", "Recorded decommissioning dates", 0),
        ("curve_capacity_coverage_pct", "Capacity with supplied reference curves (%)", 1),
        ("coordinate_review_count", "Coordinates to review", 0),
    ]
    html = '<div class="cell-popup"><h3>Geographical data</h3>' + detail_table(record, geographical)
    html += '<h3>Wind turbines</h3>' + detail_table(record, fleet)
    if turbines is not None:
        html += '<details><summary>Turbine models and power curves</summary><div class="wide-table">'
        html += '<table class="cell-data"><tr><th>Manufacturer / model</th><th>Rated MW</th>'
        html += '<th>Rotor m</th><th>Units</th><th>Fleet MW</th><th>Power curve</th></tr>'
        for model in models.itertuples(index=False):
            curve = curves.get(model.model_variant_key, "Not supplied for this exact recorded variant")
            html += (f'<tr><td>{display(model.manufacturer)} / {display(model.model)}</td>'
                     f'<td>{display(model.rated_capacity_mw, 3)}</td><td>{display(model.rotor_diameter_m, 2)}</td>'
                     f'<td>{model.turbine_count}</td><td>{display(model.fleet_capacity_mw, 3)}</td><td>{curve}</td></tr>')
        html += '</table></div></details>'
        html += '<details><summary>Individual coordinates, dimensions and dates</summary><div class="wide-table">'
        columns = ["mastr_id", "latitude", "longitude", "capacity_mw", "hub_height_m", "rotor_diameter_m",
                   "manufacturer", "model", "wind_location", "commissioning_date", "decommissioning_date",
                   "operational_status"]
        labels = ["MaStR ID", "Latitude", "Longitude", "MW", "Hub m", "Rotor m", "Manufacturer", "Model",
                  "On / offshore", "Commissioned", "Decommissioned", "Status"]
        html += '<table class="cell-data"><tr>' + ''.join(f'<th>{label}</th>' for label in labels) + '</tr>'
        for row in turbines[columns].itertuples(index=False, name=None):
            html += '<tr>' + ''.join(f'<td>{display(value, 6 if i in (1, 2) else 3)}</td>'
                                    for i, value in enumerate(row)) + '</tr>'
        html += '</table></div></details>'
    html += ('<p class="source">Land cover: 2025 Sentinel-2 classification sampled at 100 fixed points; '
             'trees are not a formal forest inventory, crops exclude some pasture. '
             'Roughness is a cover proxy, not a measured aerodynamic roughness length. '
             'Elevation uses mixed-vintage DEM tiles, excludes sea/inland water, and reports sampled extrema. '
             'Uncertain deep coastal samples are flagged and excluded; valid negative mine heights remain. '
             'Sea mask: Natural Earth 1:10 million. Nearest city: GeoNames population &gt;15,000 or capitals. '
             'Blank decommissioning dates are unrecorded; curves are published model references, '
             'not measured curves or verified operating modes for each installation.</p></div>')
    return html


def create_map(states, grid, polygons, turbines, models, missing_count):
    """Render an interactive overview: click squares, or enable individual turbines."""
    wind_map = folium.Map(location=[51.2, 10.4], zoom_start=6, tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(
        "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", name="Terrain, contours and cities",
        subdomains="abc", max_native_zoom=16, max_zoom=18,
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OSM</a>, SRTM | '
             '<a href="https://opentopomap.org">OpenTopoMap</a> (CC-BY-SA)',
    ).add_to(wind_map)
    folium.TileLayer("OpenStreetMap", name="Streets and cities", show=False).add_to(wind_map)

    boundaries = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(transform(TO_MAP.transform, geometry.simplify(100))),
         "properties": {"name": name}} for name, geometry in states.items()
    ]}
    folium.GeoJson(boundaries, name="Länder boundaries",
                   style_function=lambda _: {"color": "#34495e", "weight": 2, "fillOpacity": 0},
                   interactive=False).add_to(wind_map)
    labels = folium.FeatureGroup(name="Länder names")
    for name, geometry in states.items():
        point = geometry.representative_point()
        longitude, latitude = TO_MAP.transform(point.x, point.y)
        folium.Marker([latitude, longitude], icon=folium.DivIcon(
            html=f'<div class="state-label">{escape(name)}</div>', class_name="state-name-icon",
            icon_size=(180, 20), icon_anchor=(90, 10)
        )).add_to(labels)
    labels.add_to(wind_map)

    maximum = max(650, float(grid.capacity_mw.max()) + 1)
    colors = StepColormap(["#fff7bc", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#cc4c02"],
                         index=[0, 5, 20, 50, 100, 250, maximum], vmin=0, vmax=maximum,
                         caption="Installed wind capacity per square (MW)")
    grouped_turbines = {cell: group for cell, group in turbines.groupby("cell_id")}
    grouped_models = {cell: group for cell, group in models.groupby("cell_id")}
    curves = curve_previews(CURVE_REGISTRY)
    features = []
    for record in grid.to_dict(orient="records"):
        cell_id = record["cell_id"]
        popup = cell_popup(record, grouped_turbines.get(cell_id), grouped_models.get(cell_id), curves)
        properties = {key: record[key] for key in ("cell_id", "turbine_count", "capacity_mw")}
        # Compress repeated table labels; the browser expands only the clicked square.
        packed = base64.b64encode(zlib.compress(popup.encode("utf-8"))).decode("ascii")
        properties["detail_html"] = f'<div class="packed-details" data-packed="{packed}">Loading details…</div>'
        features.append({"type": "Feature", "id": cell_id, "properties": properties,
                         "geometry": mapping(transform(TO_MAP.transform, polygons[record["cell_id"]]))})
    cell_layer = folium.GeoJson(
        {"type": "FeatureCollection", "features": features}, name="10 km squares",
        style_function=lambda feature: {
            "color": "#687782", "weight": .4,
            "fillColor": colors(feature["properties"]["capacity_mw"]),
            "fillOpacity": .48 if feature["properties"]["turbine_count"] else .03,
        },
        highlight_function=lambda _: {"color": "#142b40", "weight": 2, "fillOpacity": .65},
        tooltip=folium.GeoJsonTooltip(fields=["cell_id", "turbine_count", "capacity_mw"],
                                      aliases=["Square", "Turbines", "Installed MW"], localize=True),
        popup=folium.GeoJsonPopup(fields=["detail_html"], labels=False, max_width=620),
    ).add_to(wind_map)
    popup_loader = MacroElement()
    popup_loader._template = Template("""
        {% macro script(this, kwargs) %}
        {{this._parent.get_name()}}.on('popupopen', async function(event) {
            const holder = event.popup.getElement().querySelector('.packed-details');
            if (!holder || holder.dataset.decoded) return;
            try {
                const bytes = Uint8Array.from(atob(holder.dataset.packed), c => c.charCodeAt(0));
                const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
                holder.innerHTML = await new Response(stream).text();
                holder.dataset.decoded = 'yes';
                // Static content prevents resizing from re-creating the packed placeholder.
                event.popup.setContent(holder);
            } catch (error) {
                console.error('Cell detail expansion failed', error);
                holder.textContent = 'Details could not load. Open the exported CSV tables.';
            }
        });
        {% endmacro %}
    """)
    popup_loader.add_to(wind_map)
    colors.add_to(wind_map)

    # FastMarkerCluster keeps 31,000+ individual points usable without thousands of Python markers.
    points = []
    for turbine in turbines.itertuples():
        # Keep point values once; build its description only when the point opens.
        values = [turbine.mastr_id, turbine.cell_id, turbine.capacity_mw, turbine.wind_location,
                  turbine.hub_height_m, turbine.rotor_diameter_m, turbine.manufacturer, turbine.model,
                  turbine.commissioning_date, turbine.decommissioning_date, turbine.operational_status,
                  turbine.power_curve_status]
        points.append([turbine.latitude, turbine.longitude, *[display(value, 3) for value in values]])
    callback = """function(row) {
        return L.circleMarker([row[0], row[1]], {radius:4,color:'#123d68',weight:1,fillOpacity:0.8})
            .bindPopup(function() {
                return `<b>${row[2]}</b><br>${row[3]}<br>
                    GPS: ${row[0].toFixed(6)}, ${row[1].toFixed(6)}<br>${row[4]} MW, ${row[5]}<br>
                    Hub: ${row[6]} m; rotor: ${row[7]} m<br>${row[8]} — ${row[9]}<br>
                    Commissioned: ${row[10]}<br>Decommissioned: ${row[11]}<br>${row[12]}<br>Power curve: ${row[13]}`;
            }, {maxWidth:350});
    }"""
    turbine_layer = folium.FeatureGroup(name="Individual turbines", show=False)
    FastMarkerCluster(points, callback=callback, control=False).add_to(turbine_layer)
    turbine_layer.add_to(wind_map)
    folium.LayerControl(collapsed=False).add_to(wind_map)
    wind_map.fit_bounds([[47.0, min(5.5, turbines.longitude.min() - .2)],
                         [max(55.1, turbines.latitude.max() + .2), 15.5]])
    wind_map.get_root().header.add_child(folium.Element("""
        <style>.state-label{font:600 13px Arial;text-align:center;color:#263747;
        text-shadow:0 0 3px white,0 0 3px white,0 0 3px white;pointer-events:none;}
        .state-name-icon{background:none;border:none;pointer-events:none;}
        .cell-popup{max-height:65vh;width:min(570px,70vw);overflow-y:auto;font:12px Arial;}
        .cell-popup h3{margin:10px 0 5px;font-size:14px;}
        .cell-data{width:100%;border-collapse:collapse;}
        .cell-data th,.cell-data td{padding:4px 6px;border-bottom:1px solid #ddd;text-align:left;}
        .cell-data th{font-weight:600;}.wide-table{overflow-x:auto;}
        .wide-table td,.wide-table th{white-space:nowrap;}
        .cell-popup details{margin:10px 0;}.cell-popup summary{cursor:pointer;font-weight:600;}
        .source{font-size:10px;color:#586573;max-width:550px;white-space:normal;overflow-wrap:anywhere;}</style>
    """))
    wind_map.get_root().html.add_child(folium.Element(f"""
        <div style="position:fixed;top:12px;left:55px;z-index:1000;background:white;padding:10px 14px;
                    border-radius:5px;font:13px Arial;box-shadow:0 1px 6px #999;max-width:360px">
            <b>German wind turbines · 10 × 10 km</b><br>
            {len(turbines):,} located · {missing_count:,} without coordinates<br>
            Click a square for details. Use layers to show turbines.<br>
            Squares include sampled elevation, land cover and fleet details.<br>
            <details><summary>Data sources and limits</summary>
            Terrain: <a href="https://registry.opendata.aws/terrain-tiles/">Mapzen/AWS DEM tiles</a> (mixed vintages),
            <a href="https://github.com/tilezen/joerd/blob/master/docs/attribution.md">DEM source credits</a>.<br>
            DEM credits: EU-funded Copernicus EU-DEM; NOAA ETOPO1; USGS SRTM/GMTED.<br>
            Cover: <a href="https://livingatlas.arcgis.com/landcover/">Esri / Impact Observatory / Microsoft</a>, 2025, CC BY 4.0.<br>
            Sea: <a href="https://www.naturalearthdata.com/about/terms-of-use/">Natural Earth</a>, public domain.<br>
            Cities: <a href="https://www.geonames.org/about.html">GeoNames</a>, CC BY 4.0.<br>
            100 sample points per square; approximate cover/elevation statistics.<br>
            Power curves are supplied only for reviewed variants; other curves stay unknown.<br>
            Boundaries: © <a href="https://www.bkg.bund.de">BKG 2026</a>,
            <a href="https://www.govdata.de/dl-de/by-2-0">dl-de/by-2-0</a> (reprojected/simplified).
            </details>
        </div>
    """))
    wind_map.save(OUTPUT_DIR / "German wind map.html")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    states = load_states()
    country = unary_union(list(states.values()))
    turbines, unlocated = prepare_turbines(country)
    grid, polygons, models = build_grid(states, country, turbines)
    geographical_data = geography.sample_geography(grid, OUTPUT_DIR / "cache")
    grid = grid.join(geographical_data)
    grid = grid.join(geography.nearest_major_city(grid, OUTPUT_DIR / "cache"))
    for column in ("known_decommissioning_dates", "model_variant_count", "matched_curve_turbines"):
        grid[column] = grid[column].fillna(0).astype(int)
    # These checks guard against dropped turbines, double counting and water/DEM mistakes.
    cover_columns = ["sea_pct", "tree_cover_pct", "cropland_pct", "built_area_pct",
                     "water_pct", "other_cover_pct", "unknown_cover_pct"]
    if (grid.cell_id.duplicated().any() or grid.turbine_count.sum() != len(turbines)
            or models.turbine_count.sum() != len(turbines)
            or not np.isclose(grid.capacity_mw.sum(), turbines.capacity_mw.sum())
            or not np.isclose(models.fleet_capacity_mw.sum(), turbines.capacity_mw.sum())
            or not np.allclose(grid[cover_columns].sum(axis=1), 100)
            or (grid.elevation_sample_count > grid.elevation_eligible_sample_count).any()
            or grid.loc[grid.sea_pct.eq(100), "land_elevation_mean_m"].notna().any()):
        raise ValueError("Output conservation or terrain coverage check failed.")
    grid.to_csv(OUTPUT_DIR / "German wind grid 10km.csv", index=False, encoding="utf-8-sig")
    turbines.to_csv(OUTPUT_DIR / "Wind turbines with grid.csv", index=False, encoding="utf-8-sig")
    unlocated.to_csv(OUTPUT_DIR / "Wind turbines without coordinates.csv", index=False, encoding="utf-8-sig")
    models.to_csv(OUTPUT_DIR / "Wind turbine models by grid.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "grid_crs": "EPSG:3035", "cell_side_m": CELL_SIZE_M,
        "sampling": geographical_data.attrs["sampling"],
        "geographical_sources": geographical_data.attrs["sources"],
        "land_cover_year": geography.LAND_COVER_YEAR,
        "elevation": "Mixed-vintage DEM; sea and classified water excluded; sampled range is not true extrema",
        "elevation_quality": "Deep negative samples rechecked at z10; unresolved deep negatives near the coarse coast excluded and flagged; inland mine heights retained",
        "roughness": "Land-cover proxy only; no measured aerodynamic roughness length",
        "states": STATES_URL,
        "bundesland": "Largest intersecting German land area; laender lists all intersections",
        "cities": geography.CITIES_URL,
        "city_coverage": geography.CITIES_LABEL,
        "raw_turbine_files": [str(path) for path in RAW_FILES],
        "weighted_averages": "Sum(attribute * MW) / sum(MW where attribute known); capacity coverage reported",
        "power_curves": str(CURVE_REGISTRY) if CURVE_REGISTRY.exists() else "No registry supplied",
        "curve_limit": "Published model references for reviewed variants, not verified installation operating modes",
        "decommissioning": "Only recorded MaStR dates; blanks do not imply a retirement date",
    }
    (OUTPUT_DIR / "Map data sources.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    create_map(states, grid, polygons, turbines, models, len(unlocated))
    print(f"Map and tables saved to {OUTPUT_DIR}")
    print(f"{len(grid):,} squares; {(grid.turbine_count > 0).sum():,} occupied; {len(turbines):,} mapped turbines.")
    print(f"{len(unlocated):,} unlocated units kept separately; {turbines.coordinate_review.sum()} coordinates to review.")
    print(f"{turbines.power_curve_status.eq('exact_variant_registry_match').sum():,} mapped units with sourced reference curves.")


if __name__ == "__main__":
    main()
