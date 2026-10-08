"""Sample land cover and ground heights on 100 fixed midpoints per 10 km cell.

Dependencies: numpy pandas Pillow pyshp pyproj shapely.
Cover percentages describe 1 km spaced samples, not exact native-resolution area.
Natural Earth is a 1:10 million cartographic ocean mask, not a 10 m dataset.
Terrain heights are sampled historical DEM estimates; sea bathymetry is excluded.
Sources: registry.opendata.aws/terrain-tiles; livingatlas.arcgis.com/landcover;
naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/.
"""

import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import shapefile
from PIL import Image
from pyproj import Transformer
from shapely import intersects_xy, make_valid, prepare
from shapely.geometry import Point, box, shape
from shapely.ops import transform, unary_union


OCEAN_URL = "https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_ocean.zip"
LAND_COVER_URL = "https://ic.imagery1.arcgis.com/arcgis/rest/services/Sentinel2_10m_LandCover/ImageServer/exportImage"
TERRAIN_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
LAND_COVER_YEAR = 2025
TERRAIN_ZOOM = 8
CELL_METRES = 10_000
TO_GEOGRAPHIC = Transformer.from_crs(3035, 4326, always_xy=True)
TO_GEOGRAPHY_GRID = Transformer.from_crs(4326, 3035, always_xy=True)


def _cached_geography_bytes(url, path, limit, budget, decoder):
    """Reuse bounded files; cap new network content at 10 MB across this call."""
    if path.exists():
        if path.stat().st_size > limit:
            raise ValueError(f"Oversized cached source: {path.name}")
        return decoder(path.read_bytes())
    with urlopen(Request(url, headers={"User-Agent": "German-wind-map/1.0"}), timeout=45) as response:
        content = response.read(min(limit, budget[0]) + 1)
    if len(content) > limit or len(content) > budget[0]:
        raise ValueError("Geography source exceeds bounded download budget.")
    budget[0] -= len(content)
    decoded = decoder(content)  # Validate the complete source before caching it.
    path.write_bytes(content)
    return decoded


def _ocean_geometry(cache_dir, budget):
    """Read the public global sea polygon without extracting archive members."""
    return _cached_geography_bytes(OCEAN_URL, cache_dir / "natural_earth_ocean_v5_1_1.zip", 4_000_000, budget, _decode_ocean)


def _decode_ocean(payload):
    with ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if sum(member.file_size for member in members) > 30_000_000:
            raise ValueError("Ocean archive expands beyond 30 MB.")
        names = {Path(member.filename).name: member.filename for member in members}
        shp = io.BytesIO(archive.read(names["ne_10m_ocean.shp"]))
        shx = io.BytesIO(archive.read(names["ne_10m_ocean.shx"]))
        with shapefile.Reader(shp=shp, shx=shx) as reader:
            ocean = make_valid(unary_union([shape(part.__geo_interface__) for part in reader.iterShapes()]))
    prepare(ocean)
    return ocean


def _land_cover_raster(grid, cache_dir, budget):
    """Request one lossless, categorical 1 km raster aligned to the metric grid."""
    x0, y0 = grid[["easting_m", "northing_m"]].min().to_numpy(dtype=float)
    x1, y1 = grid[["easting_m", "northing_m"]].max().to_numpy(dtype=float) + CELL_METRES
    width, height = int(round((x1 - x0) / 1000)), int(round((y1 - y0) / 1000))
    if not 1 <= width <= 2000 or not 1 <= height <= 2000 or width * height > 2_000_000:
        raise ValueError("Grid extent exceeds the bounded Germany land-cover export.")
    parameters = {
        "f": "image", "bbox": f"{x0},{y0},{x1},{y1}", "bboxSR": 3035, "imageSR": 3035,
        "size": f"{width},{height}", "adjustAspectRatio": "false", "format": "tiff",
        "pixelType": "U8", "noData": 0, "compression": "LZ77",
        "interpolation": "RSP_NearestNeighbor", "renderingRule": json.dumps({"rasterFunction": "None"}),
        "mosaicRule": json.dumps({"where": f"Year = {LAND_COVER_YEAR}"}),
    }
    url = LAND_COVER_URL + "?" + urlencode(parameters)
    key = hashlib.sha256(url.encode()).hexdigest()[:16]

    def decode(payload):
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "TIFF" or image.mode != "L" or image.size != (width, height):
                raise ValueError("Expected a single-band categorical land-cover TIFF.")
            if image.tag_v2.get(259) not in (1, 5, 8, 32946):
                raise ValueError("Land-cover TIFF must use lossless compression; JPEG changes class values.")
            raster = np.asarray(image).copy()
            scale, tie, keys = image.tag_v2[33550], image.tag_v2[33922], image.tag_v2[34735]
        if not np.isin(raster, [0, 1, 2, 4, 5, 7, 8, 9, 10, 11]).all():
            raise ValueError("Unexpected land-cover class codes.")
        if not np.allclose([scale[0], scale[1], tie[3], tie[4]], [1000, 1000, x0, y1], rtol=0, atol=0.01):
            raise ValueError("Land-cover raster is not aligned to the requested 1 km grid.")
        if not any(tuple(keys[position:position + 4]) == (3072, 0, 1, 3035) for position in range(4, len(keys), 4)):
            raise ValueError("Expected EPSG:3035 land-cover raster coordinates.")
        return raster

    raster = _cached_geography_bytes(url, cache_dir / f"landcover_{LAND_COVER_YEAR}_{key}.tif", 3_000_000, budget, decode)
    return raster, x0, y1, url


def _sample_terrain(longitude, latitude, valid, cache_dir, budget, zoom=TERRAIN_ZOOM):
    """Decode only the required z8 PNG tiles, with ocean/water samples excluded."""
    z = zoom
    count = 2 ** z
    pixel_x = (longitude + 180) / 360 * count * 256
    radians = np.deg2rad(latitude)
    pixel_y = (1 - np.arcsinh(np.tan(radians)) / np.pi) / 2 * count * 256
    tile_x, tile_y = np.floor(pixel_x / 256).astype(int), np.floor(pixel_y / 256).astype(int)
    tiles = sorted(set(zip(tile_x[valid], tile_y[valid])))
    if len(tiles) > 120:
        raise ValueError("Terrain request exceeds 120 small tiles.")
    heights = np.full(longitude.shape, np.nan)

    def decode(payload):
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "PNG" or image.size != (256, 256) or image.mode != "RGB":
                raise ValueError("Expected a 256 pixel RGB Terrarium PNG.")
            return np.asarray(image).astype(float)

    for x, y in tiles:
        rgb = _cached_geography_bytes(
            TERRAIN_URL.format(z=z, x=x, y=y), cache_dir / f"terrain_{z}_{x}_{y}.png", 250_000, budget, decode
        )
        selected = valid & (tile_x == x) & (tile_y == y)
        columns = np.floor(pixel_x[selected]).astype(int) % 256
        rows = np.floor(pixel_y[selected]).astype(int) % 256
        colors = rgb[rows, columns]
        values = colors[:, 0] * 256 + colors[:, 1] + colors[:, 2] / 256 - 32768
        values[values == -32768] = np.nan  # Missing DEM sentinel, never a real elevation.
        heights[selected] = values
    return heights


def _refine_land_heights(heights, eligible, longitude, latitude, east, north, ocean, cache_dir, budget):
    """Check deep negative values at z10; retain inland pits, flag coastal ambiguity.

    Negative heights alone never identify sea. A conservative review flags only
    samples still below -20 m within 20 km of the cartographic marine-water mask.
    Inland excavations such as Hambach can legitimately lie far below sea level.
    """
    refined = eligible & (heights < -20)
    review = np.zeros(heights.shape, dtype=bool)
    if refined.any():
        higher_resolution = _sample_terrain(longitude, latitude, refined, cache_dir, budget, zoom=10)
        heights[refined] = higher_resolution[refined]
        positions = np.flatnonzero(eligible & (heights < -20))
        if len(positions):
            lon, lat = longitude[positions], latitude[positions]
            region = box(lon.min() - 1, lat.min() - 1, lon.max() + 1, lat.max() + 1)
            marine = transform(TO_GEOGRAPHY_GRID.transform, ocean.intersection(region))
            review[positions] = [marine.distance(Point(east[p], north[p])) < 20_000 for p in positions]
            heights[review] = np.nan
    return heights, refined.reshape(-1, 100).sum(axis=1), review.reshape(-1, 100).sum(axis=1)


def sample_geography(grid, cache_dir):
    """Return same-index sampled geography fields for fixed EPSG:3035 10 km cells.

    Sea is determined independently from fleet type and country boundaries.
    Terrain statistics omit sea and classified non-ocean water, retain valid negative
    land heights, and remain unknown for cells without usable land DEM samples.
    Land cover is a proxy for surface characteristics, not aerodynamic roughness z0.
    """
    coordinates = grid[["easting_m", "northing_m"]].to_numpy(dtype=float)
    if not len(coordinates) or not np.isfinite(coordinates).all() or not np.allclose(coordinates % CELL_METRES, 0):
        raise ValueError("Expected nonempty, aligned 10 km EPSG:3035 cell coordinates.")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    budget = [10_000_000]
    ocean = _ocean_geometry(cache_dir, budget)
    raster, x0, y_top, source_url = _land_cover_raster(grid, cache_dir, budget)
    east_offsets, north_offsets = np.meshgrid(np.arange(500, CELL_METRES, 1000), np.arange(500, CELL_METRES, 1000))
    east = (coordinates[:, 0, None] + east_offsets.ravel()).ravel()
    north = (coordinates[:, 1, None] + north_offsets.ravel()).ravel()
    longitude, latitude = TO_GEOGRAPHIC.transform(east, north)
    sea = intersects_xy(ocean, longitude, latitude)
    classes = raster[np.floor((y_top - north) / 1000).astype(int), np.floor((east - x0) / 1000).astype(int)]
    eligible = ~sea & (classes != 1)
    heights = _sample_terrain(longitude, latitude, eligible, cache_dir, budget)
    heights, refined_count, review_count = _refine_land_heights(
        heights, eligible, longitude, latitude, east, north, ocean, cache_dir, budget
    )
    heights = heights.reshape(-1, 100)
    sea, classes = sea.reshape(-1, 100), classes.reshape(-1, 100)
    output = pd.DataFrame(index=grid.index)
    masks = {
        "sea": sea, "tree_cover": ~sea & (classes == 2), "cropland": ~sea & (classes == 5),
        "built_area": ~sea & (classes == 7), "water": ~sea & (classes == 1),
        "other_cover": ~sea & np.isin(classes, [4, 8, 9, 11]),
        "unknown_cover": ~sea & np.isin(classes, [0, 10]),
    }
    for name, mask in masks.items():
        output[f"{name}_pct"] = mask.mean(axis=1) * 100
    names = ["sea", "trees", "cropland", "built areas", "non-ocean water", "other cover", "unknown"]
    shares = np.column_stack([mask.mean(axis=1) for mask in masks.values()])
    winners = shares.argmax(axis=1)
    dominant = np.asarray(names)[winners].astype(object)
    dominant[(shares == shares.max(axis=1, keepdims=True)).sum(axis=1) > 1] = "mixed (tie)"
    output["land_cover_dominant"] = dominant
    output["terrain_classification"] = np.where(output.sea_pct.eq(100), "sea", np.where(output.sea_pct.eq(0), "land", "coastal"))
    output["roughness_proxy"] = [
        f"Land-cover proxy: {cover}; aerodynamic roughness unknown" for cover in dominant
    ]
    count = np.isfinite(heights).sum(axis=1)
    output["elevation_sample_count"] = count
    output["elevation_eligible_sample_count"] = eligible.reshape(-1, 100).sum(axis=1)
    output["elevation_coverage_pct"] = count / output.elevation_eligible_sample_count.replace(0, np.nan) * 100
    output["elevation_refined_sample_count"] = refined_count
    output["elevation_review_sample_count"] = review_count
    statistics = []
    for values in heights:
        values = values[np.isfinite(values)]
        statistics.append([values.mean(), values.min(), values.max(), np.ptp(values), values.std(ddof=0)] if len(values) else [np.nan] * 5)
    for position, name in enumerate(["mean", "min", "max", "range", "std"]):
        output[f"land_elevation_{name}_m"] = np.asarray(statistics)[:, position]
    output["land_cover_sample_count"] = 100
    output["land_cover_year"] = LAND_COVER_YEAR
    output["land_cover_source"] = "Esri / Impact Observatory / Microsoft Sentinel-2"
    output["elevation_source"] = "Mapzen Terrain Tiles / AWS, z8 with deep negative points checked at z10"
    output["elevation_source_year"] = "Mixed DEM vintages; dataset v1.1 released 2017"
    output.attrs["sources"] = {"land_cover": source_url, "ocean_mask": OCEAN_URL, "elevation": TERRAIN_URL}
    output.attrs["sampling"] = "100 metric midpoints per cell, spaced 1 km; sampled statistics, not exact area/extrema"
    output.attrs["elevation_review_policy"] = (
        "Refine eligible DEM samples below -20 m at z10; exclude still-deep samples within 20 km of the "
        "cartographic marine mask as unresolved source ambiguity. Retain inland excavated ground."
    )
    return output


# Nearby city labels (global GeoNames points).
"""Nearest major-city labels for grid-cell centres, using a bounded GeoNames cache.

Install: pip install numpy pandas scipy pyproj
Source: https://download.geonames.org/export/dump/cities15000.zip
The global cities15000 gazetteer contains population > 15,000 or capitals.
Labels identify nearby gazetteer points; they do not assign municipalities.
GeoNames data: CC BY 4.0, https://www.geonames.org/about.html
"""

from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.spatial import cKDTree


CITIES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
CITIES_LABEL = "Nearest city in GeoNames cities15000 (population >15,000 or capitals)"
CITIES_LICENSE = "GeoNames, CC BY 4.0"
CITIES_SOURCE_DOC = "https://download.geonames.org/export/dump/readme.txt"
CITIES_COMPRESSED_LIMIT = 10 * 1024 * 1024
CITIES_EXPANDED_LIMIT = 64 * 1024 * 1024
CITIES_COLUMNS = [
    "geonameid", "name", "asciiname", "alternatenames", "latitude", "longitude",
    "feature_class", "feature_code", "country_code", "cc2", "admin1_code", "admin2_code",
    "admin3_code", "admin4_code", "population", "elevation", "dem", "timezone", "modification_date",
]


def _parse_major_cities(content):
    """Validate one small ZIP without extracting archive paths to the filesystem."""
    if len(content) > CITIES_COMPRESSED_LIMIT:
        raise ValueError("GeoNames archive exceeds the 10 MiB download limit.")
    try:
        with ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()
            names = [member.filename for member in members]
            if (names.count("cities15000.txt") != 1 or len(names) != len(set(names))
                    or set(names) - {"cities15000.txt", "readme.txt"}):
                raise ValueError("Unexpected GeoNames archive members.")
            if (sum(member.file_size for member in members) > CITIES_EXPANDED_LIMIT
                    or any(member.flag_bits & 1 for member in members)):
                raise ValueError("GeoNames archive is encrypted or exceeds the 64 MiB expanded limit.")
            with archive.open("cities15000.txt") as city_file:
                data = city_file.read(CITIES_EXPANDED_LIMIT + 1)
            if len(data) > CITIES_EXPANDED_LIMIT:
                raise ValueError("GeoNames text exceeds the 64 MiB expanded limit.")
    except BadZipFile as exc:
        raise ValueError("Invalid GeoNames ZIP response or cache.") from exc

    cities = pd.read_csv(
        BytesIO(data), sep="\t", header=None, encoding="utf-8", keep_default_na=False,
        dtype=str, on_bad_lines="error",
    )
    if cities.shape[1] != len(CITIES_COLUMNS) or cities.empty:
        raise ValueError("Expected nonempty GeoNames data with 19 tab-separated columns.")
    cities.columns = CITIES_COLUMNS
    for column in ("latitude", "longitude", "population"):
        cities[column] = pd.to_numeric(cities[column], errors="raise")
    valid = (
        cities.latitude.between(-90, 90) & cities.longitude.between(-180, 180)
        & np.isfinite(cities.latitude) & np.isfinite(cities.longitude)
        & cities.population.ge(0) & np.isfinite(cities.population)
        & cities.feature_class.eq("P") & cities.name.str.strip().ne("")
        & cities.country_code.str.fullmatch(r"[A-Z]{2}")
    )
    if not valid.all() or cities.geonameid.duplicated().any():
        raise ValueError("GeoNames contains invalid or duplicate city records.")
    return cities[["geonameid", "name", "country_code", "latitude", "longitude", "population"]]


def _load_major_cities(cache_dir):
    """Download once, validate before caching, and reject oversized local caches."""
    cache_dir = Path(cache_dir)
    cache = cache_dir / "cities15000.zip"
    if cache.exists():
        with cache.open("rb") as cached_file:
            content = cached_file.read(CITIES_COMPRESSED_LIMIT + 1)
        return _parse_major_cities(content)

    request = Request(CITIES_URL, headers={"User-Agent": "German-wind-map/1.0"})
    with urlopen(request, timeout=60) as response:
        size = response.headers.get("Content-Length")
        if size is not None and int(size) > CITIES_COMPRESSED_LIMIT:
            raise ValueError("GeoNames archive exceeds the 10 MiB download limit.")
        content = response.read(CITIES_COMPRESSED_LIMIT + 1)
    cities = _parse_major_cities(content)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary_cache = cache.with_suffix(".zip.part")
    temporary_cache.write_bytes(content)
    temporary_cache.replace(cache)
    return cities


def _unit_sphere(latitude, longitude):
    """Represent WGS84 latitude/longitude as 3-D points for a fast shortlist."""
    latitude = np.deg2rad(np.asarray(latitude, dtype=float))
    longitude = np.deg2rad(np.asarray(longitude, dtype=float))
    return np.column_stack((
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    ))


def nearest_major_city(grid, cache_dir):
    """Return same-index city labels and WGS84 geodesic distance from each centre.

    Input columns: center_latitude and center_longitude, in decimal degrees.
    Output columns: nearest_city, nearest_city_country, nearest_city_distance_km.
    All countries remain eligible, including coastal cities near offshore cells.
    A unit-sphere KD-tree finds three candidates; Geod selects the shortest of
    their ellipsoidal distances. City names refer to points in cities15000 only.
    """
    result_columns = ["nearest_city", "nearest_city_country", "nearest_city_distance_km"]
    latitude = pd.to_numeric(grid["center_latitude"], errors="raise").to_numpy(dtype=float)
    longitude = pd.to_numeric(grid["center_longitude"], errors="raise").to_numpy(dtype=float)
    if not (np.isfinite(latitude).all() and np.isfinite(longitude).all()
            and np.all(np.abs(latitude) <= 90) and np.all(np.abs(longitude) <= 180)):
        raise ValueError("Grid centres must have finite, valid WGS84 coordinates.")
    if grid.empty:
        return pd.DataFrame(index=grid.index, columns=result_columns)

    cities = _load_major_cities(cache_dir)
    tree = cKDTree(_unit_sphere(cities.latitude, cities.longitude))
    candidate_count = min(3, len(cities))
    _, candidates = tree.query(_unit_sphere(latitude, longitude), k=candidate_count)
    candidates = np.asarray(candidates).reshape(len(grid), candidate_count)
    city_longitude = cities.longitude.to_numpy(dtype=float)
    city_latitude = cities.latitude.to_numpy(dtype=float)
    _, _, distances_m = Geod(ellps="WGS84").inv(
        np.repeat(longitude, candidate_count), np.repeat(latitude, candidate_count),
        city_longitude[candidates.ravel()], city_latitude[candidates.ravel()],
    )
    distances_m = np.asarray(distances_m).reshape(len(grid), candidate_count)
    choice = np.argmin(distances_m, axis=1)
    chosen_cities = candidates[np.arange(len(grid)), choice]
    return pd.DataFrame({
        "nearest_city": cities.name.to_numpy()[chosen_cities],
        "nearest_city_country": cities.country_code.to_numpy()[chosen_cities],
        "nearest_city_distance_km": distances_m[np.arange(len(grid)), choice] / 1000,
    }, index=grid.index)
