"""Inventory German turbine models, match reference curves, and rank coverage gaps.

Requires: pip install pandas numpy
Run after 01_prepare_wind_turbines.py; keep 06_match_power_curves.py beside this file.
Outputs and small cached source snapshots go to Downloads/German wind power curves.
This step audits model/curve coverage. It does not fetch weather or predict generation.
"""

import ast
import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
matching = import_module("06_match_power_curves")
INPUT_FILE = Path.home() / "Downloads" / "German wind turbines cleaned.csv"
OUTPUT_DIR = Path.home() / "Downloads" / "German wind power curves"
OEP_URL = "https://openenergyplatform.org/api/v0/tables/wind_turbine_library/rows/"
OEP_META_URL = "https://openenergyplatform.org/api/v0/tables/wind_turbine_library/meta/"
SAM_COMMIT = "6784bdf1235354c1909e4ead8a5e5b9ad83728a9"
SAM_URL = (f"https://raw.githubusercontent.com/NatLabRockies/SAM/{SAM_COMMIT}"
           "/deploy/libraries/Wind%20Turbines.csv")


def read_source(url, filename, parser):
    """Download a bounded snapshot once, validate it, then cache its exact bytes."""
    cache = OUTPUT_DIR / "cache" / filename
    if cache.exists():
        content = cache.read_bytes()
    else:
        with urlopen(Request(url, headers={"User-Agent": "German-wind-curve-inventory/1.0"}), timeout=45) as response:
            content = response.read(2_000_001)
    if len(content) > 2_000_000:
        raise ValueError(f"Unexpectedly large catalogue source: {filename}")
    receipt = cache.with_suffix(cache.suffix + ".source.json")
    if cache.exists() and receipt.exists():
        recorded = json.loads(receipt.read_text(encoding="utf-8"))
        if recorded["url"] != url or recorded["sha256"] != hashlib.sha256(content).hexdigest():
            raise ValueError(f"Cached source or its provenance changed: {filename}")
    parsed = parser(content)  # A failed response must never become a valid cache.
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(content)
        receipt.write_text(json.dumps({
            "url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(content).hexdigest(),
        }, indent=2), encoding="utf-8")
    return parsed


def numbers(value):
    """Parse literal arrays safely; never execute strings downloaded from a database."""
    if value is None or value == "":
        return []
    result = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(result, (list, tuple)):
        raise ValueError("Expected a numerical array")
    return result


def curve_record(identifier, speeds, power_kw, metadata, curves):
    """Validate curve coordinates, retaining measured negatives and above-rated peaks."""
    speeds, power = np.asarray(speeds, dtype=float), np.asarray(power_kw, dtype=float)
    valid = (speeds.ndim == power.ndim == 1 and len(speeds) >= 2 and len(speeds) == len(power)
             and np.isfinite(speeds).all() and np.isfinite(power).all()
             and (speeds >= 0).all() and (np.diff(speeds) > 0).all())
    metadata.update({
        "catalogue_id": identifier, "curve_valid": bool(valid),
        "point_count": len(speeds),
        "speed_support_min_ms": speeds.min() if valid else np.nan,
        "speed_support_max_ms": speeds.max() if valid else np.nan,
        "max_curve_power_mw": power.max() / 1000 if valid else np.nan,
        "has_negative_power_points": bool((power < 0).any()),
        "curve_signature": hashlib.sha256(json.dumps([speeds.tolist(), (power * 1000).tolist()]).encode()).hexdigest() if valid else None,
    })
    if valid:
        curves.extend({"catalogue_id": identifier, "wind_speed_ms": speed, "power_w": kw * 1000}
                      for speed, kw in zip(speeds, power))
    return metadata


def parse_sam(content):
    rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    if rows[0] != ["Name", "kW Rating", "Rotor Diameter", "IEC Wind Speed Class", "Wind Speed Array", "Power Curve Array"]:
        raise ValueError("Unexpected SAM catalogue headings")
    records = []
    for row in rows[1:]:
        if not row or row[0] in {"Units", "[0]"}:
            continue
        # One source name contains an unquoted comma; its final five fields are fixed.
        if len(row) > 6:
            row = [",".join(row[:-5]), *row[-5:]]
        if len(row) != 6:
            raise ValueError("Unexpected SAM row width")
        records.append(row)
    return records


def load_catalogues():
    """Current windpowerlib/OEP data plus the broader, pinned SAM reference library."""
    rows = read_source(OEP_URL, "oep_rows.json", lambda payload: json.loads(payload))
    read_source(OEP_META_URL, "oep_metadata.json", lambda payload: json.loads(payload))
    sam = read_source(SAM_URL, "sam_wind_turbines.csv", parse_sam)
    read_source(SAM_URL.split("/deploy/")[0] + "/LICENSE", "SAM_LICENSE.txt", lambda payload: payload.decode("utf-8"))
    catalogue, curves = [], []
    for row in rows:
        issue = matching.catalogue_identity_issue(row["turbine_type"], float(row["nominal_power"]))
        metadata = {
            "database": "windpowerlib/OEP", "manufacturer": row["manufacturer"],
            "model_name": row.get("name"), "turbine_type": row["turbine_type"],
            "rated_capacity_mw": float(row["nominal_power"]) / 1000,
            "rotor_diameter_m": float(row["rotor_diameter"]),
            "source": row.get("source") or "", "source_verified": False,
            "evidence_label": "database_reference_origin_not_independently_reviewed",
            "curve_provenance_kind": "catalogue_reference", "commercial_fleet_match_eligible": row["manufacturer"] != "IEA" and not bool(issue),
            "identity_issue": issue,
            "specifications_calculated": row.get("calculated"),
            "manufacturer_certified": False, "installed_mode_verified": False,
            "documentation_url": "https://openenergyplatform.org/database/tables/wind_turbine_library",
        }
        try:
            speeds, power = numbers(row.get("power_curve_wind_speeds")), numbers(row.get("power_curve_values"))
            record = curve_record("OEP:" + str(row["id"]), speeds, power, metadata, curves)
        except (SyntaxError, ValueError, TypeError) as error:
            metadata["curve_parse_error"] = type(error).__name__ + ": malformed source array"
            record = curve_record("OEP:" + str(row["id"]), [], [], metadata, curves)
        catalogue.append(record)
    for position, row in enumerate(sam, start=1):
        name, kw, rotor, iec, speeds, power = row
        issue = matching.sam_identity_issue(name, float(kw))
        metadata = {
            "database": "SAM", "manufacturer": matching.sam_manufacturer(name),
            "model_name": matching.sam_model_name(name), "turbine_type": name,
            "rated_capacity_mw": float(kw) / 1000, "rotor_diameter_m": float(rotor),
            "source": SAM_URL, "source_verified": False,
            "evidence_label": "SAM_library_reference_origin_not_independently_reviewed",
            "curve_provenance_kind": "catalogue_modelled_reference", "commercial_fleet_match_eligible": bool(matching.sam_manufacturer(name)) and not bool(issue),
            "identity_issue": issue,
            "specifications_calculated": None,
            "manufacturer_certified": False, "installed_mode_verified": False,
            "documentation_url": "https://samrepo.nlr.gov/help/wind_turbine.html",
        }
        catalogue.append(curve_record(f"SAM:{position:03d}", [float(value) for value in speeds.split("|")],
                                      [float(value) for value in power.split("|")], metadata, curves))
    load_reviewed_sources(catalogue, curves)
    return pd.DataFrame(catalogue), pd.DataFrame(curves)


def load_reviewed_sources(catalogue, curves):
    """Optional documented NLR sources; preserve the reviewed variant and byte hash."""
    manifest_path = OUTPUT_DIR / "Reviewed curve sources.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    read_source(manifest["repository_license_url"], "NLR_turbine_models_LICENSE.txt", lambda payload: payload.decode("utf-8"))
    prefix = ("https://raw.githubusercontent.com/NatLabRockies/turbine-models/"
              + manifest["repository_commit"] + "/turbine_models/data/")
    for entry in manifest["curves"]:
        if not entry["data_url"].startswith(prefix):
            raise ValueError("Reviewed curve URL differs from its pinned archive")

        def parse_reviewed(payload):
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"Reviewed source hash changed: {entry['curve_id']}")
            data = pd.read_csv(io.BytesIO(payload))
            return data[[entry["wind_speed_column"], entry["power_column"]]]

        data = read_source(entry["data_url"], entry["curve_id"] + ".csv", parse_reviewed)
        # The archive source explicitly describes V82 MK II; generic V82 stays a candidate.
        model = entry["model"] + (" MK II" if "mkii" in entry["curve_id"] else "")
        metadata = {
            "database": "NLR documented sources", "manufacturer": entry["manufacturer"],
            "model_name": model, "turbine_type": model,
            "rated_capacity_mw": entry["nominal_power_mw"], "rotor_diameter_m": entry["rotor_diameter_m"],
            "source": entry["original_reference"], "source_verified": True,
            "evidence_label": entry["source_verification"],
            "curve_provenance_kind": entry["source_provenance_kind"],
            "commercial_fleet_match_eligible": entry["commercial_fleet_match_eligible"],
            "manufacturer_certified": entry["manufacturer_certified"],
            "installed_mode_verified": entry["installed_mode_verified"],
            "documentation_url": entry["documentation_url"], "notes": entry["notes"],
        }
        catalogue.append(curve_record("NLR:" + entry["curve_id"], data.iloc[:, 0], data.iloc[:, 1], metadata, curves))


def aggregate_reports(turbines, matches):
    """Aggregate actual matched MW, retaining partial models and unknown identifiers."""
    variants = matches.copy()
    available = variants.match_status.eq("named_reference_match")
    documented = available & variants.source_verified.eq(True)
    oep = variants.get("oep_match_status", variants.match_status).eq("named_reference_match")
    for label, mask in (("matched", available), ("source_verified", documented), ("oep", oep)):
        variants[label + "_turbines"] = variants.turbines.where(mask, 0)
        variants[label + "_capacity_mw"] = variants.fleet_capacity_mw.where(mask, 0)
    variants["review_turbines"] = variants.turbines.where(~available & variants.candidate_count.gt(0), 0)
    aggregation = {
        "turbines": ("turbines", "sum"), "capacity_mw": ("fleet_capacity_mw", "sum"),
        "hardware_variants": ("variant_key", "size"), "unlocated_turbines": ("unlocated_turbines", "sum"),
        "review_turbines": ("review_turbines", "sum"),
    }
    for label in ("matched", "source_verified", "oep"):
        for suffix in ("turbines", "capacity_mw"):
            column = label + "_" + suffix
            aggregation[column] = (column, "sum")
    models = variants.groupby(["manufacturer", "model"], dropna=False, sort=False).agg(**aggregation).reset_index()
    total = turbines.capacity_mw.sum()
    models["capacity_share_pct"] = 100 * models.capacity_mw / total
    models["matched_capacity_pct"] = 100 * models.matched_capacity_mw / models.capacity_mw
    models["missing_turbines"] = models.turbines - models.matched_turbines
    models["missing_capacity_mw"] = (models.capacity_mw - models.matched_capacity_mw).clip(lower=0)
    models["missing_share_of_fleet_pct"] = 100 * models.missing_capacity_mw / total
    models["unverified_capacity_mw"] = (models.capacity_mw - models.source_verified_capacity_mw).clip(lower=0)
    models["unverified_share_of_fleet_pct"] = 100 * models.unverified_capacity_mw / total
    models["coverage"] = np.select(
        [models.matched_turbines.eq(0), models.missing_turbines.eq(0)], ["missing", "full"], default="partial")
    models = models.sort_values("capacity_mw", ascending=False).reset_index(drop=True)
    missing = models.loc[models.missing_turbines.gt(0)].sort_values("missing_capacity_mw", ascending=False).copy()
    missing.insert(0, "priority_rank", range(1, len(missing) + 1))
    unverified = models.loc[models.unverified_capacity_mw.gt(1e-9)].sort_values("unverified_capacity_mw", ascending=False).copy()
    unverified.insert(0, "priority_rank", range(1, len(unverified) + 1))

    individual = turbines.copy()
    individual["variant_key"] = [matching.variant_key(*row) for row in turbines[
        ["manufacturer", "model", "capacity_mw", "rotor_diameter_m"]].itertuples(index=False, name=None)]
    added = [column for column in matches if column not in matching.variant_inventory(turbines).columns]
    individual = individual.merge(matches[["variant_key", *added]], on="variant_key", validate="many_to_one")
    if len(individual) != len(turbines) or models.turbines.sum() != len(turbines):
        raise AssertionError("Turbine counts changed during aggregation")
    if not np.isclose(models.capacity_mw.sum(), total, rtol=0, atol=1e-6):
        raise AssertionError("Installed MW changed during aggregation")
    return models, missing, unverified, individual


def write_report(turbines, catalogue, curves, models, missing, matches):
    """Explain availability, source verification and the denominator in plain words."""
    total, count = turbines.capacity_mw.sum(), len(turbines)
    matched_mw, documented_mw = models.matched_capacity_mw.sum(), models.source_verified_capacity_mw.sum()
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "input_file": str(INPUT_FILE),
        "input_sha256": hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
        "turbines": count, "installed_capacity_mw": total, "manufacturer_model_combinations": len(models),
        "hardware_variants": len(matches), "matched_turbines": int(models.matched_turbines.sum()),
        "matched_capacity_mw": matched_mw, "matched_capacity_share_pct": 100 * matched_mw / total,
        "oep_matched_capacity_mw": models.oep_capacity_mw.sum(),
        "source_verified_turbines": int(models.source_verified_turbines.sum()),
        "source_verified_capacity_mw": documented_mw, "manufacturer_certified_turbines": 0,
        "installed_mode_verified_turbines": 0,
        "unmatched_capacity_mw": models.missing_capacity_mw.sum(),
        "capacity_tolerance_mw": 1e-6, "rotor_tolerance_m": .5,
    }
    (OUTPUT_DIR / "Coverage summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = ["| Rank | Manufacturer | Model | Missing MW | Share of fleet |", "|---:|---|---|---:|---:|"]
    for row in missing.head(20).itertuples(index=False):
        manufacturer = str(row.manufacturer) if pd.notna(row.manufacturer) else "Unknown manufacturer"
        model = str(row.model) if pd.notna(row.model) else "Unknown model"
        table.append(f"| {row.priority_rank} | {manufacturer.replace('|', '/')} | {model.replace('|', '/')} | "
                     f"{row.missing_capacity_mw:,.3f} | {row.missing_share_of_fleet_pct:.3f}% |")
    source_counts = catalogue.groupby("database").agg(records=("catalogue_id", "size"), valid_curves=("curve_valid", "sum"))
    library_counts = "\n".join(f"- {name}: {int(row.records)} records, {int(row.valid_curves)} numerical curves."
                               for name, row in source_counts.iterrows())
    report = f"""# German wind turbine power-curve coverage

The supplied MaStR files contain {count:,} units, {total:,.3f} MW and {len(models):,} raw manufacturer/model combinations.
Every supplied unit is retained, including unknown model/manufacturer labels and missing GPS coordinates.
Capacity shares use all {total:,.3f} MW in these files, rather than an external estimate of Germany's fleet.

Named catalogue references match {int(models.matched_turbines.sum()):,} units and {matched_mw:,.3f} MW ({100 * matched_mw / total:.2f}%).
Windpowerlib/OEP alone matches {int(models.oep_turbines.sum()):,} units and {models.oep_capacity_mw.sum():,.3f} MW.
The reviewed NLR archive documents curve origins for {int(models.source_verified_turbines.sum()):,} matched units ({documented_mw:,.3f} MW).
No manufacturer certification or installation-specific operating mode has been verified by this audit.

## What a match means

`named_reference_match` means recorded manufacturer/model identity and compatible nameplate MW/rotor diameter.
It establishes availability of a reference curve, with installation-specific controller, curtailment mode, air density and condition still requiring review.
`source_verified` additionally means the pinned archive documentation identifies the curve's origin and its numerical file passed byte/unit/structure checks.
This is a source review, not a certified performance guarantee. OEP/SAM catalogue entries remain reference sources unless separately reviewed.
OEP's `calculated` flag describes row specifications; it cannot prove that a particular curve was measured or manufacturer verified.

## Matching rules

- Preserve the raw manufacturer/model combinations in the inventory. Explicit corporate spelling aliases apply only during matching.
- Normalize typography and explicit rated-power annotations. Require nameplate power within 1 W and rotor diameter within 0.5 m; report every delta and nominal rotor rounding.
- Preserve variants such as E2/E4, EP, GS, DD and MK II. Hardware-only candidates and conflicting curves require review and do not count as available matches.
- Prefer documented NLR sources, then OEP, then SAM among unambiguous named references. Retain alternative IDs; never average curves.
- Reject SAM name/rating conflicts and research/reference machines from commercial fleet matching. Invalid numerical curves remain in the catalogue for audit.
- Store wind speeds in m/s and output power in W. Preserve measured negative net output and above-nameplate values. Keep the source's available speed range; no tails or interpolation are invented.

## Files

- `Model inventory.csv`: one row per raw manufacturer/model, including full/partial/missing coverage.
- `Model variants and curve matches.csv`: separate nameplate/rotor variants, selected references, candidates and evidence.
- `Turbine curve matches.csv`: all original turbines joined to their variant's matching result.
- `Missing curves ranked.csv`: ordered by unmatched MW, with share of the entire supplied fleet. For a partially covered model, only its unmatched variants contribute to the ranking.
- `Unverified sources ranked.csv`: remaining MW lacking reviewed curve-origin documentation, including catalogue matches.
- `Catalogue conflicts requiring review.csv`: explicit conflicts between a source name's rating and its nominal-capacity column. Excluded candidate IDs also appear in the variant matching table where name and hardware otherwise match.
- `Power curve catalogue.csv` and `Power curve points.csv`: all source records and valid numerical curves, joined by catalogue ID. Catalogue presence does not imply a fleet match.
- `cache/`: exact source snapshots and URL/retrieval-time/SHA-256 receipts. Delete this folder deliberately to refresh the live OEP snapshot.
- `Reviewed curve sources.json`: optional reviewed archive manifest, separate from the code folder.

## Sources and attribution

{library_counts}

- [Windpowerlib](https://github.com/wind-python/windpowerlib) uses the [Open Energy Platform wind turbine library]({OEP_URL}); this script reads its current API directly. OEP data: ODbL-1.0, © Reiner Lemoine Institut. [Metadata]({OEP_META_URL}).
- [NLR SAM library]({SAM_URL}), pinned to commit `{SAM_COMMIT}`, BSD-3-Clause. [SAM documentation](https://samrepo.nlr.gov/help/wind_turbine.html) and [technical manual](https://www.nrel.gov/docs/fy14osti/60570.pdf). These library references are not automatically manufacturer test curves.
- [NLR documented turbine archive](https://natlabrockies.github.io/turbine-models/index.html), BSD-3-Clause. Individual documented sources, byte hashes, variants and provenance are recorded in `Reviewed curve sources.json`. DOE's nonstandard GE research turbine is excluded from commercial matching.

## Largest reference-curve gaps

{chr(10).join(table)}
"""
    (OUTPUT_DIR / "Power curve coverage report.md").write_text(report, encoding="utf-8")
    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    turbines = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    if turbines.mastr_id.isna().any() or turbines.mastr_id.duplicated().any():
        raise ValueError("Expected one unique MaStR ID per turbine")
    if not np.isfinite(turbines.capacity_mw).all() or (turbines.capacity_mw <= 0).any():
        raise ValueError("Installed capacity weights must be positive finite MW")
    catalogue, curves = load_catalogues()
    variants = matching.variant_inventory(turbines)
    matches = matching.match_variants(variants, catalogue)
    baseline = matching.match_variants(variants, catalogue.loc[catalogue.database.eq("windpowerlib/OEP")])
    matches = matches.merge(baseline[["variant_key", "match_status", "selected_catalogue_id"]].rename(columns={
        "match_status": "oep_match_status", "selected_catalogue_id": "oep_catalogue_id"}), on="variant_key", validate="one_to_one")
    models, missing, unverified, individual = aggregate_reports(turbines, matches)
    outputs = {
        "Power curve catalogue.csv": catalogue, "Power curve points.csv": curves,
        "Model inventory.csv": models, "Model variants and curve matches.csv": matches,
        "Missing curves ranked.csv": missing, "Unverified sources ranked.csv": unverified,
        "Turbine curve matches.csv": individual,
        "Catalogue conflicts requiring review.csv": catalogue.loc[catalogue.get("identity_issue", pd.Series("", index=catalogue.index)).fillna("").ne("")],
    }
    for filename, data in outputs.items():
        data.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")
    summary = write_report(turbines, catalogue, curves, models, missing, matches)
    print(f"{summary['turbines']:,} turbines; {len(models):,} manufacturer/model combinations; "
          f"{summary['installed_capacity_mw']:,.3f} MW")
    print(f"Named references: {summary['matched_turbines']:,} turbines, "
          f"{summary['matched_capacity_share_pct']:.2f}% of supplied capacity")
    print(f"Documented curve origins: {summary['source_verified_turbines']:,} turbines")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
