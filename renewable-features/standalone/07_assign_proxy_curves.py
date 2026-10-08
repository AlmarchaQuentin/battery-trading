"""Assign reviewed matches and clearly labelled proxy curves to every turbine.

Run steps 05 and 06 first. The script reads their local catalogue and turbine file,
then writes one curve assignment per MaStR ID to Downloads/German wind power curves.
"""

import json
import re
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
matcher = import_module("06_match_power_curves")

DATA_DIR = Path.home() / "Downloads" / "German wind power curves"
TURBINE_FILE = Path.home() / "Downloads" / "German wind turbines cleaned.csv"
CAPACITY_REVIEW_TOLERANCE_MW = 0.20
ROTOR_REVIEW_TOLERANCE_M = 1.5
SAME_MANUFACTURER_BONUS = 0.25


def turbine_specific_power(capacity_mw, rotor_m):
    """Nameplate watts per square metre swept by the rotor."""
    return capacity_mw * 1_000_000 / (np.pi * rotor_m**2 / 4)


def source_application(row):
    """Use an onshore/offshore tag only when the catalogue names it explicitly."""
    text = " ".join(str(row.get(column, "")) for column in
                    ("model_name", "turbine_type", "source", "documentation_url", "notes")).casefold()
    labels = set(re.findall(r"\b(onshore|offshore)\b", text))
    return next(iter(labels)) if len(labels) == 1 else "unknown"


def curve_candidates(catalogue):
    """Keep only numerical commercial references with usable power and rotor data."""
    candidates = catalogue.loc[
        catalogue.curve_valid.eq(True)
        & catalogue.commercial_fleet_match_eligible.eq(True)
        & catalogue.rated_capacity_mw.gt(0)
        & catalogue.rotor_diameter_m.gt(0)
    ].copy()
    candidates["manufacturer_key"] = candidates.manufacturer.map(matcher.normalize_manufacturer)
    candidates["specific_power_w_m2"] = [
        turbine_specific_power(power, rotor)
        for power, rotor in zip(candidates.rated_capacity_mw, candidates.rotor_diameter_m)
    ]
    candidates["application"] = [source_application(row) for row in candidates.to_dict(orient="records")]
    candidates["source_priority"] = candidates.database.map(
        lambda value: 0 if "nlr" in str(value).casefold()
        else 1 if "oep" in str(value).casefold() or "windpowerlib" in str(value).casefold()
        else 2 if "sam" in str(value).casefold() else 3
    )
    return candidates.reset_index(drop=True)


def rank_proxy_curves(turbine, candidates):
    """Rank curves by rating and rotor power density; never alter curve points."""
    target_maker = matcher.normalize_manufacturer(turbine.manufacturer)
    rows = candidates.copy()
    target_capacity_mw = turbine.rated_capacity_mw
    rows["capacity_ratio"] = rows.rated_capacity_mw / target_capacity_mw
    rows["capacity_distance"] = np.abs(np.log(rows.capacity_ratio))

    if pd.notna(turbine.rotor_diameter_m) and turbine.rotor_diameter_m > 0:
        target_specific_power = turbine_specific_power(target_capacity_mw, turbine.rotor_diameter_m)
        rows["specific_power_ratio"] = rows.specific_power_w_m2 / target_specific_power
        rows["specific_power_distance"] = np.abs(np.log(rows.specific_power_ratio))
        rows["rotor_delta_m"] = rows.rotor_diameter_m - turbine.rotor_diameter_m
        rows["similarity_score"] = (.65 * rows.capacity_distance + .35 * rows.specific_power_distance)
    else:
        rows["specific_power_ratio"] = np.nan
        rows["specific_power_distance"] = np.nan
        rows["rotor_delta_m"] = np.nan
        rows["similarity_score"] = rows.capacity_distance

    rows["same_manufacturer"] = target_maker != "" and rows.manufacturer_key.eq(target_maker)
    rows.loc[~rows.same_manufacturer, "similarity_score"] += SAME_MANUFACTURER_BONUS

    target_application = str(turbine.wind_location).casefold()
    opposite = ((target_application == "onshore") & rows.application.eq("offshore")) | (
        (target_application == "offshore") & rows.application.eq("onshore"))
    rows = rows.loc[~opposite].copy()
    if rows.empty:
        raise ValueError(f"No comparable catalogue curve for MaStR ID {turbine.mastr_id}")
    return rows.sort_values(["similarity_score", "source_priority", "catalogue_id"], kind="stable")


def fit_level(score, missing_rotor):
    """Coarse distance label, not a statistical confidence interval."""
    if missing_rotor:
        return "low; rotor diameter missing"
    if score <= .20:
        return "high similarity"
    if score <= .50:
        return "medium similarity"
    return "low similarity"


def select_assignments(turbines, catalogue):
    """Retain tight matches, review small hardware differences, proxy the rest."""
    variants = matcher.variant_inventory(turbines)
    unit_keys = turbines[["manufacturer", "model", "capacity_mw", "rotor_diameter_m", "wind_location"]].copy()
    unit_keys["variant_key"] = [matcher.variant_key(*values) for values in unit_keys[
        ["manufacturer", "model", "capacity_mw", "rotor_diameter_m"]
    ].itertuples(index=False, name=None)]

    def common_location(values):
        locations = values.dropna().str.casefold().value_counts()
        return locations.index[0] if len(locations) and (len(locations) == 1 or locations.iloc[0] > locations.iloc[1]) else "mixed"

    locations = unit_keys.groupby("variant_key").wind_location.agg(common_location).rename("wind_location")
    variants = variants.join(locations, on="variant_key")
    strict = matcher.match_variants(variants, catalogue)
    reviewed = matcher.match_variants(
        variants, catalogue,
        capacity_tolerance_mw=CAPACITY_REVIEW_TOLERANCE_MW,
        rotor_tolerance_m=ROTOR_REVIEW_TOLERANCE_M,
    )
    strict_rows = strict.set_index("variant_key")
    reviewed_rows = reviewed.set_index("variant_key")
    candidates = curve_candidates(catalogue)
    catalogue_index = catalogue.set_index("catalogue_id")
    variant_assignments = []

    for variant in variants.itertuples(index=False):
        strict_row = strict_rows.loc[variant.variant_key]
        reviewed_row = reviewed_rows.loc[variant.variant_key]
        exact_id = strict_row.selected_catalogue_id
        reviewed_id = reviewed_row.selected_catalogue_id
        status_before_assignment = reviewed_row.match_status
        if status_before_assignment in {"no_compatible_catalogue_curve", "missing_hardware_metadata"}:
            status_before_assignment = strict_row.match_status
        candidate_ids = set(json.loads(strict_row.candidate_ids))
        candidate_ids.update(json.loads(reviewed_row.candidate_ids))
        candidate_reasons = {}
        for row in (strict_row, reviewed_row):
            if pd.notna(row.get("excluded_candidate_reasons")):
                candidate_reasons.update(json.loads(row.excluded_candidate_reasons))
        candidate_ids.update(candidate_reasons)
        candidate_ids = sorted(candidate_ids)
        candidate_ids_text = json.dumps(candidate_ids, ensure_ascii=False)
        candidate_reasons_text = json.dumps(candidate_reasons, ensure_ascii=False)
        assignment = None
        if pd.notna(exact_id):
            assignment = (exact_id, "exact named reference",
                          "Model/variant matched with nameplate within 1 W and rotor within 0.5 m.", np.nan, "")
        elif pd.notna(reviewed_id) and reviewed_rows.loc[variant.variant_key, "match_status"] == "named_reference_match":
            chosen = catalogue_index.loc[reviewed_id]
            capacity_delta = chosen.rated_capacity_mw - variant.rated_capacity_mw
            rotor_delta = chosen.rotor_diameter_m - variant.rotor_diameter_m
            assignment = (
                reviewed_id, "reviewed relaxed match",
                f"Named model/variant; capacity delta {capacity_delta:+.3f} MW and rotor delta {rotor_delta:+.2f} m "
                "are within the review limits. Check the source before treating this as exact.", np.nan, "",
            )
        else:
            ranked = rank_proxy_curves(variant, candidates)
            best = ranked.iloc[0]
            alternatives = ranked.loc[ranked.similarity_score.le(best.similarity_score + .10), "catalogue_id"].head(5).tolist()
            missing_rotor = pd.isna(variant.rotor_diameter_m) or variant.rotor_diameter_m <= 0
            reason = "Lowest score from nameplate MW, rotor specific power and manufacturer."
            if missing_rotor:
                reason += " Rotor was unavailable, so only nameplate MW and manufacturer were compared."
            if not best.same_manufacturer:
                reason += " No same-manufacturer curve ranked closer."
            if best.application == "unknown":
                reason += " The catalogue does not identify this curve as onshore or offshore."
            if candidate_ids:
                reason += f" Same-name or hardware candidates need review ({', '.join(candidate_ids)})."
            assignment = (best.catalogue_id, "proxy", reason, float(best.similarity_score),
                          json.dumps(alternatives, ensure_ascii=False))

        curve_id, assignment_type, reason, score, alternatives = assignment
        curve = catalogue_index.loc[curve_id]
        variant_assignments.append({
            "variant_key": variant.variant_key, "assigned_curve_id": curve_id,
            "match_status_before_assignment": status_before_assignment,
            "review_candidate_ids": candidate_ids_text,
            "review_candidate_reasons": candidate_reasons_text,
            "assignment_type": assignment_type, "assignment_reason": reason,
            "similarity_score": score, "nearby_curve_ids": alternatives,
            "curve_name": curve.turbine_type if pd.notna(curve.turbine_type) else curve.model_name,
            "curve_manufacturer": curve.manufacturer, "curve_database": curve.database,
            "curve_capacity_mw": curve.rated_capacity_mw, "curve_rotor_diameter_m": curve.rotor_diameter_m,
            "curve_specific_power_w_m2": turbine_specific_power(curve.rated_capacity_mw, curve.rotor_diameter_m),
            "curve_application": source_application(curve), "curve_origin_reviewed": bool(curve.source_verified),
            "curve_speed_min_ms": curve.speed_support_min_ms,
            "curve_speed_max_ms": curve.speed_support_max_ms,
            "fit_level": fit_level(score, pd.isna(variant.rotor_diameter_m)) if assignment_type == "proxy" else "named reference",
        })

    by_variant = pd.DataFrame(variant_assignments)
    assigned = turbines.copy()
    assigned["variant_key"] = [matcher.variant_key(*values) for values in assigned[
        ["manufacturer", "model", "capacity_mw", "rotor_diameter_m"]
    ].itertuples(index=False, name=None)]
    assigned = assigned.merge(by_variant, on="variant_key", validate="many_to_one")
    if len(assigned) != len(turbines) or assigned.mastr_id.isna().any() or assigned.assigned_curve_id.isna().any():
        raise AssertionError("Every input turbine must receive exactly one curve assignment")
    if not np.isclose(assigned.capacity_mw.sum(), turbines.capacity_mw.sum(), rtol=0, atol=1e-6):
        raise AssertionError("Installed capacity changed in the assignment join")
    return assigned


def main():
    turbines = pd.read_csv(TURBINE_FILE, encoding="utf-8-sig")
    catalogue = pd.read_csv(DATA_DIR / "Power curve catalogue.csv", encoding="utf-8-sig")
    assignments = select_assignments(turbines, catalogue)
    proxies = assignments.loc[assignments.assignment_type.eq("proxy")].copy()
    summary = {
        "turbines": int(len(assignments)),
        "installed_capacity_mw": float(assignments.capacity_mw.sum()),
        "assigned_turbines": int(assignments.assigned_curve_id.notna().sum()),
        "assignment_types": {key: int(value) for key, value in assignments.assignment_type.value_counts().items()},
        "proxy_fit_levels": {key: int(value) for key, value in proxies.fit_level.value_counts().items()},
        "proxy_fit_capacity_mw": {key: float(value) for key, value in proxies.groupby("fit_level").capacity_mw.sum().items()},
        "unique_curves_assigned": int(assignments.assigned_curve_id.nunique()),
        "proxy_capacity_mw": float(proxies.capacity_mw.sum()),
        "proxy_capacity_share_pct": float(100 * proxies.capacity_mw.sum() / assignments.capacity_mw.sum()),
        "capacity_review_tolerance_mw": CAPACITY_REVIEW_TOLERANCE_MW,
        "rotor_review_tolerance_m": ROTOR_REVIEW_TOLERANCE_M,
        "same_manufacturer_score_bonus": SAME_MANUFACTURER_BONUS,
        "all_units_assigned": bool(assignments.assigned_curve_id.notna().all()),
        "all_assigned_curves_numerically_valid": bool(assignments.assigned_curve_id.isin(
            set(catalogue.loc[catalogue.curve_valid.eq(True), "catalogue_id"])).all()),
    }
    usage = proxies.groupby(["assigned_curve_id", "curve_manufacturer", "curve_name", "curve_database"],
                            dropna=False).agg(
        proxy_turbines=("mastr_id", "size"), proxy_capacity_mw=("capacity_mw", "sum"),
        mean_similarity_score=("similarity_score", "mean"),
    ).reset_index().sort_values("proxy_capacity_mw", ascending=False)
    fit_order = {"low; rotor diameter missing": 0, "low similarity": 1,
                 "medium similarity": 2, "high similarity": 3}
    worst_fit = proxies.assign(fit_order=proxies.fit_level.map(fit_order)).groupby(
        "assigned_curve_id").fit_order.min().map({value: key for key, value in fit_order.items()})
    usage["lowest_fit"] = usage.assigned_curve_id.map(worst_fit)
    usage.insert(0, "rank", range(1, len(usage) + 1))

    assignments.to_csv(DATA_DIR / "Turbine curve assignments.csv", index=False, encoding="utf-8-sig")
    proxies.to_csv(DATA_DIR / "Proxy assignments.csv", index=False, encoding="utf-8-sig")
    usage.to_csv(DATA_DIR / "Proxy usage ranked.csv", index=False, encoding="utf-8-sig")
    (DATA_DIR / "Proxy coverage summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = f"""# Power curve assignment coverage

This pass assigned a reference curve to {summary['assigned_turbines']:,} of {summary['turbines']:,} turbine records,
covering {summary['installed_capacity_mw']:,.3f} MW. Every assigned curve ID points to the checked source rows in
`Power curve catalogue.csv` and its points in `Power curve points.csv`.

## Assignment types

- `exact named reference`: the previous strict named-model match.
- `reviewed relaxed match`: same named model/variant, with up to {CAPACITY_REVIEW_TOLERANCE_MW:.2f} MW capacity and
  {ROTOR_REVIEW_TOLERANCE_M:.1f} m rotor difference. The assignment reason gives both deltas for review.
- `proxy`: a different catalogue model selected from valid curves. The score ranks nameplate capacity, watts per
  square metre of rotor swept area, and same-manufacturer preference. Lower is closer; it is not a statistical error bar.

Power curves can vary across control settings and model generations. The proxy preserves its original points and wind-speed
range; this script does not stretch, scale, interpolate or invent curve data. Entries with missing rotor diameter use
nameplate MW and manufacturer only and are marked low fit. The catalogue lacks onshore/offshore labels for many entries;
those candidates are explicitly marked unknown. Proxy assignments are estimates, not verified performance.

## Files

- `Turbine curve assignments.csv`: one row per MaStR unit, with exact, reviewed or proxy curve ID.
- `Proxy assignments.csv`: proxy rows only, with score, fit label, nearby alternatives and any unresolved same-name/hardware candidates.
- `Proxy usage ranked.csv`: curves assigned to the most proxy MW.
- `Power curve catalogue.csv` and `Power curve points.csv`: reference metadata and point rows, linked by curve ID.
- `Proxy coverage summary.json`: counts, MW totals and thresholds.
"""
    (DATA_DIR / "Proxy coverage report.md").write_text(report, encoding="utf-8")
    print(f"Assigned curves to {summary['assigned_turbines']:,}/{summary['turbines']:,} turbines "
          f"({summary['installed_capacity_mw']:,.3f} MW).")
    for label, count in summary["assignment_types"].items():
        print(f"{label}: {count:,}")
    print(f"Proxy MW: {summary['proxy_capacity_mw']:,.3f} "
          f"({summary['proxy_capacity_share_pct']:.2f}% of supplied capacity).")
    print(f"Assignment report: {DATA_DIR / 'Proxy coverage report.md'}")


if __name__ == "__main__":
    main()
