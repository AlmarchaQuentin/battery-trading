"""Conservative inventory and named-reference matching; no fuzzy assignment.

Catalogues use one row per named turbine curve: catalogue_id, database,
manufacturer, model_name, turbine_type, rated_capacity_mw, rotor_diameter_m,
curve_valid, source, evidence_label. Curves remain model references unless their
manufacturer evidence and installed operating mode have been verified separately.
"""

import json
import re
import unicodedata

import numpy as np
import pandas as pd


# Explicit corporate/brand spelling aliases; model and hardware checks still apply.
MANUFACTURER_ALIASES = {
    "ENERCON GmbH": "Enercon",
    "Vestas Deutschland GmbH": "Vestas",
    "Nordex Energy GmbH": "Nordex",
    "Nordex Germany GmbH": "Nordex",
    "Nordex SE": "Nordex",
    "Siemens Wind Power GmbH & Co. KG": "Siemens",
    "Senvion Deutschland GmbH": "Senvion/REpower",
    "REpower Systems SE": "Senvion/REpower",
    "Senvion": "Senvion/REpower",
    "REpower": "Senvion/REpower",
    "GE Wind Energy GmbH": "GE Wind",
    "GE Renewable Germany GmbH": "GE Wind",
    "General Electric Deutschland Holding GmbH": "GE Wind",
    "General Electric": "GE Wind",
    "GE": "GE Wind",
    "Enron Wind GmbH": "GE Wind",
    "Siemens": "Siemens",
    "Siemens Gamesa Renewable Energy GmbH & Co. KG": "Siemens Gamesa",
    "Gamesa Corporación Tecnológica S.A.": "Gamesa",
    "MHI Vestas Offshore Wind": "Vestas",
    "NEG Micon Deutschland GmbH": "NEG Micon",
    "Fuhrländer AG": "Fuhrlander",
    "Fuhrländer": "Fuhrlander",
    "VENSYS Energy AG": "Vensys",
    "DeWind GmbH": "DeWind",
    "Bonus Energy A/S": "Bonus",
    "Tacke GmbH & Co. KG": "Tacke",
    "BARD Holding GmbH": "BARD",
    "Adwen GmbH": "Areva/Adwen",
    "AREVA GmbH": "Areva/Adwen",
    "Areva": "Areva/Adwen",
    "Adwen": "Areva/Adwen",
    "Adwen/Areva": "Areva/Adwen",
    "Areva / Adwen": "Areva/Adwen",
    "PowerWind GmbH": "PowerWind",
    "Fortis Wind Energy": "Fortis",
    "Aeolos Windkraftanlagen": "Aeolos",
}
UNKNOWN_LABELS = {"", "unknown", "unbekannt", "sonstige", "keine angabe", "n/a", "?"}
CATALOGUE_COLUMNS = ["catalogue_id", "database", "manufacturer", "model_name", "turbine_type",
                     "rated_capacity_mw", "rotor_diameter_m", "curve_valid", "source", "evidence_label"]

# Only explicit catalogue prefixes; an unfamiliar first word is not a guessed maker.
SAM_PREFIXES = ("Wind Turbine Industries Corp", "African Wind Power", "Atlantic Orient Canada",
    "Wind Energy Solutions", "Southwest Windpower", "General Electric", "C&F Green Energy",
    "C&F GreenEnergy", "AAER Systems", "Travere Industries", "Americas Wind Energy",
    "Northern Power", "Kingspan-Proven", "Future Energy", "Sonkyo Energy", "Energy Ball",
    "Zhejiang Huaying", "Endurance Wind", "NEG Micon", "C&F Energy", "Gaia Wind", "Aria S.R.L",
    "TrueNorthPower", "Pinnacle-Tech", "WindEnergyLebanon", "Earth-Tech", "AAER", "Aeolos",
    "Aircon10S", "Ampair", "Anelion", "Aventa", "BARD", "Bergey", "Bestwind", "Bonus",
    "Coemi", "Deimos", "DeWind", "Electriawind", "Endurance", "Enercon", "Energie", "Ennera",
    "Eocycle", "Eoltec", "Ergycon", "Evance", "Evoco", "EWT", "Fortis", "Fuhrlander",
    "Gamesa", "GE", "Ghrepower", "Greenstorm", "Harbon", "Hi VAWT", "Hummer", "Joliet",
    "Kestrel", "Leitwind", "Liberty", "Marlec", "Mitsubishi", "Nordex", "Nordic", "Pitchwind",
    "PowerWind", "ReDriven", "RePower", "Samrey", "Seaforth Energy", "Senvion", "Siemens",
    "SkyStream", "Suzlon", "Tacke", "Tempower", "Vensys", "Vergnet", "Vestas", "Westwind",
    "Whisper", "Windspot", "XANT", "Xzeres", "Zephyr", "Zond", "Areva")


def _text(value):
    return "" if pd.isna(value) else unicodedata.normalize("NFKC", str(value)).strip()


def normalize_manufacturer(value, aliases=None):
    """Normalize only explicitly listed legal/brand aliases, case and spacing."""
    text = _text(value)
    mapping = {key.casefold(): target for key, target in (aliases or MANUFACTURER_ALIASES).items()}
    return " ".join(mapping.get(text.casefold(), text).casefold().split())


def normalize_model(value, manufacturer=""):
    """Ignore typography; preserve decimal points, slashes and variant suffixes."""
    text = _text(value).casefold().translate(str.maketrans({"–": "-", "—": "-", "−": "-"}))
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    brand = normalize_manufacturer(manufacturer)
    prefixes = {brand, *brand.split("/"), *[key.casefold() for key, target in
                MANUFACTURER_ALIASES.items() if normalize_manufacturer(target) == brand]}
    for prefix in sorted(prefixes, key=len, reverse=True):
        if prefix and text.startswith(prefix + " "):
            text = text[len(prefix):].lstrip()
            break
    return re.sub(r"[\s\-_]", "", text)


def sam_manufacturer(name):
    """Read a listed, explicit brand prefix; generic references have no maker."""
    text = _text(name)
    for prefix in sorted(SAM_PREFIXES, key=len, reverse=True):
        if re.match(r"^" + re.escape(prefix) + r"(?:\s|$)", text, flags=re.I):
            return prefix
    return ""


def sam_model_name(name):
    """Separate explicit catalogue model text from rating/rotor annotations.

    Full source Name must also be retained as turbine_type. This parser never
    supplies omitted E2/E4, /GS, HS/LS, or an inferred SWT/Senvion model number.
    """
    text = _text(name)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    maker = sam_manufacturer(text)
    if maker:
        text = text[len(maker):].strip()
    # SWT identifiers encode rated power and rotor: remove units only here.
    if text.upper().startswith("SWT"):
        return re.sub(r"(?<=\d)\s*(?:MW|m)\b", "", text, flags=re.I).strip()
    text = re.sub(r"(?<!\w)\d+(?:\.\d+)?\s*m\b", "", text, flags=re.I)
    text = re.sub(r"[-_ ]*\d+(?:\.\d+)?\s*(?:kW|MW|W)\b", "", text, flags=re.I)
    # Vestas/Nordex catalogues commonly append nominal rating without units.
    if maker in {"Vestas", "Nordex"}:
        text = re.sub(r"(?<=[0-9])[- ]+(?:\d{3,4}|[0-9]+\.[0-9]+)(?=\s*(?:HS|LS|offshore)?\s*$)", "", text, flags=re.I)
    return " ".join(text.strip(" -_").split())


def catalogue_identity_issue(name, rating_kw):
    """Flag explicit power annotations that contradict the catalogue rating."""
    text = _text(name)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    if not np.isfinite(float(rating_kw)) or float(rating_kw) <= 0:
        return "invalid_nominal_rating"
    ratings = [(float(value) * {"w": .001, "kw": 1, "mw": 1000}[unit.casefold()])
               for value, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(MW|kW|W)\b", text, flags=re.I)]
    ratings.extend(float(value) for value in re.findall(r"/(\d{3,5})(?=[ /A-Za-z]|$)", text))
    if sam_manufacturer(text) in {"Vestas", "Nordex"}:
        implicit = re.search(r"\b[VNS]\d+[- ]+(\d{3,4}|\d+\.\d+)(?:\s*(?:HS|LS|offshore))?\s*$", text, flags=re.I)
        if implicit:
            value = float(implicit.group(1))
            ratings.append(value * 1000 if value < 20 else value)
    if any(abs(value - float(rating_kw)) > .001 for value in ratings):
        return "name_vs_nominal_rating_conflict"
    if re.search(r"\d\s*lW\b", text, flags=re.I):
        return "malformed_rating_unit_review_required"
    return ""


sam_identity_issue = catalogue_identity_issue


def _modes(value):
    text = _text(value).upper()
    text = re.sub(r"MK\s+(I{1,3}|IV|V)\b", r"MK\1", text)
    return frozenset(re.findall(r"EP[1-9](?!\d)|(?<![A-Z])E[1-9](?!\d)|(?<![A-Z])GS(?![A-Z])|TES|STE|NES|EBC|DD|MK(?:I{1,3}|IV|V)(?![A-Z])|(?<![A-Z])HS(?![A-Z])|(?<![A-Z])LS(?![A-Z])", text))


def _maker_options(manufacturer, model):
    """A combined corporate name permits its explicit legacy model prefix only."""
    maker = normalize_manufacturer(manufacturer)
    options = {maker}
    if maker == "siemens gamesa":
        name = normalize_model(model, manufacturer)
        if name.startswith("swt"):
            options.add("siemens")
        elif re.match(r"^g\d", name):
            options.add("gamesa")
    return options


def _catalogue_names(item):
    """A verified capacity annotation may be removed; variant text is retained."""
    names = {item["_name"], item["_type"]}
    for field in ("model_name", "turbine_type"):
        full = _text(item[field])
        match = re.search(r"/(\d{3,5})(?=[ /A-Za-z]|$)", full)
        if match and abs(float(match.group(1)) / 1000 - item["rated_capacity_mw"]) <= 1e-6:
            base = full[:match.start()] + " " + full[match.end():]
            names.add(normalize_model(base, item["manufacturer"]))
    return names


def _key(manufacturer, model, capacity, rotor):
    values = [None if pd.isna(value) else value for value in (manufacturer, model, capacity, rotor)]
    for position in (2, 3):
        if values[position] is not None:
            values[position] = float(values[position])
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


variant_key = _key


def variant_inventory(turbines):
    """Keep every unit, including unlocated and unknown-name hardware variants."""
    if turbines.mastr_id.isna().any() or turbines.mastr_id.duplicated().any():
        raise ValueError("Inventory requires one unique MaStR ID per unit")
    frame = turbines.copy()
    frame["located"] = frame.latitude.notna() & frame.longitude.notna()
    frame["variant_key"] = [_key(*row) for row in frame[
        ["manufacturer", "model", "capacity_mw", "rotor_diameter_m"]
    ].itertuples(index=False, name=None)]
    result = frame.groupby(
        ["variant_key", "manufacturer", "model", "capacity_mw", "rotor_diameter_m"],
        dropna=False, sort=False,
    ).agg(
        turbines=("mastr_id", "size"), fleet_capacity_mw=("capacity_mw", "sum"),
        located_turbines=("located", "sum"),
    ).reset_index().rename(columns={"capacity_mw": "rated_capacity_mw"})
    result["unlocated_turbines"] = result.turbines - result.located_turbines
    return result


def manufacturer_model_inventory(turbines):
    """Return raw manufacturer/model combination counts and MW, without aliases."""
    variants = variant_inventory(turbines)
    return variants.groupby(["manufacturer", "model"], dropna=False, sort=False).agg(
        turbines=("turbines", "sum"), capacity_mw=("fleet_capacity_mw", "sum"),
        located_turbines=("located_turbines", "sum"), unlocated_turbines=("unlocated_turbines", "sum"),
        hardware_variants=("variant_key", "size"),
    ).reset_index().sort_values("capacity_mw", ascending=False)


def match_variants(variants, catalogue, approved_aliases=None, *,
                   capacity_tolerance_mw=1e-6, rotor_tolerance_m=0.5):
    """Suggest or match named references, never assign a family-only candidate.

    Approved aliases are rows with manufacturer, model, target_model. Optional
    rated_capacity_mw and rotor_diameter_m restrict a reviewed alias further.
    Alias targets are full catalogue model names/types, preserving E2/E4 and /GS.
    Capacity tolerance defaults to one watt; rotor tolerance permits nominal
    rounding by at most 0.5 m and reports that choice. Larger deviations do not
    match. Conflicting named curves within a database require review. Across
    databases, matching exact/reviewed identities prefer source-verified NLR,
    then OEP/windpowerlib, then SAM; alternatives are retained, not averaged.
    Evidence labels are retained, while manufacturer certification defaults to
    unknown. Suggested matches need installation-specific mode validation.
    """
    if not 0 <= capacity_tolerance_mw <= .25 or not 0 <= rotor_tolerance_m <= 2.0:
        raise ValueError("Tolerances exceed the explicit model-review limits")
    missing = set(CATALOGUE_COLUMNS).difference(catalogue.columns)
    if missing:
        raise ValueError(f"Catalogue missing columns: {sorted(missing)}")
    if catalogue.catalogue_id.isna().any() or catalogue.catalogue_id.duplicated().any():
        raise ValueError("Catalogue IDs must be unique and recorded")
    excluded = pd.DataFrame()
    cat = catalogue.loc[catalogue.curve_valid.eq(True)].copy()
    if "commercial_fleet_match_eligible" in cat:
        excluded = cat.loc[~cat.commercial_fleet_match_eligible.fillna(False).eq(True)].copy()
        cat = cat.loc[cat.commercial_fleet_match_eligible.fillna(False).eq(True)].copy()
    if "source_verified" not in cat:
        cat["source_verified"] = False
    cat["source_verified"] = cat.source_verified.fillna(False).eq(True)
    if "curve_provenance_kind" not in cat:
        cat["curve_provenance_kind"] = "reference_unspecified"
    for name in ("speed_support_min_ms", "speed_support_max_ms"):
        if name not in cat:
            cat[name] = cat.get(name.replace("support_", ""), np.nan)
    cat["_maker"] = cat.manufacturer.map(normalize_manufacturer)
    cat["_name"] = [normalize_model(name, maker) for name, maker in zip(cat.model_name, cat.manufacturer)]
    cat["_type"] = [normalize_model(name, maker) for name, maker in zip(cat.turbine_type, cat.manufacturer)]
    cat["_modes"] = [_modes(name) | _modes(kind) for name, kind in zip(cat.model_name, cat.turbine_type)]
    if len(excluded):
        excluded["_maker"] = excluded.manufacturer.map(normalize_manufacturer)
        excluded["_name"] = [normalize_model(name, maker) for name, maker in zip(excluded.model_name, excluded.manufacturer)]
        excluded["_type"] = [normalize_model(name, maker) for name, maker in zip(excluded.turbine_type, excluded.manufacturer)]
    aliases = pd.DataFrame(approved_aliases) if approved_aliases is not None else pd.DataFrame()
    records = []
    for row in variants.itertuples(index=False):
        record = {"variant_key": row.variant_key, "match_status": "no_compatible_catalogue_curve",
                  "selected_catalogue_id": None, "candidate_ids": "[]", "candidate_count": 0,
                  "manufacturer_curve_certification": "unknown", "evidence_label": None,
                  "source": None, "rotor_match": None, "capacity_delta_mw": np.nan,
                  "rotor_delta_m": np.nan, "source_verified": False,
                  "curve_provenance_kind": None, "speed_support_min_ms": np.nan,
                  "speed_support_max_ms": np.nan, "excluded_candidate_ids": "[]",
                  "excluded_candidate_reasons": "{}"}
        maker = normalize_manufacturer(row.manufacturer)
        model = normalize_model(row.model, row.manufacturer)
        if _text(row.manufacturer).casefold() in UNKNOWN_LABELS:
            record["match_status"] = "unknown_manufacturer"
        elif _text(row.model).casefold() in UNKNOWN_LABELS:
            record["match_status"] = "unknown_model"
        elif not np.isfinite(row.rated_capacity_mw) or not np.isfinite(row.rotor_diameter_m):
            record["match_status"] = "missing_hardware_metadata"
        else:
            if len(excluded):
                blocked = excluded.loc[
                    excluded._maker.isin(_maker_options(row.manufacturer, row.model))
                    & np.isclose(excluded.rated_capacity_mw, row.rated_capacity_mw, rtol=0, atol=capacity_tolerance_mw)
                    & np.isclose(excluded.rotor_diameter_m, row.rotor_diameter_m, rtol=0, atol=rotor_tolerance_m + 1e-9)]
                blocked = blocked.loc[blocked.apply(lambda item: model in _catalogue_names(item), axis=1)] if len(blocked) else blocked
                reasons = {}
                for _, item in blocked.iterrows():
                    reason = next((str(item[key]) for key in ("identity_issue", "metadata_identity_issue", "curve_parse_error")
                                   if key in item and pd.notna(item[key]) and str(item[key])), "commercial_fleet_match_ineligible")
                    reasons[str(item.catalogue_id)] = reason
                record["excluded_candidate_ids"] = json.dumps(blocked.catalogue_id.tolist(), ensure_ascii=False)
                record["excluded_candidate_reasons"] = json.dumps(reasons, ensure_ascii=False)
            compatible = cat.loc[
                cat._maker.isin(_maker_options(row.manufacturer, row.model))
                & np.isclose(cat.rated_capacity_mw, row.rated_capacity_mw, rtol=0, atol=capacity_tolerance_mw)
                & np.isclose(cat.rotor_diameter_m, row.rotor_diameter_m, rtol=0, atol=rotor_tolerance_m + 1e-9)
            ].copy()
            source_modes = _modes(row.model)
            targets = {model: source_modes}
            for alias in aliases.to_dict(orient="records"):
                if normalize_manufacturer(alias["manufacturer"]) != maker or normalize_model(alias["model"], row.manufacturer) != model:
                    continue
                if "rated_capacity_mw" in alias and not pd.isna(alias["rated_capacity_mw"]) and abs(alias["rated_capacity_mw"] - row.rated_capacity_mw) > capacity_tolerance_mw:
                    continue
                if "rotor_diameter_m" in alias and not pd.isna(alias["rotor_diameter_m"]) and abs(alias["rotor_diameter_m"] - row.rotor_diameter_m) > rotor_tolerance_m:
                    continue
                target = normalize_model(alias["target_model"], row.manufacturer)
                targets[target] = source_modes | _modes(alias["target_model"])
            exact = compatible.loc[compatible.apply(lambda item: any(
                target in _catalogue_names(item) and item["_modes"] == modes
                for target, modes in targets.items()), axis=1)].copy() if len(compatible) else compatible
            selected = None
            unreviewed_modes = False
            if len(exact):
                # Same model/hardware can have distinct operating modes. A bare
                # family name cannot identify standard versus /GS, for example.
                siblings = compatible.loc[compatible._type.map(lambda text: text.split("/")[0] == model)]
                unreviewed_modes = any(modes != source_modes for modes in siblings._modes) and len(targets) == 1
                # Duplicate catalogue rows may collapse only when exact curve
                # data signatures and normalized identities agree; no averaging.
                duplicate_conflict = False
                for _, group in exact.groupby("database", sort=False):
                    if len(group) > 1:
                        identical = ("curve_signature" in group and group.curve_signature.notna().all()
                                     and group.curve_signature.nunique() == 1
                                     and group["_name"].nunique() == 1 and group["_modes"].nunique() == 1
                                     and group.rated_capacity_mw.nunique() == 1 and group.rotor_diameter_m.nunique() == 1)
                        duplicate_conflict |= not identical
                if not duplicate_conflict and not unreviewed_modes:
                    priorities = exact.apply(lambda item: 0 if item.source_verified and
                        ("nlr" in str(item.database).casefold() or "nrel" in str(item.database).casefold())
                        else 1 if "oep" in str(item.database).casefold() or "windpowerlib" in str(item.database).casefold()
                        else 2 if "sam" in str(item.database).casefold() else 3, axis=1)
                    selected = exact.assign(_priority=priorities).sort_values(["_priority", "catalogue_id"]).iloc[0]
                    record["match_status"] = "named_reference_match"
                else:
                    record["match_status"] = "ambiguous_named_variants_review_required"
            elif len(compatible):
                record["match_status"] = "hardware_candidates_name_review_required"
            candidates = exact if len(exact) and not unreviewed_modes else compatible
            record["candidate_count"] = len(candidates)
            record["candidate_ids"] = json.dumps(candidates.catalogue_id.tolist(), ensure_ascii=False)
            if selected is not None:
                delta = float(selected.rotor_diameter_m - row.rotor_diameter_m)
                record.update(selected_catalogue_id=selected.catalogue_id, evidence_label=selected.evidence_label,
                              source=selected.source, rotor_match="exact" if abs(delta) < 1e-9 else "nominal_rounding",
                              capacity_delta_mw=float(selected.rated_capacity_mw - row.rated_capacity_mw), rotor_delta_m=delta,
                              source_verified=bool(selected.source_verified), curve_provenance_kind=selected.curve_provenance_kind,
                              speed_support_min_ms=selected.speed_support_min_ms, speed_support_max_ms=selected.speed_support_max_ms)
        records.append(record)
    return variants.merge(pd.DataFrame.from_records(records), on="variant_key", validate="one_to_one")
