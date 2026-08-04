#!/usr/bin/env python3
"""ui/build_sky_context.py — bake a small JSON of named deep-sky objects NEAR
the ZTF field (RA 149.834, Dec 2.133), queried from SIMBAD at build time.

Strict CSP per the project's CLAUDE.md: no live external calls at view time.
This build-time script queries SIMBAD via astroquery once and writes a tiny
self-contained JSON to ui/data/sky_context.json — the viewer's sky-context
panel reads only that JSON.

Fails GRACEFULLY: if SIMBAD is unreachable (offline / network outage), writes
a stub JSON with n_objects=0 and a network_failed flag rather than crashing
the bootstrap. The panel then shows its empty-state.

Run (via ui/bootstrap.sh hook, or directly):
    .venv/bin/python ui/build_sky_context.py
"""

import json
import math
import os
import sys
from pathlib import Path

FIELD_RA = 149.834
FIELD_DEC = 2.133
FIELD_RADIUS_DEG = 1.2          # a sensible "context radius" around the field
MAX_OBJECTS = 60               # cap so the JSON stays small + the panel tidy

# SIMBAD object types we treat as named-deep-sky (the "you are here" anchors).
# '*' = star, 'Cl*' = star cluster, 'PN' = planetary nebula, 'HII' = HII region,
# 'G' = galaxy, 'OP' = cluster-ish, 'IG' = interstellar matter.
WANTED_OTYPES = {"G", "PN", "HII", "OP", "Cl*", "*", "IG"}


def angular_dist_deg(ra1, dec1, ra2, dec2):
    """Cheap planar distance on the small equatorial patch (近距离 fine)."""
    return math.sqrt((ra1 - ra2) ** 2 + (dec1 - dec2) ** 2)


def normalize_name(raw):
    """SIMBAD main_id can be numeric (e.g. '2MASS 15003210+0207...'). We want
    NAMED objects (NGC/Messier/IC/HCG/star names) for the context panel — return
    None for purely-numeric identifiers so the caller can skip them."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Skip pure-number IDs (no letters at all). DSS/HCG/SDSS-style identifiers
    # contain letters (e.g. "NGC 1234", "HD 12345", "2MASS" prefix has letters)
    # and pass; "123456789" alone does not.
    if s.isdigit():
        return None
    # Skip "NAME"-style placeholder if SIMBAD returns it (rare).
    if s.upper() == "NAME" or s.upper() == "ANON":
        return None
    return s


def query_simbad():
    import astroquery  # ensure the dep is importable; surfaces a clean ImportError
    from astroquery.simbad import Simbad
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    Simbad.reset_votable_fields()
    Simbad.add_votable_fields("otype", "main_id")
    # flux(V) can be missing for many rows — request a mag column that's common;
    # FLUX_V fails silently when absent. We avoid the heavyweight column for the
    # lightweight context panel and let mag be None when unmeasured.
    try:
        Simbad.add_votable_fields("flux(V)")
    except Exception:
        pass

    center = SkyCoord(FIELD_RA * u.deg, FIELD_DEC * u.deg, frame="icrs")
    tbl = Simbad.query_region(center, radius=FIELD_RADIUS_DEG * u.deg)

    objs = []
    if tbl is None or len(tbl) == 0:
        return objs

    ra_col = "RA" if "RA" in tbl.colnames else "RA_d"
    dec_col = "DEC" if "DEC" in tbl.colnames else "DEC_d"
    otype_col = "OTYPE" if "OTYPE" in tbl.colnames else "otype"
    main_id_col = "MAIN_ID" if "MAIN_ID" in tbl.colnames else "main_id"
    mag_col_candidate = None
    for cand in ("FLUX_V", "FLUX_FILTER_V", "V", "Vmag"):
        if cand in tbl.colnames:
            mag_col_candidate = cand
            break

    for row in tbl:
        otype = str(getattr(row, otype_col, "")).strip()
        # Keep only our deep-sky types. SIMBAD's `otype` is sometimes lowercase /
        # plural — compare case-insensitively against a known set membership.
        if otype and otype not in WANTED_OTYPES:
            # Some rows carry the full type name string; do a soft subset check.
            if otype.split(",")[0].strip() not in WANTED_OTYPES:
                # Still permit '*' variants (binary '*' etc.) — keep '*' prefix.
                if not otype.startswith("*"):
                    continue
        name = normalize_name(getattr(row, main_id_col, None))
        if not name:
            continue
        try:
            if ra_col == "RA":
                sc = SkyCoord(str(getattr(row, ra_col)), str(getattr(row, dec_col)),
                              unit=(u.hourangle, u.deg))
                ra_deg = float(sc.ra.deg)
                dec_deg = float(sc.dec.deg)
            else:
                ra_deg = float(getattr(row, ra_col))
                dec_deg = float(getattr(row, dec_col))
        except Exception:
            continue
        if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
            continue
        # Skip if outside (exactly on the cone edge) — should not happen post-filter.
        if angular_dist_deg(FIELD_RA, FIELD_DEC, ra_deg, dec_deg) > FIELD_RADIUS_DEG * 1.05:
            continue
        mag = None
        if mag_col_candidate:
            try:
                v = getattr(row, mag_col_candidate)
                if v is not None and not (isinstance(v, str) and v == ""):
                    fv = float(v)
                    if math.isfinite(fv):
                        mag = fv
            except Exception:
                mag = None
        objs.append({
            "name": name,
            "ra": round(ra_deg, 5),
            "dec": round(dec_deg, 5),
            "otype": otype,
            "dist_deg": round(angular_dist_deg(FIELD_RA, FIELD_DEC, ra_deg, dec_deg), 4),
            "mag": mag,
        })
    return objs


def build():
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sky_context.json"

    # Deterministic-ish timestamp via astropy if available (so generated_utc is
    # a real UTC string); fall back to a plain ISO format if astropy is absent.
    try:
        from astropy.time import Time
        generated_utc = Time.now().utc.isot
    except Exception:
        import datetime
        generated_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    objs = []
    network_failed = False
    try:
        objs = query_simbad()
    except Exception as exc:
        # GRACEFUL failure — offline or SIMBAD unreachable. Write a stub.
        sys.stderr.write(f"  sky_context: SIMBAD query failed ({exc!r}); writing stub.\n")
        network_failed = True

    # Sort by distance from field center, cap to MAX_OBJECTS.
    objs.sort(key=lambda o: o["dist_deg"])
    if len(objs) > MAX_OBJECTS:
        objs = objs[:MAX_OBJECTS]

    payload = {
        "generated_utc": generated_utc,
        "field_center": {"ra": FIELD_RA, "dec": FIELD_DEC},
        "field_radius_deg": FIELD_RADIUS_DEG,
        "n_objects": len(objs),
        "objects": objs,
    }
    if network_failed:
        payload["network_failed"] = True

    out_path.write_text(json.dumps(payload, indent=2))
    print(f"  sky_context: wrote {len(objs)} objects -> {out_path}")


if __name__ == "__main__":
    build()
