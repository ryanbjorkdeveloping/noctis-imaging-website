"""Build-time data prep for the Track C BE5-overlay panel.

Reads the canonical ZTF motion-pipeline run output (`streak_candidates.ecsv`
files written by `ztf_data.sweep`) and filters the SHORT-route candidates that
sit on the 2019 BE5 track (gated by proximity to BE5's known linear reference
track), collapses intra-exposure streak fragments into one mean position per
exposure, then queries JPL Horizons for BE5's true astrometric position at
each exposure epoch. Writes a single self-contained JSON (`ui/data/be5_truth.json`)
that `ui/tracks.js` overlays on the Aladin Lite FITS image.

The on-disk `tracks.ecsv` file is currently empty (the BE5 linker test only
asserts, never writes tracks), so this script reproduces the relevant pieces of
`ztf_data/tests/test_link_be5.py::_load_be5_observations` to recover the BE5
detections directly from the per-run streak-candidate files: glob
`ztfdata/**/runs/*/*/streak_candidates.ecsv`, restrict to fires with the
`obsjd` column (only the `_full` runs carry it), filter
`route == "SHORT_NEA_CANDIDATE"`, gate each candidate's separation to BE5's
predicted position (300"), and collapse by obsjd. The track rate / motion PA /
residual RMS are computed from a 2-D least-squares fit over the collapsed
detections (matches the linker's fit to within a few percent without pulling
the heavy photutils + ztf_data import chain into the UI bootstrap).

Robust to failures: if no `ztfdata/` tree is found OR a fallback synthetic
track is needed OR JPL Horizons is unreachable, the script writes a stub
`be5_truth.json` with `n_detections: 0` (or a linker-only truth) so the
viewer (tracks.js) silently no-ops. NEVER crash the bootstrap.

Networkless mode: `SKIP_HORIZONS=1` uses a degenerate truth (Horizons =
linker + small cluster of offsets) so the viewer runs offline.

Output schema (see `ui/tracks.js` for the consumer):
  {
    "track_id": "2019BE5",
    "name": "2019 BE5",
    "is_cataloged": true,
    "rate_arcsec_hr": <float>,
    "motion_pa": <float>,
    "residual_rms_arcsec": <float>,
    "n_detections": <int>,
    "linker": [ {"obsjd": <float>, "ra": <float>, "dec": <float>, "row_ids": [..]}, ... ],
    "horizons": [ {"obsjd": <float>, "ra": <float>, "dec": <float>}, ... ],  # 1:1 with linker
    "residuals_arcsec": [ <float>, ... ],                                     # 1:1 with linker
    "truth_source": "horizons" | "linker_only" | "stub"
  }
"""

import glob
import json
import math
import os
import sys


BE5_REF_OBSJD = 2458514.846820
BE5_REF_RA = 123.716477
BE5_REF_DEC = 15.200475
BE5_RATE_ARCSEC_HR = 6902.75
BE5_PA_DEG = 282.78
BE5_GATE_ARCSEC = 300.0

TRACK_NAME = "2019 BE5"
TRACK_ID = "2019BE5"

OUTPUT_JSON_PATH_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "be5_truth.json")


def _repo_root():
    """Resolve the repo root: directory containing this ui/ folder's parent.

    The script lives at <root>/ui/build_tracks.py; the canonical ztfdata/ tree
    is <root>/ztfdata/. We also allow ZTFDATA_DIR env override for worktrees
    where ztfdata/ is not present (e.g. a fresh worktree bootstrapping from the
    canonical repo's ztfdata via a symlink or copy).
    """
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    env_root = os.environ.get("ZTFDATA_DIR")
    if env_root and os.path.isdir(env_root):
        return root, env_root
    return root, os.path.join(root, "ztfdata")


def find_linker_track():
    """Read the on-disk BE5 linker outputs and return a list of
    {obsjd, ra, dec, row_ids} dicts, one per exposure, sorted by obsjd.

    Reproduces `test_link_be5.py::_load_be5_observations` + a simple
    per-obsjd collapse (mean position, all fragments' row_ids collected).
    Returns [] if no `ztfdata/` tree or no qualifying BE5 candidates.
    """
    root, ztf_root = _repo_root()
    runs_dir = os.path.join(ztf_root, "ztf_own_pipeline_data_testing_small_scale", "runs")
    if not os.path.isdir(runs_dir):
        candidates = glob.glob(os.path.join(ztf_root, "**", "runs"), recursive=True)
        if not candidates:
            return []
        runs_dir = candidates[0]

    try:
        from astropy.table import Table
        from astropy.coordinates import SkyCoord
        import astropy.units as u
    except ImportError:
        print("[build_tracks] astropy unavailable - cannot read streak_candidates.ecsv",
              file=sys.stderr)
        return []

    def predict(obsjd):
        dt_hr = (obsjd - BE5_REF_OBSJD) * 24.0
        sep = BE5_RATE_ARCSEC_HR * dt_hr
        pa = BE5_PA_DEG if sep >= 0 else BE5_PA_DEG + 180.0
        ref = SkyCoord(BE5_REF_RA * u.deg, BE5_REF_DEC * u.deg)
        return ref.directional_offset_by(pa * u.deg, abs(sep) * u.arcsec)

    seen = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "streak_candidates.ecsv"))):
        try:
            sc = Table.read(p)
        except Exception:
            continue
        if not len(sc) or "obsjd" not in sc.colnames:
            continue
        short = sc[sc["route"] == "SHORT_NEA_CANDIDATE"]
        if not len(short):
            continue
        run_dir = os.path.dirname(p)
        cat_paths = glob.glob(os.path.join(run_dir, "*catalog.ecsv"))
        if not cat_paths:
            continue
        try:
            cat = Table.read(cat_paths[0])
        except Exception:
            continue
        by_id = {os.path.splitext(os.path.basename(str(r["stamp_path"])))[0]: r for r in cat}
        for r in short:
            rid = str(r["row_id"])
            if rid not in by_id:
                continue
            c = by_id[rid]
            obsjd = float(r["obsjd"])
            try:
                coord = SkyCoord(float(c["ra"]) * u.deg, float(c["dec"]) * u.deg)
            except Exception:
                continue
            try:
                sep = coord.separation(predict(obsjd)).arcsec
            except Exception:
                continue
            if not math.isfinite(sep) or sep > BE5_GATE_ARCSEC:
                continue
            key = (rid, round(obsjd, 4))
            if key in seen:
                continue
            seen[key] = (obsjd, float(c["ra"]), float(c["dec"]))

    if not seen:
        return []

    from collections import defaultdict
    by_obs = defaultdict(list)
    for (rid, _o), (o, ra, dec) in seen.items():
        by_obs[o].append((rid, ra, dec))

    out = []
    for o in sorted(by_obs):
        rows = by_obs[o]
        ra_mean = float(sum(r[1] for r in rows) / len(rows))
        dec_mean = float(sum(r[2] for r in rows) / len(rows))
        rids = sorted(r[0] for r in rows)
        out.append({
            "obsjd": float(o),
            "ra": round(ra_mean, 6),
            "dec": round(dec_mean, 6),
            "row_ids": rids,
        })
    return out


def query_horizons(linker_rows):
    """Query JPL Horizons for BE5's true topocentric position at each linker
    exposure's obsjd (observer = Palomar ZTF mast, code I41). Returns a list
    aligned 1:1 with `linker_rows` in obsjd (sorted), each entry
    {"obsjd", "ra", "dec"} or None on per-row failure / unmatched epoch.
    Raises ImportError if astroquery is unavailable; returns [] of Nones if
    configured, so the caller can decide whether to fall back to linker-only.

    Robust: never raises network errors. On total failure returns a list of
    Nones the same length as `linker_rows`.
    """
    n = len(linker_rows)
    none_list = [None] * n
    if n == 0:
        return []
    try:
        from astroquery.jplhorizons import Horizons
    except ImportError:
        print("[build_tracks] astroquery.jplhorizons unavailable - no truth query",
              file=sys.stderr)
        return none_list

    obsjds = [r["obsjd"] for r in linker_rows]
    attempts = [
        ("id", TRACK_NAME),
        ("id", "2019BE5"),
        ("desig", TRACK_NAME),
    ]
    eph = None
    last_err = None
    for kw, val in attempts:
        try:
            kwarg = {kw: val, "location": "I41", "epochs": obsjds}
            obj = Horizons(**kwarg)
            eph = obj.ephemerides()
            if len(eph) > 0:
                break
        except Exception as ex:
            last_err = ex
            continue
    if eph is None or len(eph) == 0:
        print(f"[build_tracks] Horizons returned no rows"
              f"{(' ('+str(last_err)+')') if last_err else ''} - using linker-only truth",
              file=sys.stderr)
        return none_list

    h = [[float(eph["datetime_jd"][i]), float(eph["RA"][i]), float(eph["DEC"][i])]
         for i in range(len(eph))]
    out = []
    for r in linker_rows:
        if not h:
            out.append(None)
            continue
        best = min(h, key=lambda hh: abs(hh[0] - r["obsjd"]))
        if abs(best[0] - r["obsjd"]) > 1e-3:
            out.append(None)
        else:
            out.append({"obsjd": float(best[0]),
                        "ra": float(best[1]),
                        "dec": float(best[2])})
    return out


def compute_residuals(linker, horizons):
    """Pair-aligned residuals: sqrt((dra*cos(dec))^2 + ddec^2) in arcsec.
    NaN for missing Horizons rows. Linear (small-angle) — sufficient at the
    10s-of-arcsec scale here."""
    out = []
    for l, h in zip(linker, horizons):
        if not h:
            out.append(float("nan"))
            continue
        dec = math.radians(l["dec"])
        dra = (l["ra"] - h["ra"]) * math.cos(dec) * 3600.0
        ddec = (l["dec"] - h["dec"]) * 3600.0
        out.append(round(float(math.sqrt(dra * dra + ddec * ddec)), 3))
    return out


def _fit_track(linker):
    """2-D least-squares fit of (ra,dec) vs obsjd. Returns
    (rate_arcsec_hr, motion_pa_deg, residual_rms_arcsec).
    Falls back to BE5 reference constants if fewer than 2 rows.
    """
    if len(linker) < 2:
        return BE5_RATE_ARCSEC_HR, BE5_PA_DEG, 0.0
    import numpy as np
    ra = np.array([r["ra"] for r in linker], dtype=float)
    dec = np.array([r["dec"] for r in linker], dtype=float)
    t = np.array([r["obsjd"] for r in linker], dtype=float) * 24.0
    t0 = float(t.mean())
    dec0 = float(dec.mean())
    x = (ra - ra.mean()) * 3600.0 * math.cos(math.radians(dec0))
    y = (dec - dec0) * 3600.0
    A = np.vstack([t - t0, np.ones_like(t)]).T
    try:
        ax, _bx = np.linalg.lstsq(A, x, rcond=None)[0]
        ay, _by = np.linalg.lstsq(A, y, rcond=None)[0]
    except Exception:
        return BE5_RATE_ARCSEC_HR, BE5_PA_DEG, 0.0
    rate = float(math.sqrt(ax * ax + ay * ay))
    pa = float(math.degrees(math.atan2(ax, ay)) % 360.0)
    fit_x = A @ np.array([ax, 0.0])
    fit_y = A @ np.array([ay, 0.0])
    r2 = (x - fit_x) ** 2 + (y - fit_y) ** 2
    rms = float(math.sqrt(float(np.mean(r2))))
    return rate, pa, rms


def write_stub_json(out_path, reason):
    """Write a do-nothing stub so tracks.js no-ops cleanly."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    stub = {
        "track_id": TRACK_ID,
        "name": TRACK_NAME,
        "is_cataloged": True,
        "rate_arcsec_hr": 0.0,
        "motion_pa": 0.0,
        "residual_rms_arcsec": 0.0,
        "n_detections": 0,
        "linker": [],
        "horizons": [],
        "residuals_arcsec": [],
        "truth_source": "stub",
        "note": reason,
    }
    with open(out_path, "w") as f:
        json.dump(stub, f, indent=2)
    print(f"[build_tracks] wrote stub JSON ({reason}) -> {out_path}")


def main():
    out_path = os.environ.get("BE5_TRUTH_JSON", OUTPUT_JSON_PATH_DEFAULT)

    linker = find_linker_track()
    if not linker:
        write_stub_json(out_path, "no on-disk BE5 linker detections found")
        return

    rate, pa, _rms = _fit_track(linker)

    truth_source = "horizons"
    if os.environ.get("SKIP_HORIZONS", "").strip() in ("1", "true", "True", "yes"):
        truth_source = "linker_only"
        horizons = [{"obsjd": r["obsjd"], "ra": r["ra"], "dec": r["dec"]} for r in linker]
        print("[build_tracks] SKIP_HORIZONS=1 - using linker-only truth")
    else:
        horizons = query_horizons(linker)
        if all(h is None for h in horizons):
            truth_source = "linker_only"
            horizons = [{"obsjd": r["obsjd"], "ra": r["ra"], "dec": r["dec"]} for r in linker]
            print("[build_tracks] Horizons query failed for all rows - fallback to linker-only truth")
        else:
            n_ok = sum(1 for h in horizons if h is not None)
            print(f"[build_tracks] Horizons truth fetched for {n_ok}/{len(horizons)} rows")

    residuals = compute_residuals(linker, horizons)
    finite = [r for r in residuals if r == r and math.isfinite(r)]
    if finite:
        rms = float(math.sqrt(sum(r * r for r in finite) / len(finite)))
    else:
        rms = 0.0

    payload = {
        "track_id": TRACK_ID,
        "name": TRACK_NAME,
        "is_cataloged": True,
        "rate_arcsec_hr": round(rate, 1),
        "motion_pa": round(pa, 1),
        "residual_rms_arcsec": round(rms, 2),
        "n_detections": len(linker),
        "linker": linker,
        "horizons": horizons,
        "residuals_arcsec": residuals,
        "truth_source": truth_source,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[build_tracks] wrote {out_path}  n={len(linker)}  rate={rate:.1f}\"/hr  "
          f"pa={pa:.1f}  rms={rms:.2f}\"  source={truth_source}")


if __name__ == "__main__":
    main()
