"""Linker control: the 2019 BE5 fast-mover track, both directions.

Positive: the SHORT candidates BE5 left across 8 exposures and 2 fields (516, 567)
must collapse to ONE track with the right motion (~6900"/hr, PA ~283 deg E of N).
Negative: 48 random SHORT candidates sprinkled into the same exposures must form NO
track and must not contaminate BE5's track.

Reads the on-disk sweep runs and enriches streak_pa/obsjd on the fly (the runs predate
streaks.py emitting those columns), so it needs the BE5 run dirs + their diffs present.
Run as a module from the project root:  python -m ztf_data.tests.test_link_be5
"""

import glob
import os

import numpy as np
from astropy.io import fits
from astropy.table import Table

import ztf_data  # config-before-ztfquery
from ztf_data.detect import load_diff
from ztf_data.fetch import resolve_local
from ztf_data.streaks import sky_position_angle
from ztf_data.link import collapse_exposures, link_tracklets
from ztf_data.paths import OWN_ROOT

RUNS = os.path.join(OWN_ROOT, "runs")


def _load_be5_observations():
    """Every SHORT candidate across the BE5 runs, as linker observations."""
    obs_rows, wcs_cache = [], {}
    for p in sorted(glob.glob(f"{RUNS}/*/*/streak_candidates.ecsv")):
        run = os.path.dirname(p)
        cell = os.path.basename(os.path.dirname(run))
        ffd = os.path.basename(run).replace("_full", "")
        fld = int(cell[1:7])
        sc = Table.read(p)
        if not len(sc):
            continue
        short = sc[sc["route"] == "SHORT_NEA_CANDIDATE"]
        if not len(short):
            continue
        cat = Table.read(glob.glob(f"{run}/*catalog.ecsv")[0])
        byid = {os.path.splitext(os.path.basename(str(r["stamp_path"])))[0]: r for r in cat}
        if ffd not in wcs_cache:
            dp = resolve_local(int(ffd), "scimrefdiffimg.fits.fz", field=fld)
            _, w = load_diff(dp)
            wcs_cache[ffd] = (w, float(fits.getheader(str(dp), 1)["OBSJD"]))
        w, obsjd = wcs_cache[ffd]
        for r in short:
            c = byid[r["row_id"]]
            obs_rows.append(dict(
                row_id=r["row_id"], ra=float(c["ra"]), dec=float(c["dec"]),
                streak_pa=sky_position_angle(w, float(c["ra"]), float(c["dec"]),
                                             float(c["orientation"])),
                elongation=float(c["elongation"]), obsjd=obsjd, field=fld))
    return obs_rows


def _be5_track(tracks, be5_ids):
    for t in tracks:
        if len(set(t["row_ids"].split(";")) & be5_ids) >= 6:
            return t
    return None


def main():
    obs_rows = _load_be5_observations()
    assert obs_rows, "no BE5 SHORT candidates on disk - run the BE5 sweep first"
    obs = Table(rows=obs_rows)
    be5_ids = {r["row_id"] for r in obs_rows}

    # --- positive control ---
    tracks = link_tracklets(collapse_exposures(obs))
    assert len(tracks) == 1, f"BE5 must form exactly 1 track, got {len(tracks)}"
    t = tracks[0]
    assert t["n_fields"] == 2, f"BE5 track must span 2 fields, got {t['n_fields']}"
    assert t["n_det"] >= 6, f"BE5 track too short: {t['n_det']}"
    assert 4000 < t["rate_arcsec_hr"] < 9000, f"BE5 rate off: {t['rate_arcsec_hr']:.0f}"
    assert t["rms_arcsec"] < 60, f"BE5 fit rms too large: {t['rms_arcsec']:.1f}"
    print(f"[positive] 1 track, n_det={t['n_det']}, {t['n_fields']} fields, "
          f"rate={t['rate_arcsec_hr']:.0f}\"/hr, pa={t['motion_pa_deg']:.1f}, "
          f"rms={t['rms_arcsec']:.1f}\"  OK")

    # --- negative control: random SHORT candidates in the same exposures ---
    rng = np.random.default_rng(0)
    ra0, dec0 = obs["ra"].mean(), obs["dec"].mean()
    fld_of = {float(r["obsjd"]): int(r["field"]) for r in obs}
    neg = []
    for e in np.unique(obs["obsjd"]):
        for _ in range(6):
            neg.append(dict(row_id=f"neg_{len(neg)}",
                            ra=float(ra0 + rng.uniform(-0.5, 0.5)),
                            dec=float(dec0 + rng.uniform(-0.5, 0.5)),
                            streak_pa=float(rng.uniform(0, 180)), elongation=3.0,
                            obsjd=float(e), field=fld_of[float(e)]))
    mixed = link_tracklets(collapse_exposures(Table(rows=obs_rows + neg)))
    b = _be5_track(mixed, be5_ids)
    assert b is not None, "BE5 track lost under random contamination"
    assert not any(x.startswith("neg_") for x in b["row_ids"].split(";")), \
        "a random negative contaminated the BE5 track"
    assert len(mixed) == 1, f"random negatives formed a spurious track: {len(mixed)} total"
    print(f"[negative] {len(neg)} random SHORTs -> 0 spurious tracks, BE5 clean "
          f"(rms={b['rms_arcsec']:.1f}\")  OK")
    print("BE5 link control PASSED")


if __name__ == "__main__":
    main()
