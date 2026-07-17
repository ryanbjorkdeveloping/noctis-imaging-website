"""Novelty filter: is a streak candidate a KNOWN solar-system object, or new?

Cross-matches a candidate's (ra, dec) at the exposure epoch against SkyBoT (IMCCE)
and reports the NEAREST catalogued object + separation + its sky motion. No object
nearby => a NOVEL discovery candidate.

LOAD-BEARING CAVEAT: fast NEOs at close approach (exactly what streaks ARE) can have
SkyBoT positions off by ARCMINUTES when their orbit came from a short arc -- e.g.
2019 BE5 at its own 2019-01-31 discovery is 6' and 6 mag off. So a tight match MISSES
a known fast mover. Report separation + motion; treat a nearby fast mover as
'possibly known, review', not an automatic novel.
"""

from astroquery.imcce import Skybot
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u

SEARCH_RADIUS_ARCMIN = 10.0     # wide: fast movers can sit arcminutes from their catalog spot
KNOWN_TOL_ARCSEC = 30.0         # a tight, confident match to a well-catalogued (slow) object


MIN_STREAK_MOTION_ARCSEC_HR = 1000.0   # streak-capable; slower = point-source main-belt, not our streak


def nearest_known_object(ra, dec, obsjd, search_arcmin=SEARCH_RADIUS_ARCMIN,
                         min_motion=MIN_STREAK_MOTION_ARCSEC_HR):
    """Nearest known FAST mover (motion > min_motion) to (ra, dec) at obsjd:
    (name, sep_arcsec, motion_arcsec_per_hr) or None. A streak matches a fast mover,
    NOT a slow main-belt asteroid that merely happens to fall in the wide cone."""
    pos = SkyCoord(ra * u.deg, dec * u.deg)
    try:
        tbl = Skybot.cone_search(pos, search_arcmin * u.arcmin, Time(obsjd, format="jd"))
    except RuntimeError:
        return None
    if len(tbl) == 0:
        return None
    motions = ((tbl["RA_rate"] ** 2 + tbl["DEC_rate"] ** 2) ** 0.5).value  # arcsec/hr
    fast = motions > min_motion
    if not fast.any():
        return None                       # no known fast mover here -> novel streak
    tblf, motf = tbl[fast], motions[fast]
    seps = pos.separation(SkyCoord(tblf["RA"], tblf["DEC"]))
    i = int(seps.argmin())
    return str(tblf["Name"][i]), float(seps[i].arcsec), float(motf[i])

def annotate_novelty(candidates, obsjd):
    """Add `nearest_known` (name or ""), `nearest_sep_arcsec`, `nearest_motion`, and
    `is_novel` columns. is_novel = nothing catalogued within SEARCH_RADIUS_ARCMIN."""
    names, seps, motions, novel = [], [], [], []
    for row in candidates:
        hit = nearest_known_object(float(row["ra"]), float(row["dec"]), obsjd)
        if hit is None:
            names.append(""); seps.append(-1.0); motions.append(-1.0); novel.append(True)
        else:
            n, s, mo = hit
            names.append(n); seps.append(s); motions.append(mo); novel.append(False)
    candidates["nearest_known"] = names
    candidates["nearest_sep_arcsec"] = seps
    candidates["nearest_motion"] = motions
    candidates["is_novel"] = novel
    return candidates
