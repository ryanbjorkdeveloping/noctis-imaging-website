"""Stage 1 (epoch selection): query one ZTF grid cell, choose science + reference epochs.

filefracday IS the filename stamp (ztf_<filefracday>_...) - the primary key threaded
end to end. NEVER reconstruct it from obsjd: JD rolls at noon, MJD at midnight, and
ZTF's fracday follows MJD, so obsjd%1 does NOT equal the stamp.
"""

from collections import namedtuple

import numpy as np
from astropy.time import Time
from ztfquery import query

# self-subtraction guards - correctness, NOT knobs. SEARCH filters which science
# candidates are acceptable (every ref must be this far away); MIN is an independent
# final assert. Keep BOTH: the guard must stay independent of the filter or it checks
# nothing. Loosening either silently reintroduces self-subtraction - INVISIBLE in output.
SEARCH_GAP_DAYS = 120
MIN_GAP_DAYS = 60

EpochPlan = namedtuple("EpochPlan", "science refs gap_days")


class EpochSelectionError(RuntimeError):
    """No valid science/reference split (asserts vanish under -O; raise instead)."""


def query_grid(field, ccdid, qid, fid, radec=(150.0, 2.0), box=0.01):
    """One grid cell -> (zquery, clean-epoch table). infobits==0, 'year' attached.

    Returns the zquery too: fetch.py reuses it to download_data by row index.
    """
    zq = query.ZTFQuery()
    zq.load_metadata(
        radec=list(radec), size=box,
        sql_query=f"fid={fid} AND field={field} AND ccdid={ccdid} AND qid={qid}",
    )
    clean = zq.metatable[zq.metatable["infobits"] == 0].copy()
    clean["year"] = Time(clean["obsjd"].values, format="jd").to_value("decimalyear").astype(int)
    return zq, clean


def _by_sharpness(df):
    """Sharpest-first, DETERMINISTICALLY. Default quicksort is unstable -> a tie at
    the n_ref boundary flips the template. mergesort + filefracday tiebreak fixes it."""
    return df.sort_values(["seeing", "filefracday"], kind="mergesort")


def select_epochs(clean, science_year=None, science_filefracday=None,
                  ref_years=(2021, 2024), n_ref=40):
    """1 science + n_ref reference epochs.

    Reference = n_ref sharpest epochs in [ref_years], EXCLUDING the science year
    (self-sub guard, enforced here). Science = pinned filefracday, else the sharpest
    frame in science_year sitting > SEARCH_GAP_DAYS from every reference epoch.
    """
    lo, hi = ref_years

    if science_filefracday is not None:
        hit = clean[clean["filefracday"] == int(science_filefracday)]
        if len(hit) == 0:
            raise EpochSelectionError(f"science filefracday {science_filefracday} not in grid")
        science = hit.iloc[0]
        sci_year = int(science["year"])
    elif science_year is not None:
        sci_year, science = science_year, None   # science picked below
    else:
        raise EpochSelectionError("give science_filefracday or science_year")

    pool = clean[(clean["year"] >= lo) & (clean["year"] <= hi) & (clean["year"] != sci_year)]
    refs = _by_sharpness(pool).head(n_ref).reset_index(drop=True)
    if len(refs) < n_ref:
        raise EpochSelectionError(f"only {len(refs)} reference epochs, need {n_ref}")

    if science is None:
        for _, cand in _by_sharpness(clean[clean["year"] == sci_year]).iterrows():
            if np.abs(refs["obsjd"].values - cand["obsjd"]).min() > SEARCH_GAP_DAYS:
                science = cand
                break
        if science is None:
            raise EpochSelectionError(f"no {sci_year} frame >{SEARCH_GAP_DAYS}d from all refs")

    gap = float(np.abs(refs["obsjd"].values - science["obsjd"]).min())
    if gap <= MIN_GAP_DAYS:
        raise EpochSelectionError(f"closest ref {gap:.0f}d from science (guard >{MIN_GAP_DAYS})")

    return EpochPlan(science=science, refs=refs, gap_days=gap)
