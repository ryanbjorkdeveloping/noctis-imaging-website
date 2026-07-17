"""Multi-field motion sweep: run_field + streak scoring across many (field, epoch)
targets -> one aggregated table of fast-asteroid (streak) candidates.

The payoff of generalizing run_field: point it at many fields, tap each output for
streaks, collect the SHORT_NEA candidates. force=False + the per-run template cache
make re-runs cheap; a per-target failure is logged, not fatal.
"""

import os
import traceback

from astropy.io import fits
from astropy.table import Table, vstack

from ztf_data.run_field import run_field
from ztf_data.streaks import streaks_from_run
from ztf_data.novelty import annotate_novelty
from ztf_data.paths import OWN_ROOT

STREAK_ROUTES = ("SHORT_NEA_CANDIDATE", "LONG_SATELLITE")


def _obsjd(diff_path):
    """The science exposure's OBSJD, from the diff header (HDU 1 for .fz)."""
    hdu = 1 if str(diff_path).endswith(".fz") else 0
    return float(fits.getheader(str(diff_path), hdu)["OBSJD"])


def sweep_targets(targets, out_path=None, scratch_dir=None, **run_kwargs):
    """Run the full pipeline + streak scoring over a list of targets.

    targets: list of dicts, each {field, ccdid, qid, fid, science_year OR
    science_filefracday}. Returns a table of streak candidates (route in
    STREAK_ROUTES) across all fields, with field/science_filefracday provenance.
    A per-target exception is caught + logged so one bad field can't kill the sweep.
    """
    if out_path is None:
        out_path = os.path.join(OWN_ROOT, "sweep_candidates.ecsv")

    per_field = []
    for i, tgt in enumerate(targets, 1):
        label = f"field {tgt.get('field')} / {tgt.get('science_filefracday') or tgt.get('science_year')}"
        try:
            fr = run_field(**tgt, **run_kwargs)
            cands = streaks_from_run(fr, scratch_dir=scratch_dir)
            streaks = cands[[r in STREAK_ROUTES for r in cands["route"]]] if len(cands) else cands
            if len(streaks):
                # cross-match ONLY the real streak candidates against known fast movers
                annotate_novelty(streaks, _obsjd(fr.diff_path))   # -> is_novel column
            streaks["field"] = tgt.get("field")
            streaks["science_filefracday"] = fr.science_filefracday
            per_field.append(streaks)
            print(f"[{i}/{len(targets)}] {label}: {fr.n_detections} detections, "
                  f"{len(streaks)} streak candidate(s)")
        except Exception:
            print(f"[{i}/{len(targets)}] {label}: FAILED\n{traceback.format_exc()}")

    result = vstack(per_field) if per_field else Table()
    result.write(out_path, format="ascii.ecsv", overwrite=True)
    print(f"\nsweep complete: {len(result)} streak candidate(s) across "
          f"{len(targets)} target(s) -> {out_path}")
    return result


if __name__ == "__main__":
    import json
    import sys

    # targets from a JSON file arg, else a one-target demo (the cached 2020 field)
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            targets = json.load(f)
    else:
        targets = [dict(field=468, ccdid=3, qid=2, fid=2,
                        science_filefracday=20200518187454)]
    sweep_targets(targets)
