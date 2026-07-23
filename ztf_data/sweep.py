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
from ztf_data.novelty import annotate_novelty, annotate_track_novelty
from ztf_data.link import link_from_candidates
from ztf_data.night import enumerate_night, night_targets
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

    # LINK the per-detection candidates into tracks - the discovery-grade output. One
    # row per MOVING OBJECT with a measured motion vector, so novelty matches position
    # AND rate (far more specific than the per-detection nearest-fast-mover check).
    # Needs the time/direction columns streaks_from_run emits; older runs lack them.
    tracks = Table()
    if len(result) and {"obsjd", "streak_pa"} <= set(result.colnames):
        tracks = link_from_candidates(result)
        if len(tracks):
            annotate_track_novelty(tracks)
        tracks_path = os.path.join(os.path.dirname(out_path), "tracks.ecsv")
        tracks.write(tracks_path, format="ascii.ecsv", overwrite=True)
        n_novel = int(sum(tracks["is_novel"])) if len(tracks) else 0
        print(f"linked: {len(tracks)} track(s) ({n_novel} novel) -> {tracks_path}")
    return result, tracks


def sweep_night(date, ra_range=None, dec_range=None, fields=None, fid=2,
                ut_hour_range=None, max_targets=200, streaks_only=True, full_frame=True,
                out_path=None, scratch_dir=None):
    """Discovery in one call: enumerate a night's exposures in a sky region, sweep them
    for streaks, link into tracks. Returns (candidates, tracks); tracks.ecsv carries
    is_novel. This is the hand-list-free front end - the caller names a NIGHT and a BOX,
    not a target list.

    max_targets caps how many exposures are swept (they run SERIALLY at ~45 s each, so a
    full night+region of ~1000s would take hours). It is a GUARD, not a science cut: raise
    it deliberately, or narrow the region/field list. Exposures are swept EARLIEST-FIRST
    (enumerate_night sorts by obsjd), so a capped run still covers one contiguous time
    slice - the shape a mover actually traverses - rather than a scattered sample.

    full_frame + streaks_only default True: the discovery configuration (8.7x the sky per
    exposure, and the diff-only path that skips the 1.6 GB reference download per field).
    """
    table = enumerate_night(date, ra_range=ra_range, dec_range=dec_range,
                            fields=fields, fid=fid, ut_hour_range=ut_hour_range)
    if max_targets is not None and len(table) > max_targets:
        print(f"night has {len(table)} exposures in region; capping to the first "
              f"{max_targets} by time (raise max_targets or narrow the region to cover more)")
        table = table[:max_targets]
    targets = night_targets(table)
    print(f"sweeping {len(targets)} exposure(s) for {date}...")
    return sweep_targets(targets, out_path=out_path, scratch_dir=scratch_dir,
                         streaks_only=streaks_only, full_frame=full_frame)


if __name__ == "__main__":
    import json
    import sys

    # `python -m ztf_data.sweep night 2019-01-31 120 127 13 17` -> sweep_night; or a
    # targets JSON path -> sweep_targets; or no arg -> the cached 2020 one-target demo.
    if len(sys.argv) > 2 and sys.argv[1] == "night":
        date = sys.argv[2]
        box = [float(x) for x in sys.argv[3:7]] if len(sys.argv) >= 7 else [None] * 4
        sweep_night(date, ra_range=box[:2] if box[0] is not None else None,
                    dec_range=box[2:] if box[2] is not None else None)
    elif len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            targets = json.load(f)
        sweep_targets(targets)
    else:
        targets = [dict(field=468, ccdid=3, qid=2, fid=2,
                        science_filefracday=20200518187454)]
        sweep_targets(targets)
