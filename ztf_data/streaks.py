"""Stage-4 motion feeder: a run_field output -> fast-asteroid (streak) candidates.

Cuts 144x144 stamps from the DIFF ONLY (never sci/ref) and scores them through
DeepStreaks - so this discovery path is NOT blocked by the registration dipole
that limits the point-source (braai) path. The scorer itself lives in
ztf_classification/pipeline.py and is reused as-is; this module is the bridge.
"""

import numpy as np

from ztf_data.detect import load_diff, central_cutout, CUTOUT_SIZE


def reconstruct_diff_img(diff_path):
    """Re-derive the central-CUTOUT_SIZE diff array run_field detected on.

    run_field returns only diff_path, but streak stamps must be cut from the SAME
    1000x1000 frame the catalog centroids live in. Same load_diff (.fz->HDU1) +
    central_cutout + nan_to_num => byte-identical to run_field's internal diff_img.
    """
    diff_full, diff_wcs = load_diff(diff_path)
    return np.nan_to_num(central_cutout(diff_full, size=CUTOUT_SIZE).data)

import os

from astropy.table import Table

from ztf_classification.pipeline import build_streak_batch, run_streak_subprocess

CANDIDATE_COLUMNS = ["row_id", "ra", "dec", "elongation", "route",
                     "rb_pass", "kd_pass", "sl_short"]


def _row_id(stamp_path):
    """Stamp basename without extension = the join key (matches pipeline.py)."""
    return os.path.splitext(os.path.basename(str(stamp_path)))[0]


def find_streak_candidates(catalog, diff_img, scratch_dir, elong_thresh=1.5):
    """Score the catalog's elongated detections through DeepStreaks -> candidates table.

    Reuses pipeline.build_streak_batch (cut 144x144 dark-on-gray) + run_streak_subprocess
    (.venv_streaks cascade). One row per elongated, non-edge detection, with its route.
    0 elongated -> empty table (build_streak_batch's np.stack crashes on an empty list).
    """
    results = [
        {"row_id": _row_id(r["stamp_path"]),
         "elongation": float(r["elongation"]),
         "on_edge": bool(r["on_edge"])}
        for r in catalog
    ]
    qualifying = [r for r in results if r["elongation"] > elong_thresh and not r["on_edge"]]
    if not qualifying:
        return Table(names=CANDIDATE_COLUMNS,
                     dtype=[str, float, float, float, str, bool, bool, bool])

    batch, ids = build_streak_batch(results, catalog, diff_img, elong_thresh=elong_thresh)
    routes = run_streak_subprocess(batch, ids, scratch_dir)

    by_id = {_row_id(r["stamp_path"]): r for r in catalog}
    rows = []
    for rid in ids:
        crow, d = by_id[rid], routes[rid]
        rows.append((rid, float(crow["ra"]), float(crow["dec"]),
                     float(crow["elongation"]), d["route"],
                     bool(d["rb_pass"]), bool(d["kd_pass"]), bool(d["sl_short"])))
    return Table(rows=rows, names=CANDIDATE_COLUMNS)


def streaks_from_run(field_result, scratch_dir=None):
    """Full per-run pass: load catalog + re-derive diff, score, write streak_candidates.ecsv."""
    cat = Table.read(field_result.catalog_path)
    diff_img = reconstruct_diff_img(field_result.diff_path)
    if scratch_dir is None:
        scratch_dir = os.path.join(field_result.run_dir, "streak_scratch")
    table = find_streak_candidates(cat, diff_img, scratch_dir)
    table.write(os.path.join(field_result.run_dir, "streak_candidates.ecsv"),
                format="ascii.ecsv", overwrite=True)
    return table
