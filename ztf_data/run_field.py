"""Stage 1-3 orchestrator: one grid cell + science epoch -> catalog + cutouts + diff.

The official diff defines the working grid; the science frame and the deep template
are reprojected ONTO it so a centroid found in the diff is valid in every channel.
The catalog is a pure function of the official diff (detection reads only diff_img),
which is what makes the regression stable across template float jitter.
"""

import datetime
import json
import subprocess
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from ztf_data.paths import run_dir, run_paths
from ztf_data.epochs import query_grid, select_epochs
from ztf_data.fetch import download_epochs, resolve_local, resolve_local_many
from ztf_data.align import load_frames, pick_grid, reproject_to, reproject_one
from ztf_data.template import stack_median, save_template
from ztf_data.detect import (
    load_diff, central_cutout, full_frame_cutout, background_rms, detect_both_signs,
    CUTOUT_SIZE,
)
from ztf_data.measure import (
    measure_catalog, cut_triplets, assign_stamp_ids, write_catalog,
)

SCI_PRODUCT = "sciimg.fits"
DIFF_PRODUCT = "scimrefdiffimg.fits.fz"


@dataclass
class FieldResult:
    run_dir: str
    catalog_path: str
    cutouts_dir: str
    diff_path: str
    template_path: str
    science_filefracday: int
    n_detections: int
    # which region the catalog's centroids live in - streaks.py MUST rebuild the
    # matching diff array or every stamp is cut from the wrong coordinate frame.
    full_frame: bool = False


def _build_template(ref_paths, out_path, force):
    """Deep median template on the sharpest ref frame's grid. Cached unless force."""
    if out_path.exists() and not force:
        return fits.getdata(str(out_path)).astype(float), WCS(fits.getheader(str(out_path)))
    frames = load_frames([str(p) for p in ref_paths])
    grid = pick_grid(frames)
    template = stack_median(reproject_to(frames, grid.wcs, grid.data.shape))
    save_template(template, grid.wcs, str(out_path))
    return template, grid.wcs


def _prep_channel(data, wcs, grid_wcs, grid_shape, size):
    """Reproject onto the diff grid, central cutout, NaN->0. Returns the array."""
    off = reproject_one(data, wcs, grid_wcs, grid_shape)
    return np.nan_to_num(central_cutout(off, size=size).data)


def _write_manifest(path, field, ccdid, qid, fid, plan, n_det, streaks_only=False,
                    full_frame=False, region_shape=None):
    """Params + the exact epoch set -> a run you can attribute and reproduce."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sha = None
    manifest = {
        "field": field, "ccdid": ccdid, "qid": qid, "fid": fid,
        "science_filefracday": int(plan.science["filefracday"]),
        "reference_filefracdays": [int(x) for x in plan.refs["filefracday"]],
        "gap_days": round(plan.gap_days, 2),
        "n_reference": len(plan.refs), "n_detections": n_det,
        # != 0 means a FLAGGED science frame (allowed only via an explicit pin).
        # Motion targets often exist only on bright-sky frames - see query_grid.
        "science_infobits": int(plan.science["infobits"]),
        # streaks_only catalogs carry stamp_path (it IS the row_id contract) but the
        # .npy files were never written - braai on such a run would FileNotFoundError.
        "streaks_only": streaks_only,
        "stamps_written": not streaks_only,
        # detection region: full_frame changes the catalog wholesale (~950 vs 114),
        # so it is recorded here AND keyed into the run dir.
        "full_frame": full_frame,
        "region_shape": list(region_shape) if region_shape is not None else None,
        "git_sha": sha,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def run_field(field=468, ccdid=3, qid=2, fid=2,
              science_filefracday=None, science_year=None,
              ref_years=(2021, 2024), n_ref=40, force=False,
              streaks_only=False, full_frame=False):
    """Query -> select -> download -> template -> diff -> detect -> measure -> cut.

    streaks_only skips the template, the sci/ref channels and the (3,63,63) stamps:
    the motion path reads the diff alone, so ~1.6 GB/field of references buys nothing.
    The catalog is IDENTICAL either way - detection reads only the diff.

    full_frame detects on the whole chip minus a 64px NaN border (8.7x the area of
    the default central-1000) instead of the central crop. Opt-in, and it writes to
    its own run dir, so the regression-locked central-1000 catalog is untouched.
    """
    zq, epochs = query_grid(field, ccdid, qid, fid)
    plan = select_epochs(epochs, science_year=science_year,
                         science_filefracday=science_filefracday,
                         ref_years=ref_years, n_ref=n_ref)
    sci_ffd = int(plan.science["filefracday"])

    rdir = run_dir(field, ccdid, qid, fid, sci_ffd, full_frame=full_frame)
    paths = run_paths(rdir, create=True)

    download_epochs(zq, plan, field, ccdid, qid, force=force, streaks_only=streaks_only)
    diff_path = resolve_local(sci_ffd, DIFF_PRODUCT, field=field, ccdid=ccdid, qid=qid)

    # the official diff defines the grid AND is the sole source of the catalog:
    # detection runs before any template work, so no template can move a detection.
    diff_full, diff_wcs = load_diff(diff_path)
    diff_c = (full_frame_cutout(diff_full, wcs=diff_wcs) if full_frame
              else central_cutout(diff_full, wcs=diff_wcs, size=CUTOUT_SIZE))
    cut_wcs = diff_c.wcs
    # zero-fill for the arrays, but tell photutils where the fakes are: a zero reads
    # as ordinary sky in a diff, so unmasked bad columns depress the local rms.
    nan_mask = np.isnan(diff_c.data)
    diff_img = np.nan_to_num(diff_c.data)

    rms = background_rms(diff_img, mask=nan_mask)
    segm_pos, segm_neg = detect_both_signs(diff_img, rms, mask=nan_mask)
    catalog = measure_catalog(diff_img, segm_pos, segm_neg, rms, cut_wcs)

    if streaks_only:
        template_path = None
        assign_stamp_ids(catalog, diff_img.shape, str(paths["cutouts"]))
    else:
        sci_path = resolve_local(sci_ffd, SCI_PRODUCT, field=field, ccdid=ccdid, qid=qid)
        ref_paths = resolve_local_many([int(x) for x in plan.refs["filefracday"]],
                                       SCI_PRODUCT, field=field, ccdid=ccdid, qid=qid)
        template, tmpl_wcs = _build_template(ref_paths, paths["template"], force)
        with fits.open(sci_path) as h:
            sci_raw, sci_wcs = h[0].data.astype(float), WCS(h[0].header)
        sci_img = _prep_channel(sci_raw, sci_wcs, diff_wcs, diff_full.shape, CUTOUT_SIZE)
        ref_img = _prep_channel(template, tmpl_wcs, diff_wcs, diff_full.shape, CUTOUT_SIZE)
        cut_triplets(catalog, sci_img, ref_img, diff_img, str(paths["cutouts"]))
        template_path = str(paths["template"])

    write_catalog(catalog, str(paths["catalog"]))
    _write_manifest(paths["manifest"], field, ccdid, qid, fid, plan, len(catalog),
                    streaks_only=streaks_only, full_frame=full_frame,
                    region_shape=diff_img.shape)

    return FieldResult(
        run_dir=str(rdir), catalog_path=str(paths["catalog"]),
        cutouts_dir=str(paths["cutouts"]), diff_path=str(diff_path),
        template_path=template_path, science_filefracday=sci_ffd,
        n_detections=len(catalog), full_frame=full_frame,
    )
