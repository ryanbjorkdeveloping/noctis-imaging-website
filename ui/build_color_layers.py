#!/usr/bin/env python
"""Build deep, per-filter ZTF stacks on the viewer's common TAN pixel grid.

The DATA half of a Rubin-style color sky viewer: one deep median stack per ZTF
filter (zr, zg) of grid cell field=468 / ccd=3 / q=2, every band landing on the
IDENTICAL pixel grid as ui/data/fits/sci_2018_tan.fits so the browser can
composite them into color without any client-side resampling.

Outputs
    ui/data/fits/deep_r_tan.fits    (zr, fid=2)  - local frames, NO network
    ui/data/fits/deep_g_tan.fits    (zg, fid=1)  - needs IRSA (download)

PHOTOMETRY IS PRESERVED - deliberately.
    ui/bootstrap.sh bakes a "clip the +/-2 sigma noise band to exactly 0" strip
    into sci_2018_tan.fits / template_tan.fits. That makes the sky binary and
    destroys exactly the low-signal background an asinh (Lupton) display stretch
    needs. This script does NOT strip. It keeps the true pixel values and RECORDS
    the measured sky statistics in the header (SKYMU / SKYSIG) so the viewer can
    subtract + stretch at display time, reversibly.

Frames are photometrically rescaled to a common zeropoint (REF_ZP) before
stacking, so a pixel means the same flux in both bands and g-r color is real.

Run from the project root:
    .venv/bin/python ui/build_color_layers.py [--force] [--bands r,g] [-n 30]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: F401,E402  MUST precede any ztfquery import (sets $ZTFDATA + numpy shim)

from astropy.io import fits  # noqa: E402
from astropy.stats import mad_std  # noqa: E402
from astropy.wcs import WCS  # noqa: E402

from ztf_data.align import reproject_one  # noqa: E402
from ztf_data.epochs import query_grid  # noqa: E402
from ztf_data.fetch import _indexes_for, resolve_local  # noqa: E402
from ztf_data.template import stack_median  # noqa: E402

# ---------------------------------------------------------------- constants

FIELD, CCDID, QID = 468, 3, 2

# ZTF filter ids. 1=g (zg), 2=r (zr), 3=i (zi).
BANDS = {
    "r": {"fid": 2, "filter": "zr", "out": "deep_r_tan.fits"},
    "g": {"fid": 1, "filter": "zg", "out": "deep_g_tan.fits"},
}

OUT_DIR = ROOT / "ui" / "data" / "fits"

# The grid reference the viewer already serves. Every layer must match its shape
# and pixel frame or the overlays (catalog markers, change_overlay) drift.
GRID_REF = OUT_DIR / "sci_2018_tan.fits"

# Where those pixels actually came from. sci_2018_tan.fits is this frame with its
# CTYPE rewritten TPV->TAN by bootstrap.sh, so this header carries the COMPLETE
# WCS (PC + CDELT) that the rewritten one dropped. Reprojecting onto THIS wcs
# puts our stacks in exactly sci_2018_tan.fits's pixel frame.
GRID_SRC = ROOT / "ztfdata" / "aligned" / "ztf_20180322273264_000468_zr_c03_o_q2_sciimg.fits"

# Common photometric zeropoint. ZTF sciimg pixels are DN with a per-frame MAGZP;
# stacking without rescaling medians together different flux scales, and mixing
# bands then gives a meaningless color. 26.0 is near the ZTF median MAGZP (~25.8)
# so the rescale factors stay close to 1.
REF_ZP = 26.0

DEFAULT_N_FRAMES = 30

# IRSA has been intermittently serving an HTML error page instead of a metadata
# table (surfaces as KeyError: 'obsjd' inside query_grid). Treat as transient.
QUERY_RETRIES = 4
QUERY_BACKOFF_S = (0, 60, 120, 240)


class IRSAUnavailable(RuntimeError):
    """IRSA did not return a usable metadata table after retrying."""


# ---------------------------------------------------------------- helpers


def log(msg):
    print(msg, flush=True)


def sky_estimate(arr, sigma=3.0, maxiters=10):
    """Robust (sky_mu, sky_sigma, n_pixels) via a MANUAL MAD sigma-clip.

    Lifted from ui/bootstrap.sh, and the manual loop is load-bearing: astropy's
    sigma_clipped_stats(stdfunc='mad_std') returns a garbage std (~= the median)
    on a star field, because its inner rejection still uses np.std - which the
    saturated stars inflate so far that nothing is ever rejected. Iterating with
    mad_std as the dispersion measure converges to the true per-pixel sky noise
    (measured 383.84 / 7.685 for the r-band 2018 science frame).
    """
    a = arr[np.isfinite(arr)]
    for _ in range(maxiters):
        m = np.median(a)
        s = mad_std(a)
        keep = np.abs(a - m) <= sigma * s
        if (len(a) - int(keep.sum())) == 0:
            break
        a = a[keep]
    return float(np.median(a)), float(mad_std(a)), int(len(a))


def load_grid():
    """(grid_wcs, shape, tan_header_cards) for the viewer's common pixel grid.

    grid_wcs is the TRUE (TPV) astrometry of those pixels; the header we WRITE
    is labelled TAN with the polynomial terms dropped - the same approximation
    bootstrap.sh applies to every layer it bakes (sub-arcsecond over this 0.85
    deg field, and Aladin's fitsrs core rejects TPV outright). Staying on that
    convention is what keeps our stacks registered with the existing layers.
    """
    if not GRID_SRC.exists():
        raise FileNotFoundError(
            f"grid source missing: {GRID_SRC}\n"
            "  It is the Stage-1 aligned 2018 science frame; run the Stage-1 notebook "
            "or bootstrap.sh first."
        )
    hdr = fits.getheader(GRID_SRC)
    wcs = WCS(hdr)
    shape = (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))

    # CD = PC * CDELT, the complete scale bootstrap.sh's CD-only key whitelist drops.
    cd = wcs.pixel_scale_matrix
    cards = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": float(hdr["CRVAL1"]),
        "CRVAL2": float(hdr["CRVAL2"]),
        "CRPIX1": float(hdr["CRPIX1"]),
        "CRPIX2": float(hdr["CRPIX2"]),
        "CD1_1": float(cd[0, 0]),
        "CD1_2": float(cd[0, 1]),
        "CD2_1": float(cd[1, 0]),
        "CD2_2": float(cd[1, 1]),
        "RADESYS": str(hdr.get("RADESYS", "ICRS")).strip(),
    }
    return wcs, shape, cards


def query_grid_retrying(fid, retries=QUERY_RETRIES):
    """query_grid with backoff. IRSA outages are transient; do not tight-loop."""
    last = None
    for attempt in range(retries):
        wait = QUERY_BACKOFF_S[min(attempt, len(QUERY_BACKOFF_S) - 1)]
        if wait:
            log(f"    IRSA retry {attempt + 1}/{retries} in {wait}s ...")
            time.sleep(wait)
        try:
            return query_grid(FIELD, CCDID, QID, fid)
        except Exception as exc:  # KeyError('obsjd') when IRSA serves an HTML error page
            last = exc
            log(f"    IRSA attempt {attempt + 1} failed: {type(exc).__name__}: {exc}")
    raise IRSAUnavailable(f"{type(last).__name__}: {last}")


def local_frames(fid, n_frames):
    """The n_frames sharpest CLEAN local sciimg for this band. NO network.

    Selection reads SEEING / INFOBITS / FILTERID straight out of each header, so
    the r band never needs IRSA. Sharpest-first is the same bar epochs.py uses
    for a reference stack; INFOBITS==0 is the reference-quality bar, which IS the
    right bar here (this is a deep co-add, not a motion science frame).
    """
    paths = sorted((ROOT / "ztfdata" / "sci").glob("**/*sciimg.fits"))
    rows = []
    for p in paths:
        h = fits.getheader(p)
        if int(h.get("FILTERID", -1)) != fid:
            continue
        if int(h.get("FIELDID", -1)) != FIELD or int(h.get("CCDID", -1)) != CCDID:
            continue
        if int(h.get("QID", -1)) != QID:
            continue
        if int(h.get("INFOBITS", 1)) != 0:
            continue
        seeing = h.get("SEEING")
        if seeing is None:
            continue
        rows.append((float(seeing), p))
    rows.sort(key=lambda r: (r[0], str(r[1])))  # deterministic: seeing, then name
    return [p for _, p in rows[:n_frames]]


def download_band(fid, n_frames):
    """Query IRSA, download the n_frames sharpest clean epochs, return their paths."""
    log(f"    querying IRSA (field={FIELD} ccd={CCDID} q={QID} fid={fid}) ...")
    zq, epochs = query_grid_retrying(fid)
    clean = epochs[epochs["is_clean"]]
    log(f"    {len(epochs)} epochs, {len(clean)} clean")
    if len(clean) < n_frames:
        raise IRSAUnavailable(f"only {len(clean)} clean epochs, need {n_frames}")

    pick = clean.sort_values(["seeing", "filefracday"], kind="mergesort").head(n_frames)
    ffds = [int(x) for x in pick["filefracday"]]
    log(f"    selected {len(ffds)} epochs, seeing "
        f"{pick['seeing'].min():.2f}-{pick['seeing'].max():.2f}\"")

    def on_disk():
        """(paths that resolved, filefracdays that did not)."""
        got, miss = [], []
        for ffd in ffds:
            try:
                got.append(resolve_local(ffd, "sciimg.fits",
                                         field=FIELD, ccdid=CCDID, qid=QID))
            except FileNotFoundError:
                miss.append(ffd)
        return got, miss

    # Two passes: individual epochs occasionally fail to land (IRSA hiccup, or a
    # metatable row with no served file). Retry the stragglers once, then stack
    # whatever DID arrive rather than throwing away 28 good frames over 2 misses.
    for attempt in (1, 2):
        got, miss = on_disk()
        if not miss:
            break
        log(f"    pass {attempt}: downloading {len(miss)} sciimg "
            f"(~{len(miss) * 38} MB) ...")
        zq.download_data("sciimg.fits", indexes=_indexes_for(zq.metatable, miss),
                         show_progress=True, nprocess=1)
    got, miss = on_disk()

    if miss:
        log(f"    WARNING: {len(miss)} epoch(s) never downloaded: {miss}")
    floor = max(10, n_frames // 2)
    if len(got) < floor:
        raise IRSAUnavailable(
            f"only {len(got)}/{n_frames} frames downloaded (need >= {floor})")
    log(f"    {len(got)}/{n_frames} frames on disk")
    return got


def stack_band(paths, grid_wcs, shape):
    """Reproject each frame onto the grid, rescale to REF_ZP, median-stack.

    Streams one frame at a time (open -> reproject -> float32 -> drop the float64
    original) rather than align.load_frames, which holds every frame's float64
    data at once (~75 MB each; 30 frames would be 2.3 GB before reprojection even
    starts). The reprojection itself is align.reproject_one, unchanged.
    """
    aligned, seeings = [], []
    for i, p in enumerate(paths, 1):
        with fits.open(p) as hdul:
            hdr = hdul[0].header
            data = hdul[0].data.astype(float)
        # Common zeropoint: DN_scaled = DN * 10^(0.4*(REF_ZP - MAGZP)).
        magzp = hdr.get("MAGZP")
        if magzp is not None:
            data *= 10.0 ** (0.4 * (REF_ZP - float(magzp)))
        seeings.append(float(hdr["SEEING"]))
        arr = reproject_one(data, WCS(hdr), grid_wcs, shape).astype(np.float32)
        del data
        aligned.append(arr)
        log(f"    [{i}/{len(paths)}] {p.name}  seeing={seeings[-1]:.2f}\"")

    log(f"    median-stacking {len(aligned)} frames ...")
    stack = stack_median(aligned).astype(np.float32)
    del aligned
    return stack, (min(seeings), max(seeings))


# Border to NaN-mask off every stacked band. Stack coverage thins toward the
# frame edge (fewer contributing epochs after reprojection), leaving a bright
# rim: MEASURED on the first build as 97 bad columns on the right and 21 bad
# rows at the bottom of the r-band stack (median ~790 vs a 255 sky, i.e. ~3x
# background), which rendered as a glowing orange band down the edge of the
# viewer. 128 covers the worst measured case with margin. NaN, not a crop, so
# every band keeps the shared pixel grid; Aladin renders NaN transparent.
EDGE_MASK_PX = 128


def write_fits(stack, cards, out_path, band, n_frames, seeing_range):
    """Write float32 + the grid WCS + measured sky stats. Temp file, then rename."""
    b = EDGE_MASK_PX
    if b:
        stack = stack.copy()
        stack[:b, :] = np.nan
        stack[-b:, :] = np.nan
        stack[:, :b] = np.nan
        stack[:, -b:] = np.nan
    sky_mu, sky_sig, n_sky = sky_estimate(stack)
    log(f"    SKYMU={sky_mu:.3f}  SKYSIG={sky_sig:.3f}  ({n_sky:,} sky pixels)")

    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = stack.shape[1]
    hdr["NAXIS2"] = stack.shape[0]
    for k, v in cards.items():
        hdr[k] = v
    hdr["FILTER"] = (BANDS[band]["filter"], "ZTF filter of this stack")
    hdr["NFRAMES"] = (n_frames, "epochs median-stacked")
    hdr["SKYMU"] = (sky_mu, "robust sky level, NOT subtracted")
    hdr["SKYSIG"] = (sky_sig, "robust per-pixel sky noise (mad_std)")
    hdr["SKYMODE"] = ("measured", "photometry preserved, NOT stripped")
    hdr["EDGEMASK"] = (EDGE_MASK_PX, "px border NaN-masked: thin stack coverage")
    hdr["MAGZP"] = (REF_ZP, "common zeropoint all frames were rescaled to")
    hdr["SEEMIN"] = (seeing_range[0], "best seeing in stack [arcsec]")
    hdr["SEEMAX"] = (seeing_range[1], "worst seeing in stack [arcsec]")
    hdr["ZTFFIELD"] = (FIELD, "ZTF field")
    hdr["ZTFCCD"] = (CCDID, "ZTF ccdid")
    hdr["ZTFQID"] = (QID, "ZTF quadrant id")

    tmp = out_path.with_suffix(".fits.tmp")
    try:
        fits.PrimaryHDU(data=np.ascontiguousarray(stack), header=hdr).writeto(
            tmp, overwrite=True, checksum=False, output_verify="silentfix")
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log(f"    -> {out_path}  {stack.shape}  {stack.dtype}  "
        f"({out_path.stat().st_size / 1e6:.0f} MB)")
    return sky_mu, sky_sig


def verify(out_path):
    """Fail loudly unless the output is float32 on GRID_REF's shape + pixel frame."""
    if not GRID_REF.exists():
        log(f"  WARNING: {GRID_REF.name} absent - cannot verify grid match.")
        return
    ref, got = fits.getheader(GRID_REF), fits.getheader(out_path)

    bad = []
    if (got["NAXIS1"], got["NAXIS2"]) != (ref["NAXIS1"], ref["NAXIS2"]):
        bad.append(f"shape {got['NAXIS1']}x{got['NAXIS2']} != "
                   f"{ref['NAXIS1']}x{ref['NAXIS2']}")
    if int(got["BITPIX"]) != -32:
        bad.append(f"BITPIX {got['BITPIX']} != -32 (not float32)")
    for k in ("CTYPE1", "CTYPE2"):
        if str(got[k]).strip() != str(ref[k]).strip():
            bad.append(f"{k} {got[k]!r} != {ref[k]!r}")
    for k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2"):
        if abs(float(got[k]) - float(ref[k])) > 1e-9:
            bad.append(f"{k} {got[k]} != {ref[k]}")
    if bad:
        raise AssertionError(f"{out_path.name} does not match {GRID_REF.name}: "
                             + "; ".join(bad))

    if "CD1_1" not in ref and "CDELT1" not in ref and "PC1_1" not in ref:
        log(f"  NOTE: {GRID_REF.name} carries NO pixel-scale cards (no CD/CDELT/PC), so a "
            "reader defaults to 1 deg/pixel.")
        log("        Pre-existing bootstrap.sh bug: reproject_tpv_to_tan's key whitelist "
            "copies CD1_1..CD2_2, but the")
        log("        aligned frames store scale as PC1_1..PC2_2 + CDELT1/2, so it copies "
            "nothing. Our stacks carry the")
        log("        correct CD matrix. Adding PC/CDELT (or CD) to that whitelist makes "
            "every layer agree.")
    log(f"  verified: {out_path.name} float32, {got['NAXIS1']}x{got['NAXIS2']}, "
        f"pixel frame matches {GRID_REF.name}")


# ---------------------------------------------------------------- driver


def build(band, n_frames, force):
    spec = BANDS[band]
    out_path = OUT_DIR / spec["out"]
    log(f"\n=== {band}-band ({spec['filter']}, fid={spec['fid']}) -> {out_path.name} ===")

    if out_path.exists() and not force:
        log(f"  {out_path.name} exists - skipping (--force to rebuild)")
        verify(out_path)
        return "skipped"

    grid_wcs, shape, cards = load_grid()

    paths = local_frames(spec["fid"], n_frames)
    log(f"  {len(paths)} usable local {spec['filter']} frames")
    if len(paths) < n_frames:
        if band == "r":
            if not paths:
                raise RuntimeError("no local r-band sciimg found - nothing to stack")
            log(f"  only {len(paths)} local frames; stacking those (no download needed)")
        else:
            log(f"  need {n_frames}, have {len(paths)} locally -> going to IRSA")
            paths = download_band(spec["fid"], n_frames)

    stack, seeing_range = stack_band(paths, grid_wcs, shape)
    write_fits(stack, cards, out_path, band, len(paths), seeing_range)
    del stack
    verify(out_path)
    return "built"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bands", default="r,g", help="comma list of bands (default r,g)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the output exists")
    ap.add_argument("-n", "--n-frames", type=int, default=DEFAULT_N_FRAMES,
                    help=f"epochs to stack per band (default {DEFAULT_N_FRAMES})")
    args = ap.parse_args()

    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    unknown = [b for b in bands if b not in BANDS]
    if unknown:
        ap.error(f"unknown band(s) {unknown}; choose from {sorted(BANDS)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"grid reference : {GRID_REF}")
    log(f"grid source    : {GRID_SRC}")
    log(f"frames per band: {args.n_frames}   common zeropoint: {REF_ZP}")

    status, failed = {}, False
    for band in bands:
        try:
            status[band] = build(band, args.n_frames, args.force)
        except IRSAUnavailable as exc:
            # A missing file is a correct outcome. A fabricated one is not.
            log(f"\n  IRSA UNAVAILABLE for {band}-band: {exc}")
            log(f"  No {BANDS[band]['out']} written. Re-run this script when IRSA "
                "recovers; nothing else is affected.")
            status[band] = "unavailable (IRSA)"
        except Exception as exc:
            log(f"\n  FAILED {band}-band: {type(exc).__name__}: {exc}")
            status[band] = f"failed ({type(exc).__name__})"
            failed = True

    log("\n=== summary ===")
    for band in bands:
        log(f"  {band}: {status.get(band, 'not run')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
