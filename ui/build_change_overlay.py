#!/usr/bin/env python3
"""ui/build_change_overlay.py — Phase 4 Track B: pre-compute a colored
change-overlay FITS for the 3-layer blink-comparator viewer architecture.

Reads the canonical ZTF *official* difference image (Stage-2 output) and writes
a single-channel *signed* overlay where:
  * pixels with |diff| < NOISE_FLOOR (1 sigma of the diff noise)   -> 0
    (NOT NaN: Aladin v3.8.2 cannot render NaN transparent — its fitsrs WASM
    raster path has NO NaN handling, so a NaN band renders as colormap-at-
    min-cut = black at the layer's alpha = dark grey over the science base,
    NOT transparent. We instead emit 0 and rely on ADDITIVE blending on this
    layer (set via layer.setBlendingConfig(true) in ui/index.html), which
    treats 0 as "add nothing" = effectively transparent to the science base
    underneath).
  * pixels with +NOISE_FLOOR <= diff <= +CEILING (brightened/appeared) -> +value
  * pixels with -CEILING    <= diff <= -NOISE_FLOOR (faded)           -> -value
Track A's `ui/index.html` loads this as an ADDITIVE overlay layer and applies
`colormap:'magma'` + symmetric `setCuts(-CEILING, +CEILING)`: magma is a per-
ceptual map (dark-purple -> red -> orange -> yellow -> white) and the
symmetric cut renders the NEGATIVE side as the cool dark-purple/black lobe
(faded sources) and the POSITIVE side as the warm red/orange/yellow lobe
(brightened sources) — a diverging visual from a single-channel file,
ADDED onto the science base so unchanged sky (the 0 band) lets the base show
through and genuine changes brighten/warm or darken/cool the result.

==============================================================================
FORMAT CHOICE: single-channel signed float32  (NOT a NAXIS3=3 RGB cube)
==============================================================================
Aladin Lite v3's `fitsrs` Rust/WASM FITS core parses 2D image HDUs only.
A full audit of `ui/vendor/aladin/aladin.js` finds:
  * `NAXIS1` / `NAXIS2` referenced; **`NAXIS3` / `naxis3` do NOT appear**
    anywhere in the JS layer (verified: `grep -oiE 'naxis[0-9_]*' aladin.js`
    returns only NAXIS, NAXIS1, NAXIS2, nAxis).
  * `displayFITS(url, opts, cb)` (aladin.js line ~24) does NOT parse FITS
    itself; it farms out to `createImageFITS` then `setOverlayImageLayer`,
    both of which hand the bytes to fitsrs. No multi-channel branch exists.
  * The `RGB` / `rgb` string tokens in aladin.js refer ONLY to pre-tiled
    color HiPS *surveys* (DSScolor, MellengerRGB, eROSITA RGB) and to
    `displayJPG`/`displayPNG` color-tile uploads — never to a 3-axis FITS
    cube. RGB FITS imagery in the Aladin ecosystem is served by a remote
    `fits2HiPS` server endpoint, not a local NAXIS3=3 file.
Therefore a 3D RGB-cube FITS would either fail to load ("Image HDU not
found", the same error bootstrap.sh documents for TPV/RICE) or, at best,
show only its first plane. A *signed single-channel* image with 0-padding-
plus-additive-blending and a diverging colormap is the path that actually
renders — and it reuses the exact `setCuts(-cut,+cut)` + `setColormap`
plumbing the Phase-3 image-fidelity pass already proved on `tan.fits`.
NaN-as-transparent was the original Phase-4 design but Aladin v3.8.2's fitsrs
has no NaN handling, so the noise band now emits 0 instead (paired with
additive blending — see top-of-file docstring).

==============================================================================
WCS: TPV -> TAN reproject (mirrors ui/bootstrap.sh's tan.fits build)
==============================================================================
The source diff is `RA---TPV` (polynomial distortion). fitsrs rejects TPV
with "Image HDU not found"; we copy the same minimal-header rewrite
bootstrap.sh uses — keep the CD matrix + CRVAL/CRPIX, drop the PV1/PV2
polynomial cards, force `CTYPE1/2 = RA---TAN / DEC--TAN`. Sub-arcsecond
accurate across this 0.85 deg field.

==============================================================================
OUTPUT
==============================================================================
  ui/data/fits/change_overlay.fits
    BITPIX = -32  (float32)
    NAXIS  = 2
    NAXIS1 = 3072 (RA axis)
    NAXIS2 = 3080 (Dec axis)
    NaN    where |diff| < NOISE_FLOOR (was transparent — now emitted as 0
           and paired with the diff layer's ADDITIVE blending mode so 0 =
           "add nothing" = effectively transparent to the science base)
    +value where NOISE_FLOOR <= diff <=  CEILING  (positive change)
    -value where -CEILING   <= diff <= -NOISE_FLOOR (negative change)
    ~38 MB on disk  (3080*3072*4 bytes, same footprint as tan.fits)

Robustness: missing source / missing astropy both degrade gracefully
(friendly stderr message + exit 1; bootstrap.sh wraps the call so a failure
logs a warning and the rest of the pipeline runs). No scipy dependency — the
0 FLOOR is the noise control (paired with additive blending), so no Gaussian
pre-blur is wanted (it would starve the faint-change pixels this overlay
exists to surface). Always overwrites OUT (idempotent). Prints nothing to
stdout on failure; the success beacon + a stderr distribution summary on
success lets bootstrap.sh chain it.
"""
import os
import sys

# ---------------------------------------------------------------------------
# Heuristic thresholds — calibrated from the *measured* diff-image noise
# (computed live during development on ztf_20200518187454):
#     median = 0.08,  robust sigma = 5.97,  p99.9 = +43.8,  p0.1 = -103.2
#   NOISE_FLOOR = 6.0   ~= 1 sigma  -> the "no contribution" boundary for the
#                                      additive-blended overlay layer (0 emitted
#                                      here -> additive = add nothing = sky
#                                      base shows through unchanged)
#   CEILING     = 30.0  ~= 5 sigma  -> visual saturation; the catalog overlay
#                                      (catalog-overlay.js, 3-sigma detect)
#                                      already catches the bright end, so the
#                                      overlay just needs to *show* them.
# At 1 sigma the floor leaves ~32% of finite pixels visible as faint "change"
# speckle + the saturated sources; the rest (~68%) is emitted as 0 (no
# contribution to the additive layer — effectively transparent to the base).
NOISE_FLOOR = 6.0
CEILING     = 30.0

# Source: the official ZTF difference image of our 2020 science epoch
# (Stage-2 output, the same file bootstrap.sh reprojects -> tan.fits).
SRC_DIFF = os.path.join(
    "ztfdata", "sci", "2020", "0518", "187454",
    "ztf_20200518187454_000468_zr_c03_o_q2_scimrefdiffimg.fits.fz",
)


def _repo_root():
    """Resolve (repo_root, output_path) honoring a ZTFDATA_DIR override.

    Mirrors ui/build_tracks.py::_repo_root so this works identically from the
    main checkout (where ztfdata/ lives) and from an isolated worktree that
    has no ztfdata/ of its own (bootstrap in the worktree can point ZTFDATA_DIR
    at the canonical tree). The output FITS always lands next to tan.fits in
    ui/data/fits/ beneath the repo that owns THIS script.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    return root


def _resolve_source(root):
    """Find the source diff. Honor ZTFDATA_DIR for worktrees w/o the tree."""
    env_root = os.environ.get("ZTFDATA_DIR")
    candidates = []
    if env_root and os.path.isdir(env_root):
        candidates.append(os.path.join(env_root, "sci", "2020", "0518", "187454",
                                       os.path.basename(SRC_DIFF)))
    candidates.append(os.path.join(root, SRC_DIFF))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def main():
    root = _repo_root()
    out_dir = os.path.join(root, "ui", "data", "fits")
    out = os.path.join(out_dir, "change_overlay.fits")
    src = _resolve_source(root)

    if src is None:
        print(
            "[build_change_overlay] MISSING source diff: %s\n"
            "  Run the Stage-1/2 pipeline first (or set ZTFDATA_DIR to the "
            "canonical ztfdata/ tree if you are in a worktree)." % SRC_DIFF,
            file=sys.stderr,
        )
        return 1

    try:
        from astropy.io import fits
        import numpy as np
    except ImportError:
        print(
            "[build_change_overlay] MISSING astropy/numpy — activate the "
            "project venv (.venv) or `pip install astropy numpy`.",
            file=sys.stderr,
        )
        return 1

    # 1. Load the RICE-compressed diff (HDU 0 is a stub; HDU 1 is the
    #    CompImageHDU that astropy decompresses transparently). Same handling
    #    as ui/bootstrap.sh's tan.fits build.
    with fits.open(src, memmap=False) as hdul:
        compressed = hdul[1]
        data = np.asarray(compressed.data, dtype=np.float32)
        full_hdr = compressed.header

    # 1b. The official diff carries an inherent NaN chip-edge mask (~6% of
    #     pixels — ZTF's own chip mask, NOT our noise-band emission). Aladin
    #     v3.8.2 has no NaN handling, so NaN renders as colormap-at-min-cut at
    #     the layer's alpha (dark grey, NOT transparent) — including here,
    #     where we would smear dark grey across the chip footprint and break
    #     the science base show-through the whole tile is about. Coerce them
    #     to 0 here so they hit the noise-band branch below (|0| < 6) and
    #     emit 0, which under ADDITIVE blending is the same no-op as the rest
    #     of the sky band: the science base shows through unchanged.
    #     (Confirmed during the v3.8.2 NaN-transparency investigation: the
    #     official diff carries ~6% NaN pixels from its chip-edge mask.)
    if np.isnan(data).any() or np.isinf(data).any():
        data = np.where(~np.isfinite(data), 0.0, data).astype(np.float32)

    # 2. NO blur / smoothing. The noise-suppression Gaussian in bootstrap.sh
    #    exists because tan.fits shows the raw diff at a +/-30 cut, where the
    #    single-pixel noise floor reads as speckle AROUND each source. Here the
    #    0 FLOOR is the noise control instead: anything below |diff| < 1 sigma
    #    is emitted as 0 (no contribution to the additive overlay, so the
    #    salt-and-pepper never changes the base layer in the first place). A
    #    pre-blur would be redundant AND it suppresses the real faint-change
    #    pixels we WANT to surface in this overlay (measured: a sigma=1 Gaussian
    #    drops the visible fraction from ~32% to ~0.6%, starving the very
    #    "faint change" speckle this overlay is supposed to show). So we operate
    #    on the raw diff — the thresholds below are calibrated against the
    #    MEASURED un-blurred noise (sigma ~= 6 counts), not a blurred scale.

    # 3. Build the overlay:
    #       |diff| < NOISE_FLOOR  -> 0.0  (noise band: emitted as zero so the
    #                                      ADDITIVE overlay layer adds nothing
    #                                      here -> the science base underneath
    #                                      shows through unchanged. Was NaN in
    #                                      the original Phase-4 design, but
    #                                      Aladin v3.8.2's fitsrs WASM has NO
    #                                      NaN handling — NaN renders as
    #                                      colormap-at-min-cut at the layer's
    #                                      alpha = dark grey over the base,
    #                                      NOT transparent. 0 + additive
    #                                      blending is the correct transparency
    #                                      mechanism here.)
    #       else                  -> clamp(diff, -CEILING, +CEILING)
    #    Preserves the +/- SIGN so the diverging colormap (magma + symmetric
    #    cuts) renders the two lobes in opposite hues (cool-dark vs warm-bright),
    #    ADDED onto the science base by the additive overlay.
    out_data = np.where(
        np.abs(data) < NOISE_FLOOR,
        0.0,
        np.clip(data, -CEILING, CEILING),
    ).astype(np.float32)

    # 4. Write a minimal TPV -> TAN header — the SAME rewrite bootstrap.sh
    #    applies to tan.fits: keep SIMPLE/BITPIX/NAXIS + the CD/CRVAL/CRPIX
    #    astrometry, drop the PV1_/PV2_ polynomial distortion terms, force
    #    CTYPE1/2 to the TAN projection fitsrs accepts. (If we ever diverge
    #    from tan.fits's WCS, the two layers won't pixel-align when the viewer
    #    stacks them — keep this block byte-identical to bootstrap.sh's.)
    clean = fits.Header()
    clean["SIMPLE"] = True
    clean["BITPIX"] = -32
    clean["NAXIS"] = 2
    clean["NAXIS1"] = full_hdr["NAXIS1"]
    clean["NAXIS2"] = full_hdr["NAXIS2"]
    for k in ["CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
              "CD1_1", "CD1_2", "CD2_1", "CD2_2", "EQUINOX", "RADESYS"]:
        if k in full_hdr:
            clean[k] = full_hdr[k]
    clean["CTYPE1"] = "RA---TAN"
    clean["CTYPE2"] = "DEC--TAN"

    # Provenance: record the noise floor + ceiling + the intended blending mode
    # so the viewer (and a future auditor) can tell what these zeros/±values
    # mean. BLENDMOD is the contract with ui/index.html, which calls
    # layer.setBlendingConfig(true) to enable ADDITIVE blending on this layer:
    # 0 = "add nothing" (transparent to the science base), +/-val = the visible
    # warm/cool change added on top of it. (FITS card keys are 8 chars max; the
    # astronomically-conventional BLENDMOD holds the mode string itself.)
    clean["NOISEFLO"] = (NOISE_FLOOR, "noise floor: 1-sigma diff threshold")
    clean["CEILING"] = (CEILING, "ceiling: clip to +/-CEILING (5 sigma)")
    clean["BLENDMOD"] = ("additive", "required layer blending mode (0=no-op)")
    clean.add_comment(
        "Aladin v3.8.2 fitsrs has no NaN transparency; emit 0 in the noise band"
    )
    clean.add_comment(
        "and rely on ADDITIVE layer blending (setBlendingConfig true)."
    )

    # 5. Always overwrite (idempotent). checksum=False + silentfix to match
    #    bootstrap.sh: a float32 array with many 0s + +/-ceiling values can
    #    trip FITS checksum corner cases; we do not want a verify error to
    #    abort the build.
    os.makedirs(out_dir, exist_ok=True)
    hdu = fits.PrimaryHDU(data=out_data, header=clean)
    hdu.writeto(out, overwrite=True, checksum=False, output_verify="silentfix")

    # 6. Success beacon to stdout (bootstrap.sh greps for nothing more — keep
    #    it minimal). The detailed distribution goes to stderr so the bootstrap
    #    build log records it without the success sentinel picking it up by
    #    accident. NOTE the renamed summary lines: NaN is gone (was the original
    #    Phase-4 transparency mechanism; Aladin v3.8.2 has no NaN handling so the
    #    noise band now emits 0 + relies on the diff layer's ADDITIVE blending —
    #    0 = "add nothing" = effectively transparent to the science base).
    finite = np.isfinite(out_data)
    n_fin = int(finite.sum())
    n_zero = int((out_data == 0.0).sum())
    n_nan = int(out_data.size - n_fin)  # should now always be 0
    n_pos = int((out_data > 0).sum())
    n_neg = int((out_data < 0).sum())
    print("change_overlay.fits")
    print(
        "[build_change_overlay] wrote %s  (%.1f MB)\n"
        "    shape=%s  dtype=%s  blendmode=%s\n"
        "    WCS: CTYPE1=%s CTYPE2=%s\n"
        "    zero=%d (%.2f%%) (was NaN, now 0 = no-op additive)\n"
        "    NaN=%d (%.4f%%)  finite=%d (%.2f%%)\n"
        "    +change=%d (%.2f%%)  -change=%d (%.2f%%)\n"
        "    NOISE_FLOOR=%.2f (1 sigma)  CEILING=%.2f (5 sigma)"
        % (
            out, os.path.getsize(out) / 1e6,
            out_data.shape, out_data.dtype, clean["BLENDMOD"],
            clean["CTYPE1"], clean["CTYPE2"],
            n_zero, 100.0 * n_zero / out_data.size,
            n_nan, 100.0 * n_nan / out_data.size,
            n_fin, 100.0 * n_fin / out_data.size,
            n_pos, 100.0 * n_pos / out_data.size,
            n_neg, 100.0 * n_neg / out_data.size,
            NOISE_FLOOR, CEILING,
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
