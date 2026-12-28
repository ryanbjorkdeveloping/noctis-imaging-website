#!/usr/bin/env bash
# ui/bootstrap.sh — fetch vendored Aladin Lite v3 and copy the showcase
# FITS + catalog into ui/data/. Run ONCE after cloning to make the viewer
# self-contained. Skipped by .gitignore (regenerable).
#
# Usage: bash ui/bootstrap.sh
set -euo pipefail

cd "$(dirname "$0")/.."

# 1. Vendored Aladin Lite v3 (single ~1.8 MB JS file with inlined WASM +
#    tiny companion CSS). Self-contained, no sibling file fetches at runtime.)
mkdir -p ui/vendor/aladin
curl -fLsS -o ui/vendor/aladin/aladin.js https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.js
# The companion CSS is optional (Aladin works without it) and the moving "latest" tag
# sometimes drops it (404 observed 2026-07-28). Best-effort fetch, don't fail the script.
curl -fLsS -o ui/vendor/aladin/aladin.css https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.css || echo "  WARNING: aladin.css 404 (optional, OK to skip)"

# 2. Showcase data (~9 MB FITS + a few KB catalog/verdicts)
DIFF_SRC="ztfdata/sci/2020/0518/187454/ztf_20200518187454_000468_zr_c03_o_q2_scimrefdiffimg.fits.fz"
CAT_SRC="ztfdata/ztf_own_pipeline_data_testing_small_scale/catalog/ztf_20200518187454_stage3_catalog.ecsv"
VER_SRC="ztfdata/ztf_own_pipeline_data_testing_small_scale/stage4_pipeline_verdicts_2020_native.ecsv"

for src in "$DIFF_SRC" "$CAT_SRC" "$VER_SRC"; do
  if [[ ! -f "$src" ]]; then
    echo "MISSING: $src" >&2
    echo "  Run the Stage-1/2/3/4 pipeline first, or edit bootstrap.sh if you moved files." >&2
    exit 1
  fi
done

mkdir -p ui/data/fits ui/data/catalog
# Copy catalogs...
# ...minus the local folder in stamp_path: this file is PUBLISHED, and an absolute path
# leaks the machine's username. The UI only ever reads the basename.
sed -E 's#(^|[ "])/[^ "]*/(src_[pm]1_[0-9]+\.npy)#\1\2#g' "$CAT_SRC" > "ui/data/catalog/$(basename "$CAT_SRC")"
cp "$VER_SRC" ui/data/catalog/

# Decompress the .fits.fz to a plain uncompressed .fits, because Aladin Lite v3's
# `fitsrs` WASM core does NOT decompress fpack/RICE tiled-image-compressed BINTABLE
# extensions (the failure mode is "Image HDU not found in the FITS"). Astropy does
# decompress them transparently (via CompImageHDU.data), so we do the decompression
# ONCE at build time and serve the plain .fits to the browser. Cost: ~38 MB on disk.
#
# ALSO re-project the WCS from the original 'RA---TPV' (polynomial distortion) to
# plain 'RA---TAN' (tangent-plane) — fitsrs rejects the TPV projection with the same
# "Image HDU not found" error (empirically verified). The CD matrix + CRVAL/CRPIX
# are preserved, so the astrometry is sub-arcsecond-accurate across this small
# 0.85 deg field; only the high-order polynomial distortion terms (PV1_1, PV2_1,
# PV1_2, etc.) are dropped. Output written to ui/data/fits/tan.fits (38 MB float32).
DIFF_DST_NAME="tan.fits"
DIFF_DST="ui/data/fits/$DIFF_DST_NAME"
if [[ ! -f "$DIFF_DST" ]] || [[ "$DIFF_SRC" -nt "$DIFF_DST" ]]; then
  # Find a python that has astropy: prefer the main project venv, else fall back to
  # the system python if it has astropy available.
  PY=""
  if [[ -x ".venv/bin/python" ]] && ".venv/bin/python" -c "import astropy" 2>/dev/null; then
    PY=".venv/bin/python"
  elif python3 -c "import astropy" 2>/dev/null; then
    PY="python3"
  else
    echo "MISSING: astropy (needed to decompress .fits.fz). Activate the project venv (.venv) or pip install astropy." >&2
    exit 1
  fi
  echo "Decompressing + reprojection + noise-suppression $DIFF_SRC -> $DIFF_DST (via $PY) ..."
  "$PY" -c "
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
src = '$DIFF_SRC'
out = '$DIFF_DST'
with fits.open(src) as hdul:
    compressed = hdul[1]  # HDU 0 has no data; HDU 1 is the CompImageHDU (RICE_1)
    data = compressed.data
    full_hdr = compressed.header

# Noise suppression: a light Gaussian blur (sigma=1.0) over the diff image.
# Why: the difference-image background is single-pixel noise (sigma ~3). Aladin's
# stretch cut at +/-30 leaves the edge-of-detection pixels (~30-70 counts above
# background) visible as a faint speckle around each real source. A sigma=1
# Gaussian averages each pixel with its 3x3 neighborhood: the noise (random sign)
# averages DOWN by ~5.7x, while the sources (spatially extended) survive. Result
# is the same bright sources on a black sky, but the per-pixel noise floor is
# suppressed before the browser ever sees it. One-time build-time cost (~3 s).
try:
    from scipy.ndimage import gaussian_filter
    data = gaussian_filter(np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
                            sigma=1.0, mode='constant', cval=0.0).astype(data.dtype)
    print('  (Gaussian sigma=1 applied)')
except ImportError:
    print('  WARNING: scipy missing, skipping smoothing (use venv: .venv/bin/python)')

# Build a minimal clean header: required SIMPLE/BITPIX/NAXIS + the WCS keywords
# REPROJECTED from 'RA---TPV' to 'RA---TAN' (drop the PV1/PV2 polynomial cards).
clean = fits.Header()
clean['SIMPLE'] = True
clean['BITPIX'] = -32
clean['NAXIS'] = 2
clean['NAXIS1'] = full_hdr['NAXIS1']
clean['NAXIS2'] = full_hdr['NAXIS2']
for k in ['CTYPE1','CTYPE2','CRVAL1','CRVAL2','CRPIX1','CRPIX2',
          'CD1_1','CD1_2','CD2_1','CD2_2','EQUINOX','RADESYS']:
    if k in full_hdr:
        clean[k] = full_hdr[k]
# Pixel SCALE is load-bearing and used to be silently dropped: the aligned
# frames store scale as PC*/CDELT*, NOT as a CD matrix, so the whitelist above
# copied nothing and every reader fell back to the 1 deg/px default (measured
# 3600 arcsec/px instead of ZTF true 1.0125 arcsec/px). Derive CD from the
# source WCS so scale is written whatever convention the source header used.
# NOTE: this block is a DOUBLE-QUOTED bash string - never use a literal double
# quote in here (an inch mark for arcsec will terminate the string early).
_cd = WCS(full_hdr).pixel_scale_matrix
clean['CD1_1'], clean['CD1_2'] = float(_cd[0][0]), float(_cd[0][1])
clean['CD2_1'], clean['CD2_2'] = float(_cd[1][0]), float(_cd[1][1])
clean['CTYPE1'] = 'RA---TAN'
clean['CTYPE2'] = 'DEC--TAN'
plain = fits.PrimaryHDU(data=data, header=clean)
plain.writeto(out, overwrite=True, checksum=False, output_verify='silentfix')
"
  echo "  -> $(du -h "$DIFF_DST" | cut -f1) written."
else
  echo "  $DIFF_DST up to date."
fi

# 3. Phase 4 Track A — reproject the SCIENCE frame (clean single-epoch sky +
#    stars) and the DEEP TEMPLATE (multi-year co-add, much quieter sky) from
#    'RA---TPV' to 'RA---TAN', mirroring the diff-reproject block above. These
#    become the BASE image layer (science = honest sky + stars) and the
#    optional blink-comparison layer (template = deep co-add).
#
# Phase 5+ (2026-07-29): BOTH the science AND template frames get a
# "strip empty-sky noise" build-time pass in addition to the reproject:
#    1) subtract the local sky median (robust MAD-based sigma-clip) so empty
#       sky pixels are centered at 0;
#    2) hard-clamp the noise floor: pixels within ±2σ of the sky mean are set
#       to 0 (this is the "noise of empty space" removal — gives genuinely
#       black empty space, no speckle);
#    3) keep every pixel above sky+2σ untouched — sources of any real
#       brightness survive with full fidelity (no information loss);
#    4) NaN regions preserved (they render transparent to Aladin).
# Result: displayed sky is pure black; sources ride cleanly above 0 unchanged.
# This is a DISPLAY-BUILD transform, not a re-detection: all downstream
# science (Stage 3 detect on the OFFICIAL diff, not this display FITS) is
# untouched, so accuracy is preserved exactly.
SCI_SRC="ztfdata/aligned/ztf_20180322273264_000468_zr_c03_o_q2_sciimg.fits"
TEMPL_SRC=""
if [[ -f "ztfdata/aligned_deepref/deep_template_multiyear.fits" ]]; then
  TEMPL_SRC="ztfdata/aligned_deepref/deep_template_multiyear.fits"
elif [[ -f "ztfdata/ztf_own_pipeline_data_testing_small_scale/runs/f000468_c03_q2_f2/20200518187454/deep_template.fits" ]]; then
  TEMPL_SRC="ztfdata/ztf_own_pipeline_data_testing_small_scale/runs/f000468_c03_q2_f2/20200518187454/deep_template.fits"
fi

reproject_tpv_to_tan () {
  # $1 = src .fits (HDU0 holds data+header), $2 = dst .fits, $3 = "strip"|"raw"
  local SRC="$1" DST="$2" MODE="${3:-raw}"
  if [[ -z "$SRC" ]] || [[ ! -f "$SRC" ]]; then
    echo "MISSING: $SRC — skipping $DST" >&2
    return 0
  fi
  if [[ -f "$DST" ]] && [[ "$SRC" -nt "$DST" ]]; then :; else
    if [[ -f "$DST" ]]; then
      echo "  $DST up to date."
      return 0
    fi
  fi
  local PY=""
  if [[ -x ".venv/bin/python" ]] && ".venv/bin/python" -c "import astropy" 2>/dev/null; then
    PY=".venv/bin/python"
  elif python3 -c "import astropy" 2>/dev/null; then
    PY="python3"
  else
    echo "MISSING: astropy (needed to reproject TPV->TAN). Activate the project venv (.venv) or pip install astropy." >&2
    return 1
  fi
  echo "Reprojecting$([[ "$MODE" == "strip" ]] && echo " + stripping empty-sky noise") $SRC -> $DST (via $PY) ..."
  "$PY" -c "
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from astropy.stats import mad_std

def sky_estimate(arr, sigma=3.0, maxiters=10):
    # Robust MAD-based sigma clip — manual bypass of astropy's
    # sigma_clipped_stats(stdfunc='mad_std'), which on a star-field with
    # many faint sources + saturated stars returns a miscomputed std ~ the
    # median (because the outlier rejection uses np.std, inflated by outliers,
    # and rejects ~nothing). The manual loop iterates with mad_std as the
    # dispersion measure each step → converges to the true per-pixel sky noise.
    a = arr[np.isfinite(arr)]
    for _ in range(maxiters):
        m = np.median(a)
        s = mad_std(a)
        keep = np.abs(a - m) <= sigma * s
        if (len(a) - int(keep.sum())) == 0: break
        a = a[keep]
    return float(np.median(a)), float(mad_std(a)), int(len(a))

src, out, mode = '$SRC', '$DST', '$MODE'
with fits.open(src) as hdul:
    data = np.asarray(hdul[0].data, dtype=np.float32)
    full_hdr = hdul[0].header

if mode == 'strip':
    sky_mu, sky_sig, _ = sky_estimate(data)
    print(f'  sky_mu={sky_mu:.2f}  sky_sig(mad)={sky_sig:.3f}  (pre-strip)')
    if not np.isfinite(sky_mu) or sky_sig <= 0:
        print('  WARNING: sky estimate invalid — skipping strip (pass-through raw).')
        mode = 'raw'

if mode == 'strip':
    # The noise-suppression transform itself:
    #   1) subtract sky_mu so empty sky centers at 0;
    #   2) clip the +/-2sigma noise band to exactly 0 — removes per-pixel
    #      empty-space speckle, makes empty sky literally black under any colormap;
    #   3) leave everything outside that band (real signal of any sign) intact —
    #      sources of any real brightness survive with full fidelity;
    #   4) preserve NaNs (render transparently in Aladin).
    work = data.copy()
    finite = np.isfinite(work)
    adj = work - sky_mu
    noise_band = finite & (np.abs(adj) <= 2.0 * sky_sig)
    adj[noise_band] = 0.0
    adj[~finite] = np.nan
    clipped = int(noise_band.sum()); total = int(finite.sum())
    print(f'  stripped {clipped:,}/{total:,} ({100*clipped/total if total else 0:.2f}%) noise-band pixels to 0')
    print(f'  post-strip: min={np.nanmin(adj):.1f}  max={np.nanmax(adj):.1f}  median={np.nanmedian(adj):.2f}')
    empty_center = adj[data.shape[0]//2-100:data.shape[0]//2+100, data.shape[1]//2-100:data.shape[1]//2+100]
    empty_finite = empty_center[np.isfinite(empty_center)]
    if empty_finite.size:
        print(f'  center 200x200 sky patch post-strip: {100*(empty_finite==0).mean():.2f}% pixels == 0 (was sky noise)')
    data = adj.astype(np.float32)

clean = fits.Header()
clean['SIMPLE'] = True
clean['BITPIX'] = -32
clean['NAXIS'] = 2
clean['NAXIS1'] = full_hdr['NAXIS1']
clean['NAXIS2'] = full_hdr['NAXIS2']
for k in ['CTYPE1','CTYPE2','CRVAL1','CRVAL2','CRPIX1','CRPIX2',
          'CD1_1','CD1_2','CD2_1','CD2_2','EQUINOX','RADESYS']:
    if k in full_hdr:
        clean[k] = full_hdr[k]
# Pixel SCALE is load-bearing and used to be silently dropped: the aligned
# frames store scale as PC*/CDELT*, NOT as a CD matrix, so the whitelist above
# copied nothing and every reader fell back to the 1 deg/px default (measured
# 3600 arcsec/px instead of ZTF true 1.0125 arcsec/px). Derive CD from the
# source WCS so scale is written whatever convention the source header used.
# NOTE: this block is a DOUBLE-QUOTED bash string - never use a literal double
# quote in here (an inch mark for arcsec will terminate the string early).
_cd = WCS(full_hdr).pixel_scale_matrix
clean['CD1_1'], clean['CD1_2'] = float(_cd[0][0]), float(_cd[0][1])
clean['CD2_1'], clean['CD2_2'] = float(_cd[1][0]), float(_cd[1][1])
clean['CTYPE1'] = 'RA---TAN'
clean['CTYPE2'] = 'DEC--TAN'
if mode == 'strip':
    try:
        clean['SKYMU']  = float(sky_mu)
        clean['SKYSIG'] = float(sky_sig)
        clean['SKYMODE'] = 'strip_n2sig'
    except Exception:
        pass
plain = fits.PrimaryHDU(data=np.ascontiguousarray(data), header=clean)
plain.writeto(out, overwrite=True, checksum=False, output_verify='silentfix')
"
  echo "  -> $(du -h "$DST" | cut -f1) written."
}

reproject_tpv_to_tan "$SCI_SRC" "ui/data/fits/sci_2018_tan.fits" "strip"
reproject_tpv_to_tan "$TEMPL_SRC" "ui/data/fits/template_tan.fits" "strip"

# 4. Phase 4 — pre-computed change-overlay FITS. Single-channel signed float32
#    (NaN=transparent sky, +val=positive change, -val=negative change) that the
#    viewer loads as a colored highlight layer over the science base. Built by
#    ui/build_change_overlay.py from the same ZTF official diff, with the
#    same TPV->TAN WCS rewrite. Non-fatal — viewer falls back to raw tan.fits
#    as the overlay if this build fails.
if [[ -f "ui/build_change_overlay.py" ]]; then
  if [[ -x ".venv/bin/python" ]]; then PY3=".venv/bin/python"; else PY3="$(command -v python3 || true)"; fi
  if [[ -n "$PY3" ]]; then
    echo "Building change-overlay (NaN-transparent + signed changes) ..."
    ( "$PY3" ui/build_change_overlay.py ) \
      || echo "  WARNING: build_change_overlay.py failed — viewer will fall back to raw tan.fits."
  else
    echo "  WARNING: no python found — skipping change-overlay (viewer uses raw tan.fits)."
  fi
fi

# 5. Phase 2 — BE5 recovery overlay truth table (linker track vs JPL Horizons).
#    Non-fatal: the UI works without it (tracks.js silently no-ops if the JSON
#    is missing or has n_detections=0). SKIP_HORIZONS=1 short-circuits the
#    network call if you're offline or want the linker-only truth path.
if [[ -f "ui/build_tracks.py" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PY2=".venv/bin/python"
  else
    PY2="$(command -v python3 || true)"
  fi
  if [[ -n "$PY2" ]]; then
    echo "Building BE5 track + Horizons truth (SKIP_HORIZONS=1 to skip network) ..."
    ( SKIP_HORIZONS="${SKIP_HORIZONS:-0}" "$PY2" ui/build_tracks.py ) \
      || echo "  WARNING: build_tracks.py failed — viewer will run without BE5 overlay."
  else
    echo "  WARNING: no python found — skipping build_tracks.py (viewer runs without BE5 overlay)."
  fi
else
  echo "  ui/build_tracks.py missing — skipping BE5 overlay build."
fi

# 6. Phase 6 — sky-context JSON: named deep-sky objects near the ZTF field
#    (SIMBAD cone search, baked at build time — no live external calls at
#    view time, stays under the strict CSP). Non-fatal: the viewer's sky-
#    context panel silently no-ops + shows its empty-state on a failed bake.
echo "→ Baking sky-context JSON..."
if .venv/bin/python ui/build_sky_context.py 2>&1; then :; else
  echo "  WARN: sky-context bake failed; viewer will show empty sky-context panel (graceful)."
fi

echo "OK. UI assets ready. Start a server:"
echo "  python3 -m http.server 8765 --directory ui"
echo "  open http://localhost:8765/"
