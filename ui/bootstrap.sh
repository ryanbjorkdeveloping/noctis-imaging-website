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
# Copy catalogs verbatim.
cp "$CAT_SRC" ui/data/catalog/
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
clean['CTYPE1'] = 'RA---TAN'
clean['CTYPE2'] = 'DEC--TAN'
plain = fits.PrimaryHDU(data=data, header=clean)
plain.writeto(out, overwrite=True, checksum=False, output_verify='silentfix')
"
  echo "  -> $(du -h "$DIFF_DST" | cut -f1) written."
else
  echo "  $DIFF_DST up to date."
fi

# 3. Phase 2 — BE5 recovery overlay truth table (linker track vs JPL Horizons).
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

echo "OK. UI assets ready. Start a server:"
echo "  python3 -m http.server 8765 --directory ui"
echo "  open http://localhost:8765/"
