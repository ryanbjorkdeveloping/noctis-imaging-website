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
# ONCE at build time and serve the plain .fits to the browser. Cost: ~38 MB on disk,
# native float32 (3080x3072) with WCS in the PRIMARY HDU.
DIFF_DST_NAME="ztf_20200518187454_000468_zr_c03_o_q2_scimrefdiffimg.fits"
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
  echo "Decompressing $DIFF_SRC -> $DIFF_DST (via $PY) ..."
  "$PY" -c "
from astropy.io import fits
src = '$DIFF_SRC'
out = '$DIFF_DST'
with fits.open(src) as hdul:
    compressed = hdul[1]  # HDU 0 has no data; HDU 1 is the CompImageHDU (RICE_1)
    data = compressed.data
    hdr = compressed.header
    plain = fits.PrimaryHDU(data=data, header=hdr)
    plain.header.set('SIMPLE', True, before='BITPIX')
    plain.writeto(out, overwrite=True, checksum=False)
"
  echo "  -> $(du -h "$DIFF_DST" | cut -f1) written."
else
  echo "  $DIFF_DST up to date."
fi

echo "OK. UI assets ready. Start a server:"
echo "  python3 -m http.server 8765 --directory ui"
echo "  open http://localhost:8765/"
