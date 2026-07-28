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
cp "$DIFF_SRC" ui/data/fits/
cp "$CAT_SRC" ui/data/catalog/
cp "$VER_SRC" ui/data/catalog/

echo "OK. UI assets ready. Start a server:"
echo "  python3 -m http.server 8765 --directory ui"
echo "  open http://localhost:8765/"
