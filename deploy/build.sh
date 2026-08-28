#!/usr/bin/env bash
# Assemble dist/ = exactly what gets published. Used as the Cloudflare Pages
# build command; run it locally to see precisely what would go live.
#
# Deliberately does NOT copy the repo root: a root deploy would publish
# ztf_data/*.py, the notebooks and the planning .md files at
# noctisimaging.com/... . Those are research source, not the website. Add a
# line below if you decide you WANT any of them public.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"

rm -rf "$DIST"; mkdir -p "$DIST"

# --- the site ---------------------------------------------------------------
cp -R "$ROOT/showcase" "$DIST/showcase"
# Every shared root asset. GLOB, not a hand-list: a new site-*.css/js that is
# not copied here 404s in production while looking perfect locally.
cp    "$ROOT"/site-*.css "$ROOT"/site-*.js "$DIST/"

# ui/, minus the 3.4 GB of data (that lives in R2 -- see deploy/README.md)
mkdir -p "$DIST/ui"
find "$ROOT/ui" -maxdepth 1 -type f \( -name '*.html' -o -name '*.js' -o -name '*.css' \) \
  -exec cp {} "$DIST/ui/" \;
[ -d "$ROOT/ui/guide-img" ] && cp -R "$ROOT/ui/guide-img" "$DIST/ui/guide-img"

# Aladin Lite. ui/vendor/ is gitignored, so on Pages this only exists if it was
# force-added (git add -f ui/vendor/aladin/aladin.js). Fail LOUDLY if missing --
# a silent skip ships a site where every Aladin page is blank.
if [ -f "$ROOT/ui/vendor/aladin/aladin.js" ]; then
  mkdir -p "$DIST/ui/vendor/aladin"
  cp "$ROOT/ui/vendor/aladin/aladin.js" "$DIST/ui/vendor/aladin/"
else
  echo "FATAL: ui/vendor/aladin/aladin.js missing." >&2
  echo "       git add -f ui/vendor/aladin/aladin.js && commit, or run ui/bootstrap.sh" >&2
  exit 1
fi

# --- guard ------------------------------------------------------------------
# ui/data/ must never enter the deploy: 112k files blows Pages' 20,000-file cap
# and the deploy would fail after a long upload.
if [ -e "$DIST/ui/data" ]; then echo "FATAL: ui/data leaked into dist/" >&2; exit 1; fi

# root index -> the showcase homepage
cat > "$DIST/index.html" <<'HTML'
<!doctype html><meta charset="utf-8">
<title>NOCTIS</title>
<meta http-equiv="refresh" content="0; url=/showcase/">
<link rel="canonical" href="/showcase/">
<a href="/showcase/">Continue to NOCTIS</a>
HTML

echo "dist/ built: $(find "$DIST" -type f | wc -l | tr -d ' ') files, $(du -sh "$DIST" | cut -f1)"
