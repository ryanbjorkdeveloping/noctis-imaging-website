#!/usr/bin/env bash
# Push ui/data/ into the Cloudflare R2 bucket.
#
# The bucket mirrors ui/data/ under a "data/" prefix, so a URL is exactly
#     <origin> + "data/survey/..."
# on both sides. That is what lets data-base.js switch environments by
# changing ONE origin string instead of rewriting paths.
#
# Prereq (one time):
#   brew install rclone
#   rclone config    # see deploy/README.md for the exact answers
#
# Usage:
#   ./deploy/sync-data.sh                 # dry run, shows what WOULD transfer
#   ./deploy/sync-data.sh --go            # actually sync
#   ./deploy/sync-data.sh --go survey     # only ui/data/survey
set -euo pipefail

REMOTE="${R2_REMOTE:-r2}"
BUCKET="${R2_BUCKET:-noctis-data}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/ui/data"

command -v rclone >/dev/null || { echo "rclone not installed -> brew install rclone"; exit 1; }
[ -d "$SRC" ] || { echo "missing $SRC"; exit 1; }

GO=""; SUB=""
for a in "$@"; do [ "$a" = "--go" ] && GO=1 || SUB="$a"; done
[ -n "$SUB" ] && { SRC="$SRC/$SUB"; DST="$BUCKET/data/$SUB"; } || DST="$BUCKET/data"

echo "source : $SRC"
echo "target : $REMOTE:$DST"
echo "size   : $(du -sh "$SRC" | cut -f1) in $(find "$SRC" -type f | wc -l | tr -d ' ') files"
[ -z "$GO" ] && echo ">>> DRY RUN (pass --go to transfer)" || echo ">>> LIVE"
echo

# --transfers/--checkers high: this is ~112k mostly-small files, so the job is
#   latency-bound, not bandwidth-bound. --s3-no-check-bucket skips a HeadBucket
#   that R2 tokens often lack permission for.
rclone sync "$SRC" "$REMOTE:$DST" \
  ${GO:+--progress} ${GO:-"--dry-run"} \
  --transfers 32 --checkers 32 \
  --s3-no-check-bucket \
  --s3-chunk-size 32M \
  --fast-list \
  --stats 10s --stats-one-line
echo
echo "done. Verify one object:"
echo "  rclone ls $REMOTE:$BUCKET/data/survey/summary.json"
