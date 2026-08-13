#!/usr/bin/env bash
# Serve the project root so BOTH pages work and can link to each other.
#
# Why the root and not ui/: the showcase homepage lives at showcase/ and links to
# ../ui/index.html. Serving ui/ alone (the old instruction in CLAUDE.md) puts the
# viewer at / and leaves the homepage unreachable. Every fetch inside ui/ is
# relative, so it is happy at any base path.
#
#   ./serve.sh          → port 8765
#   ./serve.sh 9000     → port 9000
set -euo pipefail

PORT="${1:-8765}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "$ROOT/ui/data/fits/tan.fits" ] && [ ! -d "$ROOT/ui/data/fits" ]; then
  echo "!  ui/data/ is not populated — the viewer will load but show no imagery."
  echo "   Run:  bash ui/bootstrap.sh"
  echo
fi

cat <<EOF
NOCTIS / ZTF — local server on port $PORT

  homepage   http://localhost:$PORT/showcase/
  viewer     http://localhost:$PORT/ui/

Ctrl-C to stop.
EOF

# Open the homepage once the server is actually accepting connections.
( for _ in $(seq 1 40); do
    if curl -sf -o /dev/null "http://localhost:$PORT/showcase/" 2>/dev/null; then
      command -v open >/dev/null && open "http://localhost:$PORT/showcase/"
      break
    fi
    sleep 0.25
  done ) &

exec python3 -m http.server "$PORT" --directory "$ROOT"
