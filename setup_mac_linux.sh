#!/usr/bin/env bash
# macOS and Linux (including WSL2) setup.   ./setup_mac_linux.sh [--cpu] [--minimal]
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v python3.11 >/dev/null; then
  echo "Python 3.11 is required."
  echo "  macOS:   brew install python@3.11   (or https://www.python.org/downloads/)"
  echo "  Linux:   install python3.11 and python3.11-venv with your package manager"
  exit 1
fi
exec python3.11 setup_env.py "$@"
