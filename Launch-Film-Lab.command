#!/bin/bash
# Photo-cull-GeRE-film: opens Film Lab in browser; auto-installs Python 3.13 env if missing.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  PY=$(command -v python3 || echo /usr/bin/python3)
  "$PY" tools/setup_env.py || { read -n 1 -s -r -p "Environment setup failed. Press any key to close..."; exit 1; }
fi
exec .venv/bin/python -m photo_cull_film "$@"
