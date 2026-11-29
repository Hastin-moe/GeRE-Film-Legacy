#!/bin/bash
# Photo-cull-GeRE-film: builds standalone PhotoCullFilm.app (GPLv3, bundles Python 3.13 + spektrafilm + MLX).
cd "$(dirname "$0")"
PY=".venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3 || echo /usr/bin/python3)"
"$PY" tools/build_mac_app.py "$@"
echo
read -n 1 -s -r -p "Done. Press any key to close..."
