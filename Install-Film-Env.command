#!/bin/bash
# Photo-cull-GeRE-film: installs isolated Python 3.13 + spektrafilm + MLX Metal environment (~3-5 min).
cd "$(dirname "$0")"
PY=$(command -v python3 || echo /usr/bin/python3)
"$PY" tools/setup_env.py "$@"
echo
read -n 1 -s -r -p "Done. Press any key to close..."
