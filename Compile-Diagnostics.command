#!/bin/bash
# Photo-cull-GeRE-film: MLX compile/fusion diagnostics (reports written to bench-results/).
cd "$(dirname "$0")"
.venv/bin/python tools/compile_diag.py "$@"
echo
read -n 1 -s -r -p "Diagnostics finished. Press any key to close..."
