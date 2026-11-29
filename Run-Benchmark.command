#!/bin/bash
# Photo-cull-GeRE-film: GPU performance & accuracy benchmark (reports written to bench-results/).
cd "$(dirname "$0")"
PY=$(command -v python3 || echo /usr/bin/python3)
"$PY" tools/setup_env.py || { read -n 1 -s -r -p "Environment setup failed. Press any key to close..."; exit 1; }
echo
PHOTO=$(osascript -e 'try' -e 'POSIX path of (choose file with prompt "Optional: pick a RAW photo for full export benchmark (Cancel for synthetic)")' -e 'end try' 2>/dev/null)
if [ -n "$PHOTO" ]; then
  .venv/bin/python tools/bench.py --photo "$PHOTO" "$@"
else
  .venv/bin/python tools/bench.py "$@"
fi
echo
read -n 1 -s -r -p "Benchmark finished. Press any key to close..."
