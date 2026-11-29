#!/bin/bash
# Photo-cull-GeRE-film: export self-test (JPEG / HEIF / HDR HEIF across color spaces).
cd "$(dirname "$0")"
.venv/bin/python tools/export_selftest.py
open bench-results 2>/dev/null
echo
read -n 1 -s -r -p "Self-test finished. Press any key to close..."
