#!/bin/bash
# Photo-cull-GeRE-film: slider step comparison contact sheet generator.
cd "$(dirname "$0")"
echo "Drag a RAW or JPEG photo here and press Return (or press Return for synthetic test image):"
read -r PHOTO
PHOTO="${PHOTO% }"; PHOTO="${PHOTO%\'}"; PHOTO="${PHOTO#\'}"
PHOTO="$(printf '%s' "$PHOTO" | sed 's/\\\(.\)/\1/g')"
.venv/bin/python tools/step_sheet.py ${PHOTO:+"$PHOTO"}
open bench-results 2>/dev/null
echo
read -n 1 -s -r -p "Finished. Press any key to close..."
