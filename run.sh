#!/bin/bash
# Run anima-generator with ComfyUI's existing venv.
HERE="$(dirname "$(readlink -f "$0")")"
PY="${ANIMA_PYTHON:-~/ComfyUI/venv/bin/python}"
exec "$PY" "$HERE/generate.py" "$@"
