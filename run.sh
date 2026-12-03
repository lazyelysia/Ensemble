#!/bin/bash
# Run anima-generator with ComfyUI's Python: [ENGINE] python in config.ini, or $ANIMA_PYTHON (see launch.py).
HERE="$(dirname "$(readlink -f "$0")")"
exec python3 "$HERE/launch.py" generate.py "$@"
