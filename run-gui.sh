#!/bin/bash
# Run the Ensemble GUI with ComfyUI's Python: [ENGINE] python in config.ini, or $ENSEMBLE_PYTHON (see launch.py).
HERE="$(dirname "$(readlink -f "$0")")"
exec python3 "$HERE/launch.py" gui.py "$@"
