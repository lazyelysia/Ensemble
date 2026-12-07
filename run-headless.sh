#!/bin/bash
# Run anima-generator headless for the phone app (no window): starts the engine and serves the phone over
# HTTPS on the LAN until Ctrl+C or SIGTERM. Same as ./run.sh --serve; extra args (--port, --host, -c ...) pass on.
HERE="$(dirname "$(readlink -f "$0")")"
exec python3 "$HERE/launch.py" generate.py --serve "$@"
