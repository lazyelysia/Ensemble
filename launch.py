#!/usr/bin/env python3
"""Launcher used by run.sh and run-gui.sh: picks the Python that has ComfyUI's dependencies
and runs the given script (generate.py or gui.py) with it.

Standard library only, so it runs with any python3. The interpreter is the first of:
$ANIMA_PYTHON, the config's ``[ENGINE] python``, ``venv/`` or ``.venv/`` inside the ComfyUI
folder (``--comfy-dir``, $ANIMA_COMFY_DIR or ``[ENGINE] comfy_dir``), else this python.

    launch.py SCRIPT [ARGS...]
"""

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from anima_generator.engine import find_comfy_dir  # noqa: E402  (stdlib-only at import time)
from anima_generator.settings import load_settings  # noqa: E402


def option(args, *names):
    """Value of the last ``-x VALUE`` / ``--name VALUE`` / ``--name=VALUE`` in args."""
    value = None
    for i, arg in enumerate(args):
        if arg in names and i + 1 < len(args):
            value = args[i + 1]
        elif any(arg.startswith(n + "=") for n in names if n.startswith("--")):
            value = arg.split("=", 1)[1]
    return value


def venv_python(comfy_dir):
    if not comfy_dir:
        return None
    for name in ("venv", ".venv"):
        p = Path(comfy_dir) / name / "bin" / "python"
        if p.is_file():
            return str(p)
    return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    script, args = str(HERE / sys.argv[1]), sys.argv[2:]
    try:
        settings = load_settings(option(args, "-c", "--config"))
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")

    python = (os.environ.get("ANIMA_PYTHON")
              or (os.path.expanduser(settings.python) if settings.python else None)
              or venv_python(find_comfy_dir(option(args, "--comfy-dir"), settings.comfy_dir)))
    if python is None:
        if importlib.util.find_spec("torch") is None:
            sys.exit("error: no Python with ComfyUI's dependencies found. Set python (ComfyUI's venv, "
                     "e.g. ~/ComfyUI/venv/bin/python) in the [ENGINE] section of config.ini, "
                     "or set $ANIMA_PYTHON.")
        python = sys.executable
    elif not os.access(python, os.X_OK):
        sys.exit(f"error: python not found or not executable: {python} (check [ENGINE] python in config.ini)")
    os.execv(python, [python, script, *args])


if __name__ == "__main__":
    main()
