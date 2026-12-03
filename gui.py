#!/usr/bin/env python3
"""Anima Generator GUI. Run with ./run-gui.sh (uses ComfyUI's venv, see launch.py).

PySide6 is loaded from ./deps, kept out of ComfyUI's venv:
    <ComfyUI's venv>/bin/python -m pip install --target deps PySide6-Essentials
"""

import sys
from pathlib import Path

DEPS = Path(__file__).resolve().parent / "deps"
if DEPS.is_dir():
    sys.path.insert(1, str(DEPS))

try:
    import PySide6  # noqa: F401
except ImportError:
    sys.exit(f"PySide6 not found. Install it into {DEPS}:\n"
             f"  {sys.executable} -m pip install --target {DEPS} PySide6-Essentials")

from anima_generator.gui import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
