#!/usr/bin/env python3
"""Convenience wrapper for ``python -m prefixpages.calibration calibrate``."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prefixpages.calibration import main

argv = sys.argv[1:]
if not argv or argv[0] not in {"calibrate", "verify-artifact", "export-base", "-h", "--help"}:
    argv = ["calibrate", *argv]
raise SystemExit(main(argv))
