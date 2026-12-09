#!/usr/bin/env python3
"""Command-line wrapper for verifying a deployed continuous adapter artifact."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prefixpages.calibration import main

if __name__ == "__main__":
    raise SystemExit(main(["verify-artifact", *sys.argv[1:]]))
