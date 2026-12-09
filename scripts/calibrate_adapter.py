#!/usr/bin/env python3
"""Command-line wrapper for offline continuous-slot calibration.

Accepted forms:
  scripts/calibrate_adapter.py calibrate --request ...
  scripts/calibrate_adapter.py --request ...
  scripts/calibrate_adapter.py export-base ...
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prefixpages.calibration import main

argv = sys.argv[1:]
if argv and argv[0] not in {"calibrate", "verify-artifact", "export-base", "-h", "--help"}:
    argv = ["calibrate", *argv]

if __name__ == "__main__":
    raise SystemExit(main(argv))
