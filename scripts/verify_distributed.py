#!/usr/bin/env python3
"""Alias entry point for the distributed vocabulary sampling verification."""

from __future__ import annotations

try:  # python3 -B -m scripts.verify_distributed
    from scripts.verify_sampling import main
except ImportError:  # python3 -B scripts/verify_distributed.py
    from verify_sampling import main


if __name__ == "__main__":
    raise SystemExit(main())
