"""Sliding-window inference public helpers.

This module is the descriptively named entry point for the absolute-position
sliding window machinery implemented in :mod:`prefixpages.window` and
:mod:`prefixpages.window_cache`.  The engine-facing API is
:meth:`prefixpages.PrefixEngine.run_window` /
:meth:`prefixpages.PrefixEngine.cold_window` (also reachable via
``engine.run(scope, tokens, window=width)``).
"""

from .engine import PrefixEngine, SlidingWindowEngine, WindowEngine
from .window import (
    cold_window,
    validate_window_width,
    window_logits,
    window_positions,
    window_start,
)

# Descriptive aliases used by callers that name the feature "sliding window".
sliding_cold = cold_window
sliding_window = cold_window
SlidingWindow = SlidingWindowEngine

__all__ = [
    'PrefixEngine',
    'SlidingWindowEngine',
    'WindowEngine',
    'SlidingWindow',
    'cold_window',
    'sliding_cold',
    'sliding_window',
    'validate_window_width',
    'window_logits',
    'window_positions',
    'window_start',
]
