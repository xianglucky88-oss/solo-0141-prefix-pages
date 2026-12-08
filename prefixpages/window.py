"""Absolute-position sliding window inference.

A window request ending at the last token of ``tokens`` sees exactly the
``window`` most recent absolute positions including that last token:

    visible = [max(0, len(tokens) - window), len(tokens))

Positions are the request's absolute indices, so the same ``(token,
position)`` pair always projects to the same key/value regardless of the
earlier prefix or of the request it appears in.  The cold reference here is
the exact window-restricted causal computation used to verify every cached
window execution.
"""

from .attention import attend
from .output import logits
from .projection import cache_token, query_token


def validate_window_width(window):
    if type(window) is not int or window < 1:
        raise ValueError('window width must be a positive integer')
    return window


def window_start(length, window):
    """Absolute index of the first visible position for a request of length."""
    return max(0, length - window)


def window_positions(tokens, window):
    lo = window_start(len(tokens), window)
    return range(lo, len(tokens))


def cold_window(model, tokens, window):
    """Reference logits for sliding-window attention with absolute positions."""
    validate_window_width(window)
    lo = window_start(len(tokens), window)
    history = [cache_token(model, tokens[position], position)
               for position in range(lo, len(tokens))]
    last_query = query_token(model, tokens[-1], len(tokens) - 1)
    return logits(model, attend(last_query, history))


def window_logits(model, tokens, history):
    """Run the shared attention/output path over an assembled window history."""
    last_query = query_token(model, tokens[-1], len(tokens) - 1)
    return logits(model, attend(last_query, history))
