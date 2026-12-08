"""Bounded resident KV assembly for absolute-position sliding windows.

Window pages live in the engine's shared :class:`PageArena` so persistent
window keys/values obey the same configured page budget and LRU eviction as
prefix pages.  Identity is ``(scope root, absolute position, token)``: a
position is a hit only when a resident window page of the same scope stores
the same token at the same absolute offset.

The visible history is assembled in ascending absolute-position order.  Any
position without a resident key/value is projected for this request; full
absolute grid blocks touched by misses are published as pages (best effort,
through the bounded arena).  Partial blocks at the request tail stay
transient.  The caller holds the engine lock; immutable KV entries are copied
into the local history, so inference can run after the lock is released.
"""

from .eviction import CapacityError
from .keys import window_page_key
from .page_build import build_window_page
from .projection import cache_token
from .window import window_start


def _resident_entry(arena, root, position, token):
    """Return the KV entry for an exact resident ``(root, position, token)``.

    Scans window pages newest-first (recency order) so the most recently used
    matching page supplies the entry.  KV for the same model and absolute
    position is content-determined, so any matching page yields equal values.
    """
    for key in reversed(arena.recency.order):
        page = arena.pages.get(key)
        if page is None or not page.window or page.root != root:
            continue
        if page.start <= position < page.start + len(page.tokens):
            offset = position - page.start
            if page.tokens[offset] == token:
                arena.recency.touch(page.key)
                return page.entries[offset]
    return None


def assemble_window(arena, root, model, tokens, window, block_size):
    """Assemble the visible window history and account for reused projections.

    Returns ``(history, reused_tokens, projected_tokens, transient_tokens,
    evicted_pages)`` where counters count visible positions only.
    """
    length = len(tokens)
    lo = window_start(length, window)

    history = []
    reused = 0
    projected = 0
    miss_blocks = {}

    for position in range(lo, length):
        token = tokens[position]
        entry = _resident_entry(arena, root, position, token)
        if entry is not None:
            history.append(entry)
            reused += 1
            continue
        history.append(cache_token(model, token, position))
        projected += 1
        miss_blocks.setdefault(position // block_size, []).append(position)

    evictions_before = arena.evictions
    transient = 0

    for block_index in sorted(miss_blocks):
        start = block_index * block_size
        end = min(start + block_size, length)
        missed_positions = miss_blocks[block_index]

        # Only complete absolute grid blocks are published; the request tail
        # (fewer than block_size positions at the end) stays per-request.
        if end - start != block_size:
            transient += len(missed_positions)
            continue

        block_tokens = tuple(tokens[start:end])
        key = window_page_key(root, block_index, block_tokens)
        if key in arena.pages:
            continue

        page = build_window_page(model, root, block_index, block_size, block_tokens)
        try:
            arena.insert(page)
        except CapacityError:
            # Every budget page is pinned by an outstanding lease; the
            # already assembled entries remain valid for this request and
            # the unpersisted projections are transient.
            transient += len(missed_positions)

    evicted = arena.evictions - evictions_before
    return tuple(history), reused, projected, transient, evicted
