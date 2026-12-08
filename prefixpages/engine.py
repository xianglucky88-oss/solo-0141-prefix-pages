from threading import RLock
from .arena import PageArena
from .blocks import chunk_tokens
from .cold import evaluate
from .execution import execute
from .keys import root_key
from .metrics import CacheStats, RunStats
from .registry import ModelRegistry
from .reservation import reserve
from .result import Result
from .tokens import validate_tokens
from .window import cold_window as evaluate_window
from .window import validate_window_width, window_logits, window_start
from .window_cache import assemble_window


_WINDOW_ALIASES = ('window_size', 'window_width', 'width')


def _resolve_window(window, kwargs, default):
    """Resolve a window width from the positional/keyword spellings in use."""
    candidates = []
    if window is not None:
        candidates.append(window)
    for name in _WINDOW_ALIASES:
        if name in kwargs:
            candidates.append(kwargs.pop(name))
    if kwargs:
        unexpected = ', '.join(sorted(kwargs))
        raise TypeError(f'unexpected keyword argument(s): {unexpected}')
    if not candidates:
        return default
    if any(value != candidates[0] for value in candidates[1:]):
        raise ValueError('conflicting window width arguments')
    return validate_window_width(candidates[0])


class PrefixEngine:
    def __init__(self, block_size=4, capacity_pages=32, window_size=None,
                 window=None, window_width=None, width=None):
        if type(block_size) is not int or block_size < 1:
            raise ValueError('block size must be a positive integer')
        if type(capacity_pages) is not int or capacity_pages < 1:
            raise ValueError('capacity pages must be a positive integer')
        defaults = [value for value in (window, window_size, window_width, width)
                    if value is not None]
        default_window = defaults[0] if defaults else None
        if any(value != default_window for value in defaults[1:]):
            raise ValueError('conflicting default window width arguments')
        self._block_size = block_size
        self._arena = PageArena(capacity_pages)
        self._models = ModelRegistry()
        self._lock = RLock()
        self._default_window = (validate_window_width(default_window)
                                if default_window is not None else None)

    def register(self, scope, model):
        with self._lock:
            return self._models.register(scope, model)

    def _request(self, scope, tokens):
        identity, model = self._models.lookup(scope)
        return root_key(scope, identity), model, validate_tokens(tokens, len(model.embeddings))

    def reserve(self, scope, tokens):
        with self._lock:
            root, model, tokens = self._request(scope, tokens)
            blocks, _ = chunk_tokens(tokens, self._block_size)
            lease, _ = reserve(self._arena, self._lock, model, root, blocks, self._block_size)
            return lease

    def run(self, scope, tokens, window=None, **kwargs):
        width = _resolve_window(window, kwargs, self._default_window)
        if width is not None:
            return self.run_window(scope, tokens, width)
        with self._lock:
            root, model, tokens = self._request(scope, tokens)
            blocks, tail = chunk_tokens(tokens, self._block_size)
            before = self._arena.evictions
            lease, reused = reserve(self._arena, self._lock, model, root, blocks, self._block_size)
            evicted = self._arena.evictions - before
        with lease:
            return execute(model, tokens, tail, lease.pages, reused, evicted)

    def run_window(self, scope, tokens, window=None, **kwargs):
        """Sliding-window inference with absolute-position KV reuse.

        Each result attends only to the most recent ``window`` positions of
        the request (including the last token).  Resident window keys/values
        matching ``(scope, absolute position, token)`` count as reused; no
        projection is charged for those positions.  The width may be passed
        as ``window``, ``window_size``, ``window_width`` or ``width``.
        """
        width = _resolve_window(window, kwargs, self._default_window)
        if width is None:
            raise ValueError('window width is required for sliding window inference')
        with self._lock:
            root, model, tokens = self._request(scope, tokens)
            history, reused, projected, transient, evicted = assemble_window(
                self._arena, root, model, tokens, width, self._block_size)
        lo = window_start(len(tokens), width)
        values = window_logits(model, tokens, history)
        stats = RunStats(reused, projected, transient, evicted)
        return Result(values, stats, tuple(range(lo, len(tokens))))

    # Descriptive aliases for the sliding-window entry points.
    sliding_run = run_window
    window_run = run_window
    run_sliding_window = run_window
    sliding_window_run = run_window
    window = run_window

    def cold(self, scope, tokens, window=None, **kwargs):
        width = _resolve_window(window, kwargs, self._default_window)
        with self._lock:
            _, model, tokens = self._request(scope, tokens)
        if width is not None:
            return evaluate_window(model, tokens, width)
        return evaluate(model, tokens)

    def cold_window(self, scope, tokens, window=None, **kwargs):
        """Exact window-restricted reference without touching the cache."""
        width = _resolve_window(window, kwargs, self._default_window)
        if width is None:
            raise ValueError('window width is required for the window cold reference')
        with self._lock:
            _, model, tokens = self._request(scope, tokens)
        return evaluate_window(model, tokens, width)

    sliding_cold = cold_window
    window_cold = cold_window
    cold_sliding_window = cold_window
    sliding_window_cold = cold_window

    def stats(self):
        with self._lock:
            arena = self._arena
            return CacheStats(arena.capacity, len(arena.pages), len(arena.pins.counts), sum(arena.pins.counts.values()), arena.evictions)

    def check_request(self, scope, tokens):
        """Validate a prompt and give its vocabulary size without touching cache recency."""
        with self._lock:
            _, model, prompt = self._request(scope, tokens)
            return prompt, len(model.embeddings)

    def greedy_trace(self, scope, prompt, suffix=()):
        """Evaluate successive teacher-forced choices with a single target KV history."""
        from .eviction import CapacityError
        from .trace import greedy_trace

        suffix = tuple(suffix)
        with self._lock:
            root, model, tokens = self._request(scope, prompt)
            if suffix:
                validate_tokens(suffix, len(model.embeddings))
            blocks, _ = chunk_tokens(tokens, self._block_size)
            try:
                lease, reused = reserve(self._arena, self._lock, model, root, blocks, self._block_size)
            except CapacityError:
                lease = None
        if lease is None:
            return greedy_trace(model, tokens, suffix, (), 0, True)
        with lease:
            return greedy_trace(model, tokens, suffix, lease.pages, reused, False)


# Descriptive facade alias for callers that name the feature after the mode.
# It is the same bounded engine; pass ``window``/``window_size`` at construction
# to make ``run`` default to sliding-window inference.
SlidingWindowEngine = PrefixEngine
WindowEngine = PrefixEngine
