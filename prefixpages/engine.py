from threading import RLock
from .arena import PageArena
from .blocks import chunk_tokens
from .cold import evaluate
from .execution import execute
from .keys import root_key
from .metrics import CacheStats
from .registry import ModelRegistry
from .reservation import reserve
from .tokens import validate_tokens


class PrefixEngine:
    def __init__(self, block_size=4, capacity_pages=32):
        if type(block_size) is not int or block_size < 1:
            raise ValueError('block size must be a positive integer')
        self._block_size = block_size
        self._arena = PageArena(capacity_pages)
        self._models = ModelRegistry()
        self._lock = RLock()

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

    def run(self, scope, tokens):
        with self._lock:
            root, model, tokens = self._request(scope, tokens)
            blocks, tail = chunk_tokens(tokens, self._block_size)
            before = self._arena.evictions
            lease, reused = reserve(self._arena, self._lock, model, root, blocks, self._block_size)
            evicted = self._arena.evictions - before
        with lease:
            return execute(model, tokens, tail, lease.pages, reused, evicted)

    def cold(self, scope, tokens):
        with self._lock:
            _, model, tokens = self._request(scope, tokens)
        return evaluate(model, tokens)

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

    def logits_trace(self, scope, prompt, suffix=()):
        """Full logits at each teacher-forced position, using the same cache path as ``greedy_trace``."""
        from .eviction import CapacityError
        from .trace import logits_trace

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
            return logits_trace(model, tokens, suffix, (), 0, True)
        with lease:
            return logits_trace(model, tokens, suffix, lease.pages, reused, False)
