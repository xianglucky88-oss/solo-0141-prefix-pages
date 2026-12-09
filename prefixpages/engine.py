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
        self._adapters = {}
        self._lock = RLock()

    def register(self, scope, model):
        with self._lock:
            return self._models.register(scope, model)

    def register_adapter(self, scope, adapter):
        """Bind a calibrated continuous adapter to an already compatible base scope."""
        slot_entries = getattr(adapter, 'slot_entries', None)
        adapter_model = getattr(adapter, 'model', None)
        if slot_entries is None or adapter_model is None:
            raise ValueError('register_adapter expects a loaded DeployedAdapter')
        with self._lock:
            # Registration is identity-protected: a different base weights object
            # for the same scope is rejected by ModelRegistry.
            self._models.register(scope, adapter_model)
            self._adapters[scope] = adapter
            return getattr(getattr(adapter, 'artifact', None), 'base_identity', None)

    def _request(self, scope, tokens):
        identity, model = self._models.lookup(scope)
        return root_key(scope, identity), model, validate_tokens(tokens, len(model.embeddings))

    def reserve(self, scope, tokens):
        with self._lock:
            root, model, tokens = self._request(scope, tokens)
            blocks, _ = chunk_tokens(tokens, self._block_size)
            lease, _ = reserve(self._arena, self._lock, model, root, blocks, self._block_size)
            return lease

    def run(self, scope, tokens, *, prefix_history=(), adapter=None):
        with self._lock:
            root, model, tokens = self._request(scope, tokens)
            if adapter is not None:
                prefix_history = adapter.slot_entries
            bound_adapter = self._adapters.get(scope)
            if bound_adapter is not None:
                prefix_history = bound_adapter.slot_entries
            blocks, tail = chunk_tokens(tokens, self._block_size)
            before = self._arena.evictions
            lease, reused = reserve(self._arena, self._lock, model, root, blocks, self._block_size)
            evicted = self._arena.evictions - before
        with lease:
            return execute(model, tokens, tail, lease.pages, reused, evicted,
                           prefix_history=prefix_history)

    def cold(self, scope, tokens, *, adapter=None):
        with self._lock:
            _, model, tokens = self._request(scope, tokens)
            bound_adapter = self._adapters.get(scope)
        if adapter is not None:
            return adapter.logits(tokens)
        if bound_adapter is not None:
            return bound_adapter.logits(tokens)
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

    def greedy_trace(self, scope, prompt, suffix=(), *, adapter=None):
        """Evaluate successive teacher-forced choices with a single target KV history."""
        from .eviction import CapacityError
        from .trace import greedy_trace

        suffix = tuple(suffix)
        with self._lock:
            root, model, tokens = self._request(scope, prompt)
            if adapter is not None:
                prefix_history = adapter.slot_entries
            else:
                bound_adapter = self._adapters.get(scope)
                prefix_history = bound_adapter.slot_entries if bound_adapter is not None else ()
            if suffix:
                validate_tokens(suffix, len(model.embeddings))
            blocks, _ = chunk_tokens(tokens, self._block_size)
            try:
                lease, reused = reserve(self._arena, self._lock, model, root, blocks, self._block_size)
            except CapacityError:
                lease = None
        if lease is None:
            return greedy_trace(model, tokens, suffix, (), 0, True, prefix_history=prefix_history)
        with lease:
            return greedy_trace(
                model, tokens, suffix, lease.pages, reused, False,
                prefix_history=prefix_history,
            )
