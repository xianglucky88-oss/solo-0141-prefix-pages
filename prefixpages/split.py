"""Cache-aware inference over projection-weight split endpoints.

``SplitDeployment`` is the new inference entry for field devices that cannot fit a
model's complete projection weights.  A deployment is bound to a
:class:`~prefixpages.shard.ShardRouting` over
:class:`~prefixpages.shard.ComputeEndpoint` devices; each device holds only its
own :class:`~prefixpages.shard.ProjectionShard`.

Execution keeps the exact Prefix Pages math pipeline:

1. token ids are validated;
2. full block pages are resolved/built through the shared paged KV arena
   (prefix sharing, LRU eviction and leases are unchanged);
3. every projection (input embedding lookup, Q/K/V and the vocabulary output
   projection) is executed on the owning endpoint and the partial vectors are
   scattered back in canonical index order;
4. causal attention, softmax and score combination run on the assembled
   activations with the same helpers as the full deployment.

Because row-sharded dots are the same per-row ``fsum`` computations, successful
split requests produce vocabulary scores identical (within far below 1e-9) to a
full :class:`~prefixpages.model.Model` deployment at every generation position.

Weight migration only changes the routing placement of an existing shard; the
model identity and the published KV pages are untouched, so a repeated hot
query reports the same ``projected_tokens`` as before migration.  If any
required endpoint is offline the request fails fast with
:class:`~prefixpages.split_errors.DeploymentUnavailable`.
"""

from dataclasses import dataclass

from threading import RLock

from .arena import PageArena
from .attention import attend
from .blocks import chunk_tokens
from .eviction import CapacityError
from .keys import child_key, root_key
from .kv import KV
from .metrics import CacheStats, RunStats
from .model import Model
from .page import Page
from .path import walk
from .positions import positioned
from .result import Result
from .scope import Scope
from .shard import ComputeEndpoint, ProjectionShard, build_shards
from .split_errors import DeploymentUnavailable
from .tokens import validate_tokens


@dataclass(frozen=True)
class SplitTrace:
    """Greedy trace at successive positions, carrying every position's logits."""

    choices: tuple[int, ...]
    scores: tuple[tuple[float, ...], ...]
    reused_tokens: int
    cold: bool


@dataclass(frozen=True)
class SplitGeneration:
    """Result of token-by-token greedy generation through a split deployment."""

    tokens: tuple[int, ...]
    scores: tuple[tuple[float, ...], ...]
    stats: tuple[RunStats, ...]


class ShardRouting:
    """Immutable placement map from projection row indices to endpoint ids."""

    def __init__(self, endpoints, vocab_owner, channel_owner):
        self.endpoints = tuple(endpoints)
        self.vocab_owner = tuple(vocab_owner)
        self.channel_owner = tuple(channel_owner)
        self._by_id = {ep.device_id: ep for ep in self.endpoints}
        if len(self._by_id) != len(self.endpoints):
            raise ValueError('endpoint ids must be unique within a deployment')

    @classmethod
    def from_endpoints(cls, endpoints, vocab_size, width):
        endpoints = tuple(endpoints)
        if not endpoints:
            raise ValueError('a split deployment requires at least one endpoint')
        vocab_owner = [None] * vocab_size
        channel_owner = [None] * width
        for endpoint in endpoints:
            shard = endpoint.shard
            if shard is None:
                raise ValueError(f'endpoint {endpoint.device_id!r} holds no projection shard')
            for index in shard.vocab_indices:
                if vocab_owner[index] is not None:
                    raise ValueError(f'vocabulary row {index} is assigned to multiple endpoints')
                vocab_owner[index] = endpoint.device_id
            for index in shard.channel_indices:
                if channel_owner[index] is not None:
                    raise ValueError(f'channel row {index} is assigned to multiple endpoints')
                channel_owner[index] = endpoint.device_id
        missing_vocab = [i for i, owner in enumerate(vocab_owner) if owner is None]
        missing_channels = [i for i, owner in enumerate(channel_owner) if owner is None]
        if missing_vocab:
            raise ValueError(f'vocabulary projection rows are not fully covered: {missing_vocab}')
        if missing_channels:
            raise ValueError(f'channel projection rows are not fully covered: {missing_channels}')
        return cls(endpoints, vocab_owner, channel_owner)

    def endpoint(self, device_id):
        try:
            return self._by_id[device_id]
        except KeyError as exc:
            raise KeyError(f'deployment has no endpoint {device_id!r}') from exc

    def offline_ids(self):
        return tuple(ep.device_id for ep in self.endpoints if not ep.online)

    def placement(self):
        vocab = {ep.device_id: list(ep.shard.vocab_indices) for ep in self.endpoints}
        channels = {ep.device_id: list(ep.shard.channel_indices) for ep in self.endpoints}
        return {'vocab_rows': vocab, 'channel_rows': channels}


# ---------------------------------------------------------------------------
# Sharded projection execution (mirrors projection.py / tail.py / output.py)
# ---------------------------------------------------------------------------

def _positioned_input(routing, token, offset):
    owner = routing.vocab_owner[token]
    row = routing.endpoint(owner).embedding_row(token)
    return positioned(row, offset)


def _assemble_channels(routing, kind, vector):
    width = len(routing.channel_owner)
    assembled = [None] * width
    for endpoint in routing.endpoints:
        for index, value in endpoint.partial_channels(kind, vector):
            assembled[index] = value
    return tuple(assembled)


def sharded_kv(routing, token, offset):
    vector = _positioned_input(routing, token, offset)
    return KV(_assemble_channels(routing, 'key', vector),
              _assemble_channels(routing, 'value', vector))


def sharded_encode(routing, token, offset):
    vector = _positioned_input(routing, token, offset)
    query = _assemble_channels(routing, 'query', vector)
    key = _assemble_channels(routing, 'key', vector)
    value = _assemble_channels(routing, 'value', vector)
    return query, KV(key, value)


def sharded_query_token(routing, token, offset):
    return _assemble_channels(routing, 'query', _positioned_input(routing, token, offset))


def sharded_extend(routing, tail, history):
    """Project every tail token, append its KV and return the last query."""
    last_query = None
    for token in tail:
        last_query, entry = sharded_encode(routing, token, len(history))
        history.append(entry)
    return last_query


def gather_logits(routing, context):
    """Collect per-endpoint vocabulary score rows into full vocab-order logits."""
    vocab_size = len(routing.vocab_owner)
    logits = [None] * vocab_size
    for endpoint in routing.endpoints:
        for index, score in endpoint.partial_logits(context):
            logits[index] = score
    return tuple(logits)


def build_sharded_page(routing, parent, tokens, start):
    entries = tuple(sharded_kv(routing, token, start + i) for i, token in enumerate(tokens))
    return Page(child_key(parent, tokens), parent, tokens, entries)


def reserve_split(arena, lock, routing, root, blocks, block_size):
    """Resolve cached blocks and build missing pages with sharded projections."""
    from .lease import PageLease

    lease = PageLease(arena, lock)
    try:
        found, parent = walk(arena, root, blocks, lease)
        for index in range(len(found), len(blocks)):
            page = build_sharded_page(routing, parent, blocks[index], index * block_size)
            arena.insert(page)
            lease._hold(page.key)
            parent = page.key
    except BaseException:
        lease.close()
        raise
    return lease, len(found) * block_size


def trace_choices(routing, prompt, suffix, pages, reused, cold):
    """Mirror ``trace.greedy_trace`` but drive every projection through shards."""
    history = [entry for page in pages for entry in page.entries]
    unprojected = prompt[len(history):]
    if unprojected:
        query = sharded_extend(routing, unprojected, history)
    else:
        query = sharded_query_token(routing, prompt[-1], len(prompt) - 1)
    scores = [gather_logits(routing, attend(query, history))]
    choices = [max(range(len(scores[0])), key=scores[0].__getitem__)]
    for token in suffix:
        query = sharded_extend(routing, (token,), history)
        scores.append(gather_logits(routing, attend(query, history)))
        choices.append(max(range(len(scores[-1])), key=scores[-1].__getitem__))
    return SplitTrace(tuple(choices), tuple(scores), reused, cold)


# ---------------------------------------------------------------------------
# Deployment
# ---------------------------------------------------------------------------

class SplitDeployment:
    """A model's projection weights deployed as disjoint shards on endpoints."""

    def __init__(self, name, routing, *, block_size=2, capacity_pages=16, model_identity=None):
        if type(block_size) is not int or block_size < 1:
            raise ValueError('block size must be a positive integer')
        if type(capacity_pages) is not int or capacity_pages < 1:
            raise ValueError('page capacity must be a positive integer')
        if not isinstance(routing, ShardRouting):
            raise TypeError('routing must be a ShardRouting')
        self.name = str(name)
        self._routing = routing
        self._block_size = block_size
        self._arena = PageArena(capacity_pages)
        self._lock = RLock()
        self.model_identity = model_identity
        self.vocab_size = len(routing.vocab_owner)
        self.width = len(routing.channel_owner)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_model(cls, model, endpoints, *, name='split', block_size=2, capacity_pages=16):
        """Partition ``model`` and load the shards onto the given endpoints.

        ``endpoints`` is a sequence of :class:`ComputeEndpoint` instances or
        endpoint id strings (strings create empty online endpoints).  The
        partition order follows the endpoint order.  The full model is used
        only at deploy time to slice the shards; the deployment itself keeps
        no complete projection matrices.
        """
        if not isinstance(model, Model):
            raise ValueError('SplitDeployment.from_model expects a Model')
        resolved = []
        for item in endpoints:
            if isinstance(item, ComputeEndpoint):
                resolved.append(item)
            elif isinstance(item, str) and item:
                resolved.append(ComputeEndpoint(item))
            else:
                raise TypeError('endpoints must be ComputeEndpoint instances or nonempty id strings')
        if not resolved:
            raise ValueError('a split deployment requires at least one endpoint')
        shards = build_shards(model, [ep.device_id for ep in resolved])
        for endpoint in resolved:
            endpoint.load_shard(shards[endpoint.device_id])
        routing = ShardRouting.from_endpoints(resolved, len(model.embeddings), model.width)
        from .identity import model_identity

        return cls(name, routing, block_size=block_size, capacity_pages=capacity_pages,
                   model_identity=model_identity(model))

    @classmethod
    def deploy(cls, model, endpoints=2, *, name='split', block_size=2, capacity_pages=16):
        """Convenience factory: ``endpoints`` may be an int (balanced shards)."""
        if isinstance(endpoints, int):
            if endpoints < 1:
                raise ValueError('endpoint count must be positive')
            devices = [ComputeEndpoint(f'{name}-device-{index}') for index in range(endpoints)]
        else:
            devices = list(endpoints)
        return cls.from_model(model, devices, name=name, block_size=block_size,
                              capacity_pages=capacity_pages)

    # -- topology / availability ------------------------------------------
    @property
    def routing(self):
        return self._routing

    @property
    def endpoints(self):
        return self._routing.endpoints

    @property
    def device_ids(self):
        return tuple(ep.device_id for ep in self._routing.endpoints)

    def placement(self):
        """Return the canonical row-index placement after any migrations."""
        return self._routing.placement()

    def inventory(self):
        return {ep.device_id: ep.inventory() for ep in self._routing.endpoints}

    def check_available(self):
        offline = self._routing.offline_ids()
        if offline:
            raise DeploymentUnavailable(self.name, offline)
        return True

    def health(self):
        """Structured availability report for operators/checks."""
        offline = self._routing.offline_ids()
        return {
            'deployment': self.name,
            'available': not offline,
            'offline_endpoints': list(offline),
            'endpoints': [endpoint.inventory() for endpoint in self._routing.endpoints],
        }

    def set_online(self, device_id, online):
        with self._lock:
            endpoint = self._routing.endpoint(device_id)
            if online:
                endpoint.reconnect()
            else:
                endpoint.offline('operator marked endpoint offline')
            return endpoint.online

    def offline(self, device_id, reason='operator marked endpoint offline'):
        with self._lock:
            endpoint = self._routing.endpoint(device_id)
            endpoint.offline(reason)
            return endpoint.online

    def reconnect(self, device_id):
        with self._lock:
            endpoint = self._routing.endpoint(device_id)
            endpoint.reconnect()
            return endpoint.online

    def migrate_shard(self, source_id, target):
        """Move the shard on ``source_id`` onto ``target`` endpoint.

        The shard weights are relocated verbatim (the moved descriptor shares
        the same row tuples); the source endpoint is left empty and the
        deployment routing atomically points at the target.  The KV cache and
        model identity are unchanged, so cached prefixes keep being reused.
        """
        if not isinstance(target, ComputeEndpoint):
            raise TypeError('migration target must be a ComputeEndpoint')
        with self._lock:
            routing = self._routing
            source = routing.endpoint(source_id)
            shard = source.shard
            if shard is None:
                raise RuntimeError(f'endpoint {source_id!r} holds no shard to migrate')
            if target.device_id == source_id:
                raise ValueError('migration target must be a different endpoint')
            if target.shard is not None:
                raise ValueError(f'target endpoint {target.device_id!r} already holds a shard')
            from dataclasses import replace

            moved = replace(shard, device_id=target.device_id)
            source.detach_shard()
            target.load_shard(moved)
            new_endpoints = tuple(
                target if ep.device_id == source_id else ep for ep in routing.endpoints
            )
            self._routing = ShardRouting.from_endpoints(new_endpoints, self.vocab_size, self.width)
            return moved

    replace_endpoint = migrate_shard

    # -- cache plumbing -----------------------------------------------------
    def reserve(self, tokens):
        """Reserve (and pin) the full block pages of ``tokens`` via shards.

        Returns a :class:`~prefixpages.lease.PageLease`; closing it releases the
        pins.  Published pages remain reusable by later requests.
        """
        tokens = validate_tokens(tokens, self.vocab_size)
        with self._lock:
            self.check_available()
            blocks, _ = chunk_tokens(tokens, self._block_size)
            lease, _ = reserve_split(
                self._arena, self._lock, self._routing, self._root(), blocks, self._block_size
            )
            return lease

    def _root(self):
        identity = self.model_identity or f'split:{self.name}'
        return root_key(Scope(self.name, 'split-projection'), identity)

    def _prepare(self, tokens):
        tokens = validate_tokens(tokens, self.vocab_size)
        with self._lock:
            self.check_available()
            blocks, tail = chunk_tokens(tokens, self._block_size)
            before = self._arena.evictions
            lease, reused = reserve_split(
                self._arena, self._lock, self._routing, self._root(), blocks, self._block_size
            )
            evicted = self._arena.evictions - before
        return tokens, tail, lease, reused, evicted

    def stats(self):
        with self._lock:
            arena = self._arena
            return CacheStats(arena.capacity, len(arena.pages), len(arena.pins.counts),
                               sum(arena.pins.counts.values()), arena.evictions)

    # -- inference entry points --------------------------------------------
    def run(self, tokens):
        """Cache-aware forward pass; returns the last-position full vocab logits."""
        tokens, tail, lease, reused, evicted = self._prepare(tokens)
        routing = self._routing
        try:
            history = [entry for page in lease.pages for entry in page.entries]
            if tail:
                last_query = sharded_extend(routing, tail, history)
            else:
                last_query = sharded_query_token(routing, tokens[-1], len(tokens) - 1)
            logits = gather_logits(routing, attend(last_query, history))
        finally:
            lease.close()
        return Result(logits, RunStats(reused, len(tokens) - reused, len(tail), evicted))

    def cold(self, tokens):
        """Bypass the page cache and run the full prompt through the shards."""
        tokens = validate_tokens(tokens, self.vocab_size)
        self.check_available()
        routing = self._routing
        history = []
        last_query = sharded_extend(routing, tokens, history)
        return gather_logits(routing, attend(last_query, history))

    def greedy_trace(self, prompt, suffix=()):
        """Teacher-forced greedy trace with per-position logits and cache reuse."""
        suffix = tuple(suffix)
        prompt = validate_tokens(prompt, self.vocab_size)
        if suffix:
            validate_tokens(suffix, self.vocab_size)
        with self._lock:
            self.check_available()
            blocks, _ = chunk_tokens(prompt, self._block_size)
            try:
                lease, reused = reserve_split(
                    self._arena, self._lock, self._routing, self._root(), blocks, self._block_size
                )
            except CapacityError:
                lease = None
        routing = self._routing
        if lease is None:
            return trace_choices(routing, prompt, suffix, (), 0, True)
        with lease:
            return trace_choices(routing, prompt, suffix, lease.pages, reused, False)

    def generate(self, prompt, max_new_tokens, *, eos=None):
        """Autoregressive greedy generation; records every position's logits."""
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('max_new_tokens must be a positive integer')
        prompt = validate_tokens(prompt, self.vocab_size)
        if eos is not None and (type(eos) is not int or not 0 <= eos < self.vocab_size):
            raise ValueError('end-of-sequence token is out of vocabulary')
        generated = []
        scores = []
        stats = []
        for _ in range(max_new_tokens):
            result = self.run((*prompt, *generated))
            scores.append(result.logits)
            stats.append(result.stats)
            choice = max(range(self.vocab_size), key=result.logits.__getitem__)
            generated.append(choice)
            if eos is not None and choice == eos:
                break
        return SplitGeneration(tuple(generated), tuple(scores), tuple(stats))


class SplitProjectionEngine(SplitDeployment):
    """Model-first convenience entry: ``SplitProjectionEngine(model, devices=2)``.

    The constructor slices the full model into balanced row shards and loads one
    shard onto each freshly created endpoint; the resulting object is a normal
    :class:`SplitDeployment` with :meth:`run`, :meth:`cold`,
    :meth:`generate`, :meth:`greedy_trace` and migration controls.
    """

    def __init__(self, model, devices=2, *, name='split-projection',
                 block_size=2, capacity_pages=16):
        if isinstance(devices, int):
            if devices < 1:
                raise ValueError('endpoint count must be positive')
            endpoints = [ComputeEndpoint(f'{name}-device-{index}') for index in range(devices)]
        else:
            endpoints = [
                item if isinstance(item, ComputeEndpoint) else ComputeEndpoint(str(item))
                for item in devices
            ]
        shards = build_shards(model, [endpoint.device_id for endpoint in endpoints])
        for endpoint in endpoints:
            endpoint.load_shard(shards[endpoint.device_id])
        routing = ShardRouting.from_endpoints(endpoints, len(model.embeddings), model.width)
        from .identity import model_identity

        super().__init__(name, routing, block_size=block_size, capacity_pages=capacity_pages,
                         model_identity=model_identity(model))


# Descriptive aliases for callers coming from the "sharded engine" vocabulary.
SplitEngine = SplitProjectionEngine
ShardedDeployment = SplitDeployment
ShardedProjectionEngine = SplitProjectionEngine


def deploy_split(model, devices=2, *, name='split', block_size=2, capacity_pages=16):
    """Create a :class:`SplitDeployment` with balanced row shards.

    ``devices`` is an integer endpoint count (default 2) or a sequence of
    endpoint ids / :class:`ComputeEndpoint` instances.
    """
    return SplitDeployment.deploy(model, devices, name=name,
                                  block_size=block_size, capacity_pages=capacity_pages)


def split_infer(model, tokens, devices=2, *, name='split-once', block_size=2,
                capacity_pages=16):
    """One-shot split deployment forward pass (fresh cache each call).

    Convenience for checks that only need the last-position logits of a prompt
    against a sharded deployment; for cache reuse and migration scenarios use
    :func:`deploy_split` / :class:`SplitProjectionEngine` directly.
    """
    deployment = deploy_split(model, devices, name=name, block_size=block_size,
                              capacity_pages=capacity_pages)
    return deployment.run(tokens)


class SplitPrefixEngine:
    """``DecodeScheduler``-compatible engine backed by split deployments.

    It mirrors the small surface of :class:`~prefixpages.engine.PrefixEngine`
    used by :class:`~prefixpages.scheduling.DecodeScheduler`
    (``check_request`` and ``greedy_trace``), so token-by-token scheduling,
    speculative verification and correction work against projection-split
    deployments without the scheduler knowing about endpoints.
    """

    def __init__(self, block_size=2, capacity_pages=16):
        if type(block_size) is not int or block_size < 1:
            raise ValueError('block size must be a positive integer')
        if type(capacity_pages) is not int or capacity_pages < 1:
            raise ValueError('page capacity must be a positive integer')
        self._block_size = block_size
        self._capacity_pages = capacity_pages
        self._deployments = {}
        self._lock = RLock()

    def register(self, scope, model, endpoints=2, *, fleet=None, name=None):
        if not isinstance(scope, Scope) or not isinstance(model, Model):
            raise ValueError('register expects Scope and Model values')
        with self._lock:
            if scope in self._deployments:
                raise ValueError('scope already has a split deployment; replacement is not allowed')
            label = name or f'split:{scope.model}:{scope.adapter}'
            if fleet is not None:
                if endpoints is None or isinstance(endpoints, int):
                    raise ValueError('fleet registration requires a sequence of device ids')
                deployment = fleet.deploy(label, model, tuple(endpoints),
                                          block_size=self._block_size,
                                          capacity_pages=self._capacity_pages)
            else:
                deployment = SplitDeployment.deploy(
                    model, endpoints, name=label, block_size=self._block_size,
                    capacity_pages=self._capacity_pages)
            self._deployments[scope] = deployment
            return deployment.model_identity

    def _deployment(self, scope):
        try:
            return self._deployments[scope]
        except KeyError as exc:
            raise ValueError('unknown model or adapter scope') from exc

    def check_request(self, scope, tokens):
        deployment = self._deployment(scope)
        return validate_tokens(tokens, deployment.vocab_size), deployment.vocab_size

    def greedy_trace(self, scope, prompt, suffix=()):
        return self._deployment(scope).greedy_trace(prompt, suffix)

    def run(self, scope, tokens):
        return self._deployment(scope).run(tokens)

    def cold(self, scope, tokens):
        return self._deployment(scope).cold(tokens)

    def generate(self, scope, prompt, max_new_tokens, **kwargs):
        return self._deployment(scope).generate(prompt, max_new_tokens, **kwargs)

    def stats(self, scope=None):
        if scope is None:
            return {str(s): dep.stats() for s, dep in self._deployments.items()}
        return self._deployment(scope).stats()
