"""Projection weight sharding and compute endpoints (field devices).

A :class:`~prefixpages.model.Model` contains four projection matrices:

* ``embeddings`` is the vocabulary projection used by ``output.logits``
  (``logits[v] = dot(embeddings[v], context)``) and, because the fixture ties
  input and output embeddings, also the per-token input table;
* ``query`` / ``key`` / ``value`` are the square attention projections.

Every projection is split **by output row** across compute endpoints.  Row
sharding is exact: each output component is an independent dot product, so an
endpoint computes its own rows with the same ``linear.project`` helper as the
full deployment and the orchestrator only scatters the partial vectors back in
canonical index order.  The reconstructed vectors are therefore identical to
the full-model vectors (observed maximum absolute logit error ``0.0``).

A :class:`ProjectionShard` contains *only* the assigned rows.  A
:class:`ComputeEndpoint` never receives the full model: at load time it is handed
one shard and during service it only executes projections over those rows.
"""

from dataclasses import dataclass

from .linear import project
from .split_errors import EndpointOfflineError, ShardOwnershipError


def balanced_groups(size, parts):
    """Split ``range(size)`` into ``parts`` contiguous, balanced index groups.

    Groups are non-empty whenever ``parts <= size``; the extra remainder rows
    are assigned to the leading groups so the partition is deterministic.
    """
    if type(size) is not int or size < 1:
        raise ValueError('row count must be a positive integer')
    if type(parts) is not int or parts < 1:
        raise ValueError('endpoint count must be a positive integer')
    if parts > size:
        raise ValueError(
            f'cannot partition {size} projection rows across {parts} endpoints; '
            'each endpoint needs at least one row for this split scheme'
        )
    base, extra = divmod(size, parts)
    groups = []
    start = 0
    for index in range(parts):
        width = base + (1 if index < extra else 0)
        groups.append(tuple(range(start, start + width)))
        start += width
    return tuple(groups)


def _validate_groups(groups, size, parts, label):
    if len(groups) != parts:
        raise ValueError(f'{label} partition must have one group per endpoint')
    seen = []
    for group in groups:
        if any(type(index) is not int or not 0 <= index < size for index in group):
            raise ValueError(f'{label} shard index out of range: {group!r}')
        seen.extend(group)
    if sorted(seen) != list(range(size)):
        raise ValueError(f'{label} shard groups must partition all {size} rows exactly once')


@dataclass(frozen=True)
class ProjectionShard:
    """The complete projection-weight share assigned to one endpoint.

    ``vocab_indices`` indexes rows of ``Model.embeddings`` (the vocabulary /
    output projection); ``channel_indices`` indexes rows of ``query``, ``key``
    and ``value`` (the hidden channels).  The matrix tuples are the exact
    original row tuples for those indices — no row belonging to another
    endpoint is present.
    """

    device_id: str
    vocab_indices: tuple[int, ...]
    channel_indices: tuple[int, ...]
    embedding_rows: tuple[tuple[float, ...], ...]
    query_rows: tuple[tuple[float, ...], ...]
    key_rows: tuple[tuple[float, ...], ...]
    value_rows: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not isinstance(self.device_id, str) or not self.device_id:
            raise ValueError('shard device id must be a nonempty string')
        if len(self.embedding_rows) != len(self.vocab_indices):
            raise ValueError('embedding rows must align with vocab indices')
        for rows, indices, name in (
            (self.query_rows, self.channel_indices, 'query'),
            (self.key_rows, self.channel_indices, 'key'),
            (self.value_rows, self.channel_indices, 'value'),
        ):
            if len(rows) != len(indices):
                raise ValueError(f'{name} rows must align with channel indices')
            width = len(rows[0]) if rows else None
            if width is not None and any(len(row) != width for row in rows):
                raise ValueError(f'{name} rows must share one width')

    @property
    def vocab_row_count(self):
        return len(self.vocab_indices)

    @property
    def channel_row_count(self):
        return len(self.channel_indices)

    def inventory(self):
        """Return the row counts this shard holds for each projection matrix."""
        return {
            'vocab_rows': len(self.embedding_rows),
            'query_rows': len(self.query_rows),
            'key_rows': len(self.key_rows),
            'value_rows': len(self.value_rows),
        }

    def held_row_count(self):
        return sum(self.inventory().values())


def build_shards(model, device_ids, *, vocab_groups=None, channel_groups=None):
    """Partition a full :class:`~prefixpages.model.Model` into per-endpoint shards.

    ``device_ids`` is the ordered sequence of endpoint ids; group ``i`` is
    assigned to ``device_ids[i]``.  When explicit groups are omitted the rows
    are split with :func:`balanced_groups`.  Explicit groups must be tuples of
    index tuples that partition the row range exactly once.
    """
    device_ids = tuple(device_ids)
    if not device_ids:
        raise ValueError('at least one compute endpoint is required')
    if len(set(device_ids)) != len(device_ids):
        raise ValueError('endpoint ids must be unique')

    vocab_size = len(model.embeddings)
    width = model.width
    v_groups = tuple(vocab_groups) if vocab_groups is not None else balanced_groups(vocab_size, len(device_ids))
    c_groups = tuple(channel_groups) if channel_groups is not None else balanced_groups(width, len(device_ids))
    _validate_groups(v_groups, vocab_size, len(device_ids), 'vocabulary')
    _validate_groups(c_groups, width, len(device_ids), 'channel')

    shards = {}
    for device_id, vocab_index, channel_index in zip(device_ids, v_groups, c_groups, strict=True):
        shards[device_id] = ProjectionShard(
            device_id=device_id,
            vocab_indices=vocab_index,
            channel_indices=channel_index,
            embedding_rows=tuple(model.embeddings[index] for index in vocab_index),
            query_rows=tuple(model.query[index] for index in channel_index),
            key_rows=tuple(model.key[index] for index in channel_index),
            value_rows=tuple(model.value[index] for index in channel_index),
        )
    return shards


class ComputeEndpoint:
    """A simulated field compute device that serves one projection shard.

    During loading the deployment hands the endpoint its
    :class:`ProjectionShard` (and nothing else of the model).  During service
    the endpoint executes only the row projections it owns and returns
    partial vectors keyed by the canonical row indices.  ``online=False``
    models a device failure; every projection call then raises
    :class:`EndpointOfflineError`.
    """

    def __init__(self, device_id, shard=None, *, online=True):
        if not isinstance(device_id, str) or not device_id:
            raise ValueError('endpoint id must be a nonempty string')
        self.device_id = device_id
        self.shard = None
        self.online = bool(online)
        self.offline_reason = None
        self.projection_calls = 0
        self._vocab_rows = {}
        if shard is not None:
            self.load_shard(shard)

    # -- lifecycle ---------------------------------------------------------
    def load_shard(self, shard):
        if not isinstance(shard, ProjectionShard):
            raise TypeError('ComputeEndpoint.load_shard expects a ProjectionShard')
        if shard.device_id != self.device_id:
            raise ValueError(
                f'shard is assigned to {shard.device_id!r} but endpoint is {self.device_id!r}'
            )
        if self.shard is not None:
            raise RuntimeError(f'endpoint {self.device_id!r} already holds a projection shard')
        self.shard = shard
        self._vocab_rows = dict(zip(shard.vocab_indices, shard.embedding_rows, strict=True))
        return shard

    def detach_shard(self):
        """Move the held shard away (used by weight migration)."""
        shard = self.shard
        self.shard = None
        self._vocab_rows = {}
        return shard

    def offline(self, reason='device reported offline'):
        self.online = False
        self.offline_reason = reason

    def reconnect(self):
        self.online = True
        self.offline_reason = None

    def require_online(self):
        if not self.online:
            raise EndpointOfflineError(self.device_id, self.offline_reason or 'offline')

    # -- projection kernels (only over owned rows) -------------------------
    def embedding_row(self, token):
        """Return the raw input-embedding row for ``token`` if this device owns it."""
        self.require_online()
        try:
            return self._vocab_rows[token]
        except KeyError as exc:
            raise ShardOwnershipError(
                f'endpoint {self.device_id!r} does not hold embedding row for token {token}'
            ) from exc

    def partial_logits(self, context):
        """Compute this endpoint's vocabulary-score rows.

        Returns a tuple of ``(vocab_index, score)`` pairs in shard row order.
        """
        self.require_online()
        shard = self.shard
        if shard is None:
            raise ShardOwnershipError(f'endpoint {self.device_id!r} holds no projection shard')
        self.projection_calls += 1
        scores = project(shard.embedding_rows, context)
        return tuple(zip(shard.vocab_indices, scores, strict=True))

    def partial_channels(self, kind, vector):
        """Compute this endpoint's slice of a Q/K/V projection.

        ``kind`` is one of ``'query'``, ``'key'``, ``'value'``.  Returns
        ``(channel_index, value)`` pairs aligned with the shard channels.
        """
        self.require_online()
        shard = self.shard
        if shard is None:
            raise ShardOwnershipError(f'endpoint {self.device_id!r} holds no projection shard')
        if kind not in ('query', 'key', 'value'):
            raise ValueError(f'unknown projection kind: {kind!r}')
        self.projection_calls += 1
        rows = getattr(shard, f'{kind}_rows')
        values = project(rows, vector)
        return tuple(zip(shard.channel_indices, values, strict=True))

    # -- inspection --------------------------------------------------------
    @property
    def weights(self):
        """The projection weight matrices this device is allowed to hold.

        Returns only the rows of its assigned :class:`ProjectionShard`; a
        device never gets a view of any other endpoint's rows or the full
        model matrices.
        """
        if self.shard is None:
            return {}
        shard = self.shard
        return {
            'embeddings': shard.embedding_rows,
            'query': shard.query_rows,
            'key': shard.key_rows,
            'value': shard.value_rows,
        }

    def inventory(self):
        if self.shard is None:
            return {'online': self.online, 'shard': None, 'held_row_count': 0}
        return {'online': self.online, 'shard': self.shard.device_id, **self.shard.inventory(),
                'held_row_count': self.shard.held_row_count(), 'projection_calls': self.projection_calls}

    def __repr__(self):
        held = self.shard.held_row_count() if self.shard is not None else 0
        state = 'online' if self.online else 'offline'
        return f'ComputeEndpoint({self.device_id!r}, {state}, rows={held})'
