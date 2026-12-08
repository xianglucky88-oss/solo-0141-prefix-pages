"""Coordinator and generation sessions for vocabulary shards.

The coordinator performs a two-pass deterministic merge:

1. Each shard reduces its temperature-scaled scores to a local maximum and an
   exponential sum.  The coordinator combines only those digests to obtain the
   global stable-softmax denominator.
2. Sorted shard streams are merged with a one-record heap.  The first pass
   finds the shortest global mass prefix and its total mass without retaining
   the prefix.
3. The second pass replays the same merge and applies the seed draw to the
   prefix-normalized weights.

At any instant the coordinator retains one head record per active shard plus
the current record.  It therefore never stores a complete vocabulary vector,
even when the nucleus prefix covers almost the whole vocabulary.
"""

from __future__ import annotations

import heapq
import inspect
import random
from collections import deque
from dataclasses import dataclass, field, replace
from math import exp, fsum
from threading import RLock
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .sampling import (
    SamplingConfig,
    SamplingContext,
    SamplingError,
    SamplingResult,
    ShardBatch,
    ShardDigest,
    TokenRecord,
    resolve_uniform,
)

__all__ = [
    "VocabShard",
    "ShardWorker",
    "Worker",
    "Shard",
    "TokenScore",
    "validate_shard_partition",
    "make_even_shards",
    "SamplingCoordinator",
    "ShardedSampler",
    "DistributedSampler",
    "VocabularyCoordinator",
    "ShardCoordinator",
    "Coordinator",
    "ResourceMeter",
    "DistributedGenerationStatus",
    "DistributedSamplingSession",
    "ShardedGenerationSession",
    "DistributedGenerationCoordinator",
    "sample_sharded_scores",
    "sharded_sample",
    "distributed_sample",
]


ScoreSource = Mapping[int, float] | Sequence[float] | Callable[..., float]

WORKER_COUNT_DEFAULT = 4


@dataclass
class ResourceMeter:
    """Observability for the coordinator's single-step resident footprint."""

    records_received: int = 0
    total_records_received: int = 0
    peak_resident_records: int = 0
    peak_score_values: int = 0
    peak_weight_values: int = 0
    peak_score_weight_entries: int = 0
    steps: int = 0

    def reset_step(self) -> None:
        self.records_received = 0
        self.peak_resident_records = 0
        self.peak_score_values = 0
        self.peak_weight_values = 0
        self.peak_score_weight_entries = 0

    def add_records(self, count: int = 1) -> None:
        self.records_received += count
        self.total_records_received += count

    def observe_resident(self, resident_records: int) -> None:
        self.peak_resident_records = max(self.peak_resident_records, resident_records)
        # Every resident token record carries one score value and one weight.
        self.peak_score_values = max(self.peak_score_values, resident_records)
        self.peak_weight_values = max(self.peak_weight_values, resident_records)
        self.peak_score_weight_entries = max(
            self.peak_score_weight_entries, 2 * resident_records
        )

    @property
    def peak_score_weight_count(self) -> int:
        return self.peak_score_values + self.peak_weight_values


class VocabShard:
    """A disjoint, possibly non-contiguous vocabulary shard owned by one worker."""

    def __init__(
        self,
        shard_id: Any,
        token_ids: Sequence[int],
        scores: ScoreSource,
    ) -> None:
        if not token_ids:
            raise SamplingError("a vocabulary shard must contain at least one token")
        ids = tuple(token_ids)
        if any(type(token) is not int or token < 0 for token in ids):
            raise SamplingError("shard token IDs must be non-negative integers")
        if len(set(ids)) != len(ids):
            raise SamplingError(f"shard {shard_id!r} contains duplicate token IDs")
        self.shard_id = shard_id
        self.token_ids = ids
        self._scores = scores
        self.records_emitted = 0

    @classmethod
    def from_mapping(cls, shard_id: Any, scores: Mapping[int, float]) -> "VocabShard":
        return cls(shard_id, tuple(sorted(scores)), scores)

    @classmethod
    def from_full_scores(
        cls, shard_id: Any, token_ids: Sequence[int], full_scores: Sequence[float] | Mapping[int, float]
    ) -> "VocabShard":
        if isinstance(full_scores, Mapping):
            source = {int(token_id): float(full_scores[token_id]) for token_id in token_ids}
        else:
            if len(full_scores) < max(token_ids) + 1:
                raise SamplingError("full score vector is shorter than a shard token ID")
            source = tuple(float(full_scores[token_id]) for token_id in token_ids)
        return cls(shard_id, token_ids, source)

    def raw_score(
        self,
        token_id: int,
        context: SamplingContext | None = None,
        config: SamplingConfig | None = None,
    ) -> float:
        source = self._scores
        if isinstance(source, Mapping):
            if token_id not in source:
                raise SamplingError(f"shard {self.shard_id!r} has no score for token {token_id}")
            return float(source[token_id])
        if callable(source):
            return self._call_score_provider(source, token_id, context, config)
        if len(source) != len(self.token_ids):
            raise SamplingError(
                "sequence score source must be aligned with this shard's token_ids"
            )
        return float(source[self.token_ids.index(token_id)])

    @staticmethod
    def _call_score_provider(
        source: Callable[..., float],
        token_id: int,
        context: SamplingContext | None,
        config: SamplingConfig | None,
    ) -> float:
        """Call one-argument providers and context-aware ``(id, context, config)`` providers."""

        try:
            parameters = list(inspect.signature(source).parameters.values())
        except (TypeError, ValueError):
            return float(source(token_id))
        positional = sum(
            parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for parameter in parameters
        )
        has_var_keyword = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
        )
        has_var_positional = any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters
        )
        if has_var_keyword or has_var_positional or positional >= 3:
            return float(source(token_id, context, config))
        if positional == 2:
            return float(source(token_id, context))
        return float(source(token_id))

    def _sorted_records(
        self, context: SamplingContext, config: SamplingConfig
    ) -> tuple[TokenRecord, ...]:
        records: list[TokenRecord] = []
        for local_rank, token_id in enumerate(self.token_ids):
            raw_score = self.raw_score(token_id, context, config)
            count = int(context.counts.get(token_id, 0))
            penalty = config.frequency_penalty * count
            if config.presence_penalty and count > 0:
                penalty += config.presence_penalty
            adjusted = raw_score - penalty
            scaled = adjusted / config.temperature
            records.append(
                TokenRecord(
                    token_id=token_id,
                    score=raw_score,
                    shard_id=self.shard_id,
                    occurrence_count=count,
                    penalty_applied=penalty,
                    adjusted_score=adjusted,
                    temperature=config.temperature,
                    scaled_score=scaled,
                    local_rank=local_rank,
                )
            )
        # Global weight order is monotonic in temperature-scaled score.  The
        # explicit ID tie-break makes equal weights deterministic.
        records.sort(key=lambda record: (-record.scaled_score, record.token_id))
        for rank, record in enumerate(records):
            object.__setattr__(record, "local_rank", rank)
        return tuple(records)

    def digest(self, context: SamplingContext, config: SamplingConfig) -> ShardDigest:
        records = self._sorted_records(context, config)
        maximum = max(record.scaled_score if record.scaled_score is not None else record.score
                      for record in records)
        shifted_sum = fsum(
            exp((record.scaled_score if record.scaled_score is not None else record.score) - maximum)
            for record in records
        )
        return ShardDigest(self.shard_id, len(records), maximum, shifted_sum)

    def stream(
        self, context: SamplingContext, config: SamplingConfig
    ) -> Iterator[TokenRecord]:
        """Yield this shard's sorted records one at a time.

        The sorted tuple is constructed inside the worker generator; the
        coordinator only holds the yielded head/record in its merge heap.
        """

        for record in self._sorted_records(context, config):
            self.records_emitted += 1
            yield record

    def fetch_batch(
        self,
        context: SamplingContext,
        config: SamplingConfig,
        cursor: int = 0,
        limit: int = 1,
    ) -> ShardBatch:
        if type(cursor) is not int or cursor < 0:
            raise SamplingError("cursor must be a non-negative integer")
        if type(limit) is not int or limit < 1:
            raise SamplingError("limit must be a positive integer")
        records = self._sorted_records(context, config)
        batch = records[cursor : cursor + limit]
        self.records_emitted += len(batch)
        next_cursor = cursor + len(batch)
        return ShardBatch(
            shard_id=self.shard_id,
            records=batch,
            cursor=cursor,
            next_cursor=next_cursor if next_cursor < len(records) else None,
            exhausted=next_cursor >= len(records),
        )

    def handle(self, request: Any) -> Any:
        """Small message-handler convenience for protocol-style workers."""

        if not isinstance(request, Mapping):
            raise SamplingError("worker request must be a mapping")
        context = request["context"]
        config = request.get("config", SamplingConfig())
        phase = request.get("phase", "stream")
        if phase == "digest":
            return self.digest(context, config)
        if phase == "batch":
            return self.fetch_batch(
                context, config, int(request.get("cursor", 0)), int(request.get("limit", 1))
            )
        if phase == "stream":
            return tuple(self.stream(context, config))
        raise SamplingError(f"unknown worker phase: {phase!r}")


ShardWorker = VocabShard


def validate_shard_partition(vocab_size: int, workers: Iterable[VocabShard]) -> tuple[int, ...]:
    if type(vocab_size) is not int or vocab_size <= 0:
        raise SamplingError("vocab_size must be a positive integer")
    seen: set[int] = set()
    worker_ids: set[Any] = set()
    for worker in workers:
        if worker.shard_id in worker_ids:
            raise SamplingError(f"duplicate worker/shard ID: {worker.shard_id!r}")
        worker_ids.add(worker.shard_id)
        for token_id in worker.token_ids:
            if not 0 <= token_id < vocab_size:
                raise SamplingError(
                    f"shard {worker.shard_id!r} contains token {token_id} outside vocabulary"
                )
            if token_id in seen:
                raise SamplingError(f"token {token_id} is assigned to more than one shard")
            seen.add(token_id)
    missing = set(range(vocab_size)) - seen
    if missing:
        raise SamplingError(f"vocabulary shards are missing {len(missing)} token IDs")
    return tuple(sorted(seen))


def make_even_shards(
    vocab_size: int,
    worker_count: int,
    scores: ScoreSource,
    *,
    noncontiguous: bool = False,
    shard_cls: type[VocabShard] = VocabShard,
) -> tuple[VocabShard, ...]:
    """Create evenly sized shards.

    With ``noncontiguous=False`` each worker gets a contiguous ID range.  With
    ``noncontiguous=True`` IDs are round-robin assigned, exercising arbitrary
    shard ordering.  ``vocab_size`` must be divisible by ``worker_count`` for
    the advertised equal split (for example 1024 / 4).
    """

    if type(worker_count) is not int or worker_count < 1:
        raise SamplingError("worker_count must be a positive integer")
    if vocab_size % worker_count != 0:
        raise SamplingError("even shards require vocab_size to be divisible by worker_count")
    shards: list[VocabShard] = []
    if noncontiguous:
        for shard_index in range(worker_count):
            token_ids = tuple(range(shard_index, vocab_size, worker_count))
            shards.append(
                shard_cls.from_full_scores(shard_index, token_ids, scores)
            )
    else:
        width = vocab_size // worker_count
        for shard_index in range(worker_count):
            start = shard_index * width
            token_ids = tuple(range(start, start + width))
            shards.append(
                shard_cls.from_full_scores(shard_index, token_ids, scores)
            )
    return tuple(shards)


class SamplingCoordinator:
    """Merge vocabulary shards and replay the full-reference sampling result."""

    def __init__(
        self,
        workers: Iterable[VocabShard] | Mapping[Any, VocabShard],
        *,
        vocab_size: int | None = None,
        config: SamplingConfig | None = None,
        validate_partition: bool = True,
    ) -> None:
        if isinstance(workers, Mapping):
            worker_tuple = tuple(workers.values())
        else:
            worker_tuple = tuple(workers)
        if not worker_tuple:
            raise SamplingError("at least one vocabulary worker is required")
        self.workers: tuple[VocabShard, ...] = worker_tuple
        self.config = config or SamplingConfig()
        if vocab_size is None:
            vocab_size = max(
                token_id for worker in self.workers for token_id in worker.token_ids
            ) + 1
        self.vocab_size = vocab_size
        self.meter = ResourceMeter()
        self.last_result: SamplingResult | None = None
        if validate_partition:
            validate_shard_partition(vocab_size, self.workers)

    @staticmethod
    def _heap_key(record: TokenRecord) -> tuple[float, int]:
        assert record.weight is not None
        return (-record.weight, record.token_id)

    def _normalization(
        self, context: SamplingContext, config: SamplingConfig
    ) -> tuple[float, float]:
        digests = [worker.digest(context, config) for worker in self.workers]
        global_max = max(digest.max_scaled_score for digest in digests)
        # Convert each shard's local shifted sum to the global maximum scale.
        contributions = [
            digest.shifted_exp_sum * exp(digest.max_scaled_score - global_max)
            for digest in digests
        ]
        denominator = fsum(contributions)
        if not denominator > 0:
            raise SamplingError("could not compute a positive softmax denominator")
        return global_max, denominator

    def _iter_ordered(
        self,
        context: SamplingContext,
        config: SamplingConfig,
        global_max: float,
        denominator: float,
        meter: ResourceMeter,
    ) -> Iterator[TokenRecord]:
        streams: dict[Any, Iterator[TokenRecord]] = {}
        heap: list[tuple[tuple[float, int], int, TokenRecord]] = []
        sequence = 0
        for worker in self.workers:
            stream = worker.stream(context, config)
            streams[worker.shard_id] = stream
            try:
                record = next(stream)
            except StopIteration:
                continue
            meter.add_records(1)
            weighted = replace(
                record,
                weight=exp((record.scaled_score or record.score) - global_max) / denominator,
            )
            heapq.heappush(heap, (self._heap_key(weighted), sequence, weighted))
            sequence += 1
        meter.observe_resident(len(heap))

        while heap:
            _, _, record = heapq.heappop(heap)
            meter.observe_resident(len(heap) + 1)
            yield record

            stream = streams[record.shard_id]
            try:
                next_record = next(stream)
            except StopIteration:
                continue
            meter.add_records(1)
            weighted_next = replace(
                next_record,
                weight=exp(
                    (next_record.scaled_score or next_record.score) - global_max
                )
                / denominator,
            )
            heapq.heappush(
                heap, (self._heap_key(weighted_next), sequence, weighted_next)
            )
            sequence += 1
            meter.observe_resident(len(heap))

    def sample(
        self,
        prompt: Sequence[int] = (),
        published: Sequence[int] = (),
        *,
        counts: Mapping[int, int] | None = None,
        context: SamplingContext | None = None,
        config: SamplingConfig | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        penalty: float | None = None,
        presence_penalty: float | None = None,
        seed: int | str | bytes | None = None,
        uniform: float | None = None,
        rng: random.Random | None = None,
        session_id: str | None = None,
        step: int = 0,
    ) -> SamplingResult:
        """Run one exact distributed sampling step."""

        if context is None:
            config = self._resolve_config(
                config,
                temperature=temperature,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                penalty=penalty,
                presence_penalty=presence_penalty,
            )
            context = SamplingContext(
                prompt=prompt,
                published=published,
                counts=counts,
                step=step,
                session_id=session_id,
            )
        else:
            config = config or self.config
        if penalty is not None and frequency_penalty is None:
            # Convenience for callers using the domain word "penalty".
            config = replace(config, frequency_penalty=penalty)

        draw = resolve_uniform(
            uniform=uniform,
            seed=seed if seed is not None else config.seed,
            rng=rng,
        )
        meter = self.meter
        meter.reset_step()
        meter.steps += 1

        global_max, denominator = self._normalization(context, config)

        # Pass 1: shortest prefix reaching the full-vocabulary mass threshold.
        prefix_mass = 0.0
        prefix_length = 0
        cutoff: TokenRecord | None = None
        first_pass = self._iter_ordered(
            context, config, global_max, denominator, meter
        )
        try:
            for position, record in enumerate(first_pass, start=1):
                prefix_mass += record.weight or 0.0
                prefix_length = position
                cutoff = record
                if prefix_mass >= config.top_p:
                    break
        finally:
            first_pass.close()
        if cutoff is None:
            raise SamplingError("no token records were available for sampling")

        # Pass 2: deterministic draw over the same ordered prefix.  Replaying
        # the streams avoids retaining the nearly-full prefix on the coordinator.
        selected_token = cutoff.token_id
        cumulative = 0.0
        second_pass = self._iter_ordered(
            context, config, global_max, denominator, meter
        )
        try:
            for position, record in enumerate(second_pass, start=1):
                normalized_weight = (record.weight or 0.0) / prefix_mass
                cumulative += normalized_weight
                if draw < cumulative:
                    selected_token = record.token_id
                    break
                if position >= prefix_length:
                    selected_token = cutoff.token_id
                    break
        finally:
            second_pass.close()

        result = SamplingResult(
            token=selected_token,
            uniform=draw,
            prefix_mass=prefix_mass,
            prefix_length=prefix_length,
            records_received=meter.records_received,
            peak_resident_records=meter.peak_resident_records,
            peak_score_weight_entries=meter.peak_score_weight_entries,
            peak_score_weight_count=meter.peak_score_weight_count,
            shard_count=len(self.workers),
        )
        self.last_result = result
        return result

    @staticmethod
    def _resolve_config(
        config: SamplingConfig | None,
        *,
        temperature: float | None,
        top_p: float | None,
        frequency_penalty: float | None,
        penalty: float | None,
        presence_penalty: float | None,
    ) -> SamplingConfig:
        if config is not None:
            if penalty is not None and frequency_penalty is None:
                return replace(config, frequency_penalty=penalty)
            return config
        kwargs: dict[str, Any] = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if frequency_penalty is not None:
            kwargs["frequency_penalty"] = frequency_penalty
        if penalty is not None:
            kwargs["frequency_penalty"] = penalty
        if presence_penalty is not None:
            kwargs["presence_penalty"] = presence_penalty
        return SamplingConfig(**kwargs)


ShardedSampler = SamplingCoordinator


@dataclass(frozen=True)
class DistributedGenerationStatus:
    request_id: str
    state: str
    tokens: tuple[int, ...]
    step: int
    remaining: int | None
    stopped_by: str | None
    last_uniform: float | None
    last_prefix_length: int | None


class DistributedSamplingSession:
    """A replayable generation session backed by a sharded coordinator."""

    def __init__(
        self,
        request_id: str,
        coordinator: SamplingCoordinator,
        prompt: Sequence[int],
        *,
        config: SamplingConfig | None = None,
        seed: int | str | bytes | None = None,
        rng: random.Random | None = None,
        draws: Iterable[float] | None = None,
        eos: int | None = None,
        max_new_tokens: int | None = None,
    ) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise SamplingError("request_id must be a non-empty string")
        prompt_tuple = tuple(prompt)
        if not prompt_tuple or any(type(token) is not int for token in prompt_tuple):
            raise SamplingError("prompt must be a non-empty integer token sequence")
        if eos is not None and (type(eos) is not int or eos < 0):
            raise SamplingError("eos must be a non-negative integer token ID")
        if max_new_tokens is not None and (
            type(max_new_tokens) is not int or max_new_tokens < 1
        ):
            raise SamplingError("max_new_tokens must be a positive integer")
        self.request_id = request_id
        self.coordinator = coordinator
        self.prompt = prompt_tuple
        self.config = config or coordinator.config
        self.eos = eos
        self.max_new_tokens = max_new_tokens
        self.tokens: list[int] = []
        self.state = "ready"
        self.stopped_by: str | None = None
        self.last_uniform: float | None = None
        self.last_result: SamplingResult | None = None
        self._rng = rng if rng is not None else (random.Random(seed) if seed is not None else random.Random())
        self._draws = iter(draws) if draws is not None else None

    @property
    def step_count(self) -> int:
        return len(self.tokens)

    def _next_uniform(self) -> float:
        if self._draws is not None:
            try:
                value = next(self._draws)
            except StopIteration as exc:
                raise SamplingError("not enough deterministic draws supplied") from exc
            return resolve_uniform(uniform=value)
        return float(self._rng.random())

    def counts(self) -> dict[int, int]:
        from .sampling import count_token_occurrences

        return count_token_occurrences((*self.prompt, *self.tokens))

    def step(
        self, *, uniform: float | None = None, config: SamplingConfig | None = None
    ) -> SamplingResult:
        if self.state != "ready":
            raise SamplingError(f"session {self.request_id!r} is {self.state}")
        draw = self._next_uniform() if uniform is None else resolve_uniform(uniform=uniform)
        result = self.coordinator.sample(
            prompt=self.prompt,
            published=tuple(self.tokens),
            config=config or self.config,
            uniform=draw,
            session_id=self.request_id,
            step=len(self.tokens),
        )
        token = result.token
        self.tokens.append(token)
        self.last_uniform = draw
        self.last_result = result
        # Terminal handling happens exactly once, immediately after delivery.
        if self.eos is not None and token == self.eos:
            self.state = "finished"
            self.stopped_by = "eos"
        elif self.max_new_tokens is not None and len(self.tokens) >= self.max_new_tokens:
            self.state = "finished"
            self.stopped_by = "limit"
        return result

    def run(self, max_steps: int | None = None) -> DistributedGenerationStatus:
        emitted = 0
        while self.state == "ready":
            if max_steps is not None and emitted >= max_steps:
                break
            self.step()
            emitted += 1
        return self.snapshot()

    def pause(self) -> DistributedGenerationStatus:
        if self.state != "ready":
            raise SamplingError("only ready sessions can be paused")
        self.state = "paused"
        return self.snapshot()

    def resume(self) -> DistributedGenerationStatus:
        if self.state != "paused":
            raise SamplingError("only paused sessions can be resumed")
        self.state = "ready"
        return self.snapshot()

    def cancel(self) -> DistributedGenerationStatus:
        if self.state in {"ready", "paused"}:
            self.state = "cancelled"
            self.stopped_by = "client"
        return self.snapshot()

    def snapshot(self) -> DistributedGenerationStatus:
        remaining = None
        if self.max_new_tokens is not None:
            remaining = self.max_new_tokens - len(self.tokens)
        return DistributedGenerationStatus(
            request_id=self.request_id,
            state=self.state,
            tokens=tuple(self.tokens),
            step=len(self.tokens),
            remaining=remaining,
            stopped_by=self.stopped_by,
            last_uniform=self.last_uniform,
            last_prefix_length=(
                self.last_result.prefix_length if self.last_result is not None else None
            ),
        )


ShardedGenerationSession = DistributedSamplingSession


@dataclass(frozen=True)
class DistributedStepEvent:
    request_id: str
    offset: int
    token: int
    uniform: float
    prefix_length: int
    state: str
    stopped_by: str | None


class DistributedGenerationCoordinator:
    """Round-robin interleaving of replayable sharded generation sessions."""

    def __init__(
        self,
        sampler: SamplingCoordinator | None = None,
        *,
        workers: Iterable[VocabShard] | Mapping[Any, VocabShard] | None = None,
        vocab_size: int | None = None,
        config: SamplingConfig | None = None,
    ) -> None:
        if sampler is None:
            if workers is None:
                raise SamplingError("either a sampler or vocabulary workers are required")
            sampler = SamplingCoordinator(workers, vocab_size=vocab_size, config=config)
        self.sampler = sampler
        self._sessions: dict[str, DistributedSamplingSession] = {}
        self._ready: deque[str] = deque()
        self._lock = RLock()

    def submit(
        self,
        request_id: str,
        prompt: Sequence[int],
        *,
        config: SamplingConfig | None = None,
        seed: int | str | bytes | None = None,
        rng: random.Random | None = None,
        draws: Iterable[float] | None = None,
        eos: int | None = None,
        max_new_tokens: int | None = None,
    ) -> DistributedGenerationStatus:
        with self._lock:
            if request_id in self._sessions:
                raise SamplingError(f"request ID is already in use: {request_id!r}")
            if self.sampler.vocab_size is not None and eos is not None:
                if type(eos) is not int or not 0 <= eos < self.sampler.vocab_size:
                    raise SamplingError("eos is outside the vocabulary")
            session = DistributedSamplingSession(
                request_id,
                self.sampler,
                prompt,
                config=config,
                seed=seed,
                rng=rng,
                draws=draws,
                eos=eos,
                max_new_tokens=max_new_tokens,
            )
            self._sessions[request_id] = session
            self._ready.append(request_id)
            return session.snapshot()

    def status(self, request_id: str) -> DistributedGenerationStatus:
        with self._lock:
            return self._sessions[request_id].snapshot()

    def step(self, request_id: str, *, uniform: float | None = None) -> DistributedStepEvent:
        with self._lock:
            session = self._sessions[request_id]
            offset = len(session.tokens)
            result = session.step(uniform=uniform)
            return DistributedStepEvent(
                request_id,
                offset,
                result.token,
                result.uniform,
                result.prefix_length,
                session.state,
                session.stopped_by,
            )

    def tick(self, token_budget: int = 1) -> tuple[DistributedStepEvent, ...]:
        if type(token_budget) is not int or token_budget < 1:
            raise SamplingError("token_budget must be a positive integer")
        events: list[DistributedStepEvent] = []
        with self._lock:
            while self._ready and token_budget > 0:
                request_id = self._ready[0]
                session = self._sessions[request_id]
                self._ready.popleft()
                offset = len(session.tokens)
                result = session.step()
                events.append(
                    DistributedStepEvent(
                        request_id,
                        offset,
                        result.token,
                        result.uniform,
                        result.prefix_length,
                        session.state,
                        session.stopped_by,
                    )
                )
                token_budget -= 1
                if session.state == "ready":
                    self._ready.append(request_id)
        return tuple(events)

    def pause(self, request_id: str) -> DistributedGenerationStatus:
        with self._lock:
            session = self._sessions[request_id]
            if session.state == "ready" and request_id in self._ready:
                self._ready.remove(request_id)
            return session.pause()

    def resume(self, request_id: str) -> DistributedGenerationStatus:
        with self._lock:
            session = self._sessions[request_id]
            status = session.resume()
            self._ready.append(request_id)
            return status

    def cancel(self, request_id: str) -> DistributedGenerationStatus:
        with self._lock:
            session = self._sessions[request_id]
            if request_id in self._ready:
                self._ready.remove(request_id)
            return session.cancel()

    def collect(self, request_id: str) -> DistributedGenerationStatus:
        with self._lock:
            session = self._sessions[request_id]
            if session.state not in {"finished", "cancelled"}:
                raise SamplingError("only terminal sessions can be collected")
            status = session.snapshot()
            if request_id in self._ready:
                self._ready.remove(request_id)
            del self._sessions[request_id]
            return status


# Compatibility aliases for protocol-oriented callers and tests.
DistributedSampler = SamplingCoordinator
VocabularyCoordinator = SamplingCoordinator
ShardCoordinator = SamplingCoordinator
Coordinator = SamplingCoordinator
Worker = VocabShard
Shard = VocabShard
TokenScore = TokenRecord


def sample_sharded_scores(
    scores: ScoreSource,
    *,
    worker_count: int = WORKER_COUNT_DEFAULT,
    vocab_size: int | None = None,
    noncontiguous: bool = False,
    **sample_kwargs: Any,
) -> SamplingResult:
    """Build an even four-way (or caller-specified) partition and sample once."""

    size = vocab_size if vocab_size is not None else len(scores)  # type: ignore[arg-type]
    shards = make_even_shards(
        int(size), worker_count, scores, noncontiguous=noncontiguous
    )
    coordinator = SamplingCoordinator(shards, vocab_size=int(size))
    return coordinator.sample(**sample_kwargs)


sharded_sample = sample_sharded_scores
distributed_sample = sample_sharded_scores
