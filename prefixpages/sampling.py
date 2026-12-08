"""Deterministic probability sampling for a vocabulary split across workers.

The module keeps the numerical reference implementation and the small data
contracts used by the sharded coordinator.  The reference path deliberately
materialises one complete vocabulary vector; the distributed path in
:mod:`prefixpages.distributed_sampler` never asks the coordinator to retain a
complete vocabulary.

Ordering is fixed by ``(-weight, global_token_id)``.  A draw ``u`` is searched
over half-open segments ``[previous_cumulative, current_cumulative)``; when a
cumulative endpoint is exactly ``u`` the next token is selected.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from math import exp, fsum, isfinite
from typing import Any, Callable, Iterable, Mapping, Sequence

from .softmax import weights as stable_softmax_weights

__all__ = [
    "SamplingError",
    "SamplingConfig",
    "SamplingContext",
    "TokenRecord",
    "ShardDigest",
    "ShardBatch",
    "SamplingResult",
    "count_token_occurrences",
    "visible_counts",
    "penalized_score",
    "apply_penalties",
    "scaled_logits",
    "normalized_weights",
    "ordered_token_ids",
    "shortest_mass_prefix",
    "seed_uniform",
    "resolve_uniform",
    "choose_cumulative",
    "sample_weights",
    "reference_sample",
]


class SamplingError(ValueError):
    """Base class for sampling configuration and protocol errors."""


@dataclass(frozen=True)
class SamplingConfig:
    """Caller-controlled sampling parameters.

    ``frequency_penalty`` is subtracted once for every occurrence of a token in
    the visible prompt and already-published generation history.
    ``presence_penalty`` is subtracted once for any token with a positive count.
    """

    temperature: float = 1.0
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    penalty: float | None = None
    presence_penalty: float = 0.0
    seed: int | str | bytes | None = None
    renormalize_prefix: bool = True

    def __post_init__(self) -> None:
        for name in ("temperature", "top_p", "frequency_penalty", "presence_penalty"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SamplingError(f"{name} must be a number")
            if not isfinite(float(value)):
                raise SamplingError(f"{name} must be finite")
        if self.penalty is not None:
            if isinstance(self.penalty, bool) or not isinstance(self.penalty, (int, float)):
                raise SamplingError("penalty must be a number")
            if not isfinite(float(self.penalty)) or self.penalty < 0:
                raise SamplingError("penalty must be finite and non-negative")
            # ``penalty`` is the concise name for the per-occurrence penalty.
            # Normalize it into the stored frequency-penalty field so later
            # ``replace`` calls cannot resurrect the alias.
            object.__setattr__(self, "frequency_penalty", float(self.penalty))
            object.__setattr__(self, "penalty", None)
        if self.temperature <= 0:
            raise SamplingError("temperature must be positive")
        if not 0.0 < self.top_p <= 1.0:
            raise SamplingError("top_p must be in (0, 1]")
        if self.frequency_penalty < 0 or self.presence_penalty < 0:
            raise SamplingError("penalties must be non-negative")

    @property
    def per_occurrence_penalty(self) -> float:
        return float(self.frequency_penalty)


@dataclass(frozen=True)
class SamplingContext:
    """Canonical visible history for one sampling step.

    The prompt and published tuple are the only history used for occurrence
    counts.  Worker replies belonging to an earlier or later canonical step do
    not mutate this context.
    """

    prompt: tuple[int, ...] = ()
    published: tuple[int, ...] = ()
    counts: Mapping[int, int] | None = None
    step: int = 0
    session_id: str | None = None

    def __post_init__(self) -> None:
        prompt = tuple(self.prompt)
        published = tuple(self.published)
        for label, tokens in (("prompt", prompt), ("published", published)):
            if any(type(token) is not int for token in tokens):
                raise SamplingError(f"{label} must contain integer token IDs")
        counts = dict(self.counts) if self.counts is not None else count_token_occurrences(
            (*prompt, *published)
        )
        if any(type(token) is not int or count < 0 for token, count in counts.items()):
            raise SamplingError("counts must map integer token IDs to non-negative counts")
        if type(self.step) is not int or self.step < 0:
            raise SamplingError("step must be a non-negative integer")
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "published", published)
        object.__setattr__(self, "counts", counts)

    @property
    def history(self) -> tuple[int, ...]:
        return (*self.prompt, *self.published)


@dataclass(frozen=True)
class TokenRecord:
    """One globally identified token score and its optional global weight."""

    token_id: int
    score: float
    shard_id: Any = None
    occurrence_count: int = 0
    penalty_applied: float = 0.0
    adjusted_score: float | None = None
    temperature: float = 1.0
    scaled_score: float | None = None
    weight: float | None = None
    local_rank: int | None = None

    def __post_init__(self) -> None:
        if type(self.token_id) is not int or self.token_id < 0:
            raise SamplingError("token_id must be a non-negative integer")
        if not isfinite(float(self.score)):
            raise SamplingError("score must be finite")
        if self.weight is not None and not isfinite(float(self.weight)):
            raise SamplingError("weight must be finite")

    @property
    def token(self) -> int:
        """Alias used by protocols that name the field ``token``."""

        return self.token_id

    @property
    def logit(self) -> float:
        """The temperature-scaled score used for ordering."""

        return self.scaled_score if self.scaled_score is not None else self.score


@dataclass(frozen=True)
class ShardDigest:
    """Reduction data for one disjoint vocabulary shard."""

    shard_id: Any
    token_count: int
    max_scaled_score: float
    shifted_exp_sum: float


@dataclass(frozen=True)
class ShardBatch:
    """A bounded batch of sorted token records from one shard."""

    shard_id: Any
    records: tuple[TokenRecord, ...]
    cursor: int = 0
    next_cursor: int | None = None
    exhausted: bool = False


@dataclass(frozen=True)
class SamplingResult:
    token: int
    uniform: float
    prefix: tuple[int, ...] = ()
    prefix_mass: float | None = None
    prefix_length: int = 0
    weights: tuple[float, ...] | None = None
    order: tuple[int, ...] | None = None
    adjusted_scores: tuple[float, ...] | None = None
    records_received: int = 0
    peak_resident_records: int = 0
    peak_score_weight_entries: int = 0
    peak_score_weight_count: int = 0
    shard_count: int = 0

    @property
    def token_id(self) -> int:
        return self.token


def count_token_occurrences(tokens: Iterable[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for token in tokens:
        if type(token) is not int:
            raise SamplingError("token IDs must be integers")
        counts[token] = counts.get(token, 0) + 1
    return counts


def visible_counts(
    prompt: Sequence[int] = (),
    published: Sequence[int] = (),
    counts: Mapping[int, int] | None = None,
) -> dict[int, int]:
    """Return counts for the actually visible prompt plus published tokens."""

    if counts is not None:
        return dict(counts)
    return count_token_occurrences((*prompt, *published))


def penalized_score(
    score: float,
    token_id: int,
    counts: Mapping[int, int],
    *,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    penalty: float | None = None,
) -> float:
    """Subtract per-occurrence and optional one-time presence penalties."""

    if penalty is not None:
        frequency_penalty = penalty
    occurrence_count = int(counts.get(token_id, 0))
    result = float(score) - float(frequency_penalty) * occurrence_count
    if presence_penalty and occurrence_count > 0:
        result -= float(presence_penalty)
    return result


def apply_penalties(
    scores: Sequence[float] | Mapping[int, float],
    counts: Mapping[int, int],
    *,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    penalty: float | None = None,
    vocab_size: int | None = None,
) -> tuple[float, ...]:
    if isinstance(scores, Mapping):
        size = vocab_size or (max(scores) + 1 if scores else 0)
        return tuple(
            penalized_score(
                float(scores[token_id]),
                token_id,
                counts,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                penalty=penalty,
            )
            for token_id in range(size)
        )
    return tuple(
        penalized_score(
            float(score),
            token_id,
            counts,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            penalty=penalty,
        )
        for token_id, score in enumerate(scores)
    )


def scaled_logits(adjusted_scores: Sequence[float], temperature: float) -> tuple[float, ...]:
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise SamplingError("temperature must be a number")
    if not isfinite(float(temperature)) or temperature <= 0:
        raise SamplingError("temperature must be positive and finite")
    return tuple(float(score) / float(temperature) for score in adjusted_scores)


def normalized_weights(scaled_scores: Sequence[float]) -> tuple[float, ...]:
    """Stable softmax weights, using the same reduction as the core model."""

    return stable_softmax_weights(scaled_scores)


def ordered_token_ids(weights: Sequence[float]) -> tuple[int, ...]:
    """Weight descending, with global token ID ascending for exact ties."""

    return tuple(sorted(range(len(weights)), key=lambda token_id: (-weights[token_id], token_id)))


def shortest_mass_prefix(
    order: Sequence[int], weights: Sequence[float], top_p: float
) -> tuple[tuple[int, ...], float]:
    """Return the shortest ordered prefix whose cumulative mass reaches ``top_p``."""

    if not 0.0 < top_p <= 1.0:
        raise SamplingError("top_p must be in (0, 1]")
    cumulative = 0.0
    prefix: list[int] = []
    for token_id in order:
        cumulative += float(weights[token_id])
        prefix.append(int(token_id))
        if cumulative >= top_p:
            return tuple(prefix), cumulative
    # A numerical edge can leave the final sum just below an asserted top_p.
    # The complete vocabulary is the specified fallback prefix.
    return tuple(prefix), cumulative


def seed_uniform(seed: int | str | bytes | None) -> float:
    """Deterministic ``[0, 1)`` draw from a seed using Python's Random."""

    if seed is None:
        raise SamplingError("a seed, uniform value, or RNG is required for replayable sampling")
    return random.Random(seed).random()


def resolve_uniform(
    *,
    uniform: float | None = None,
    seed: int | str | bytes | None = None,
    rng: random.Random | None = None,
) -> float:
    if uniform is not None:
        if isinstance(uniform, bool) or not isinstance(uniform, (int, float)):
            raise SamplingError("uniform must be a number")
        value = float(uniform)
        if not isfinite(value) or not 0.0 <= value < 1.0:
            raise SamplingError("uniform must be in the left-closed right-open interval [0, 1)")
        return value
    if rng is not None:
        return float(rng.random())
    return seed_uniform(seed)


def choose_cumulative(
    items: Sequence[Any], weights: Sequence[float], draw: float
) -> Any:
    """Choose using half-open cumulative segments.

    Segment ``i`` is ``[cumulative_before_i, cumulative_after_i)``.  Thus an
    exact equality between ``draw`` and a cumulative endpoint advances to the
    following segment.
    """

    if len(items) != len(weights) or not items:
        raise SamplingError("items and weights must be non-empty and have equal length")
    cumulative = 0.0
    for item, weight in zip(items, weights, strict=True):
        cumulative += float(weight)
        if draw < cumulative:
            return item
    return items[-1]


def sample_weights(
    weights: Sequence[float],
    *,
    seed: int | str | bytes | None = None,
    uniform: float | None = None,
    rng: random.Random | None = None,
) -> int:
    """Sample a full normalized weight vector with deterministic tie-safe search."""

    draw = resolve_uniform(uniform=uniform, seed=seed, rng=rng)
    return int(choose_cumulative(range(len(weights)), weights, draw))


def reference_sample(
    scores: Sequence[float] | Mapping[int, float],
    *,
    prompt: Sequence[int] = (),
    published: Sequence[int] = (),
    counts: Mapping[int, int] | None = None,
    penalty: float | None = None,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    temperature: float = 1.0,
    top_p: float = 1.0,
    seed: int | str | bytes | None = None,
    uniform: float | None = None,
    rng: random.Random | None = None,
    renormalize_prefix: bool = True,
    return_full_vector: bool = True,
) -> SamplingResult:
    """Full-vocabulary reference used by tests and the distributed contract.

    The penalty is applied before temperature and softmax.  The nucleus prefix
    is selected from full-vocabulary normalized weights; by default the prefix
    is renormalized before the seeded draw, matching ordinary top-p sampling.
    """

    if penalty is not None:
        frequency_penalty = penalty
    context = SamplingContext(prompt=prompt, published=published, counts=counts)
    if isinstance(scores, Mapping):
        vocab_size = max(scores) + 1 if scores else 0
        if any(type(token) is not int or not 0 <= token < vocab_size for token in scores):
            raise SamplingError("score mapping contains an invalid global token ID")
        score_vector = tuple(float(scores[token_id]) for token_id in range(vocab_size))
    else:
        score_vector = tuple(float(score) for score in scores)
    if not score_vector:
        raise SamplingError("vocabulary scores must be non-empty")

    adjusted = apply_penalties(
        score_vector,
        context.counts,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
    )
    scaled = scaled_logits(adjusted, temperature)
    weights = normalized_weights(scaled)
    order = ordered_token_ids(weights)
    prefix, prefix_mass = shortest_mass_prefix(order, weights, top_p)
    draw = resolve_uniform(uniform=uniform, seed=seed, rng=rng)

    if renormalize_prefix:
        prefix_weights = tuple(weights[token_id] / prefix_mass for token_id in prefix)
    else:
        # The supplied prefix is still the support; callers using this mode
        # provide a draw already expressed against that prefix's mass.
        prefix_weights = tuple(weights[token_id] for token_id in prefix)
    token = int(choose_cumulative(prefix, prefix_weights, draw))

    return SamplingResult(
        token=token,
        uniform=draw,
        prefix=prefix,
        prefix_mass=prefix_mass,
        prefix_length=len(prefix),
        weights=weights if return_full_vector else None,
        order=order if return_full_vector else None,
        adjusted_scores=adjusted if return_full_vector else None,
    )
