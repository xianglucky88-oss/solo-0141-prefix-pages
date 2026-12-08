#!/usr/bin/env python3
"""Bounded behavioral checks for sharded, replayable probability sampling.

Run from the repository root:

    python3 -B -m scripts.verify_sampling

The checks are standard-library only and exercise the public package API.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prefixpages import SamplingConfig
from prefixpages.distributed_sampler import (
    DistributedGenerationCoordinator,
    SamplingCoordinator,
    make_even_shards,
)
from prefixpages.sampling import choose_cumulative, reference_sample

VOCAB_SIZE = 1024
WORKERS = 4


def boundary_check() -> dict:
    scores = [0.0] * VOCAB_SIZE
    observations = []

    # Equal scores give equal weights; all 1024/4 shards are non-contiguous.
    for draw, expected in ((0.0, 0), (1.0 / 3.0, 1), (2.0 / 3.0, 2)):
        reference = reference_sample(
            scores, top_p=3.0 / VOCAB_SIZE, uniform=draw
        )
        shards = make_even_shards(
            VOCAB_SIZE, WORKERS, scores, noncontiguous=True
        )
        coordinator = SamplingCoordinator(shards, vocab_size=VOCAB_SIZE)
        actual = coordinator.sample(top_p=3.0 / VOCAB_SIZE, uniform=draw)
        assert reference.token == expected == actual.token, (draw, reference.token, actual.token)
        assert actual.prefix_length == 3
        observations.append(
            {
                "uniform": draw,
                "reference_token": reference.token,
                "sharded_token": actual.token,
                "records_received": actual.records_received,
            }
        )

    # Explicit half-open segment rule: equality at a cumulative endpoint moves
    # to the next segment.
    assert choose_cumulative((0, 1, 2), (0.25, 0.25, 0.50), 0.25) == 1
    assert choose_cumulative((0, 1, 2), (0.25, 0.25, 0.50), 0.50) == 2
    assert choose_cumulative((0, 1, 2), (0.25, 0.25, 0.50), 0.0) == 0
    return {"draw_cases": observations, "equality_advances": True}


def penalty_check() -> dict:
    scores = [10.0, 0.0, 0.0, 0.0]
    prompt = (0, 0)
    published = (0,)
    reference = reference_sample(
        scores,
        prompt=prompt,
        published=published,
        frequency_penalty=1.0,
        temperature=1.0,
        uniform=0.0,
        return_full_vector=True,
    )
    # Token 0 occurred three times (two prompt + one published): 10 - 3*1.
    assert reference.adjusted_scores == (7.0, 0.0, 0.0, 0.0)

    shards = make_even_shards(4, 4, scores)
    coordinator = SamplingCoordinator(shards, vocab_size=4)
    for draw in (0.0, 0.1, 0.5, 0.9, 0.999):
        expected = reference_sample(
            scores,
            prompt=prompt,
            published=published,
            frequency_penalty=1.0,
            uniform=draw,
        )
        actual = coordinator.sample(
            prompt,
            published,
            frequency_penalty=1.0,
            uniform=draw,
        )
        assert actual.token == expected.token, (draw, expected.token, actual.token)
    return {"adjusted_token0": reference.adjusted_scores[0], "counts_include_history": True}


def differential_check() -> dict:
    master = random.Random(20261208)
    trials = 0
    max_prefix = 0
    for trial in range(64):
        vocab_size = master.choice((16, 32, 128, 256, VOCAB_SIZE))
        worker_count = master.choice(
            tuple(count for count in (1, 2, 4, 8) if vocab_size % count == 0)
        )
        scores = [master.uniform(-8.0, 8.0) for _ in range(vocab_size)]
        seed = master.randrange(1 << 60)
        draw = master.random() if trial % 2 else None
        kwargs = {
            "prompt": tuple(master.randrange(vocab_size) for _ in range(master.randrange(0, 10))),
            "published": tuple(master.randrange(vocab_size) for _ in range(master.randrange(0, 16))),
            "temperature": master.choice((0.25, 0.5, 0.75, 1.0, 1.5, 2.0)),
            "top_p": master.choice((0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1.0)),
            "frequency_penalty": master.choice((0.0, 0.01, 0.1, 0.5)),
        }
        reference = reference_sample(
            scores, **kwargs, seed=None if draw is not None else seed, uniform=draw
        )
        for noncontiguous in (False, True):
            shards = make_even_shards(
                vocab_size, worker_count, scores, noncontiguous=noncontiguous
            )
            coordinator = SamplingCoordinator(shards, vocab_size=vocab_size)
            actual = coordinator.sample(
                **kwargs, seed=None if draw is not None else seed, uniform=draw
            )
            assert actual.token == reference.token, {
                "trial": trial,
                "vocab_size": vocab_size,
                "worker_count": worker_count,
                "noncontiguous": noncontiguous,
                "reference": reference.token,
                "actual": actual.token,
                "prefix": (reference.prefix_length, actual.prefix_length),
            }
            max_prefix = max(max_prefix, actual.prefix_length)
        trials += 1
    return {"trials": trials, "partitions_per_trial": 2, "max_prefix_observed": max_prefix}


def resource_check() -> dict:
    cases = (
        ([20.0] + [0.0] * (VOCAB_SIZE - 1), 0.5, 1),
        ([20.0, 19.0] + [0.0] * (VOCAB_SIZE - 2), 0.90, 2),
        ([20.0, 19.0, 18.0] + [0.0] * (VOCAB_SIZE - 3), 0.95, 3),
        ([0.0] * VOCAB_SIZE, 3.0 / VOCAB_SIZE, 3),
    )
    max_records = 0
    max_peak_score_weight_entries = 0
    truncation_observations = []
    for scores, top_p, expected_length in cases:
        shards = make_even_shards(VOCAB_SIZE, WORKERS, scores, noncontiguous=True)
        coordinator = SamplingCoordinator(shards, vocab_size=VOCAB_SIZE)
        result = coordinator.sample(top_p=top_p, seed=12345)
        assert result.prefix_length <= 3
        assert result.prefix_length == expected_length, (result.prefix_length, expected_length)
        assert result.records_received <= 32, result.records_received
        assert result.peak_score_weight_entries < VOCAB_SIZE
        max_records = max(max_records, result.records_received)
        max_peak_score_weight_entries = max(
            max_peak_score_weight_entries, result.peak_score_weight_entries
        )
        truncation_observations.append(
            {
                "expected_prefix": expected_length,
                "actual_prefix": result.prefix_length,
                "records_received": result.records_received,
                "peak_resident_records": result.peak_resident_records,
                "peak_score_weight_entries": result.peak_score_weight_entries,
            }
        )

    rng = random.Random(909)
    broad_scores = [rng.uniform(-5.0, 5.0) for _ in range(VOCAB_SIZE)]
    shards = make_even_shards(VOCAB_SIZE, WORKERS, broad_scores, noncontiguous=True)
    coordinator = SamplingCoordinator(shards, vocab_size=VOCAB_SIZE)
    near_full = coordinator.sample(top_p=0.999, seed=67890)
    assert near_full.prefix_length > 500
    assert near_full.peak_resident_records < VOCAB_SIZE
    assert near_full.peak_score_weight_entries < VOCAB_SIZE
    max_peak_score_weight_entries = max(
        max_peak_score_weight_entries, near_full.peak_score_weight_entries
    )

    boundary_record_counts = []
    equal_scores = [0.0] * VOCAB_SIZE
    for draw in (0.0, 1.0 / 3.0, 2.0 / 3.0):
        boundary_shards = make_even_shards(
            VOCAB_SIZE, WORKERS, equal_scores, noncontiguous=True
        )
        boundary_result = SamplingCoordinator(
            boundary_shards, vocab_size=VOCAB_SIZE
        ).sample(top_p=3.0 / VOCAB_SIZE, uniform=draw)
        assert boundary_result.prefix_length == 3
        assert boundary_result.records_received <= 32
        boundary_record_counts.append(boundary_result.records_received)
        max_records = max(max_records, boundary_result.records_received)

    return {
        "vocab_size": VOCAB_SIZE,
        "worker_count": WORKERS,
        "truncation_cases": truncation_observations,
        "boundary_draw_record_counts": boundary_record_counts,
        "max_records_per_small_truncation_step": max_records,
        "max_peak_score_weight_entries": max_peak_score_weight_entries,
        "near_full_prefix_length": near_full.prefix_length,
        "near_full_peak_resident_records": near_full.peak_resident_records,
        "bound_records_at_most_32": max_records <= 32,
        "coordinator_resident_below_vocab": max_peak_score_weight_entries < VOCAB_SIZE,
    }


def _deterministic_scores() -> list[float]:
    return [((token * 37) % 101) / 10.0 - 5.0 for token in range(VOCAB_SIZE)]


def _reference_generation(scores, seed, prompt, count, eos=None):
    rng = random.Random(seed)
    generated: list[int] = []
    for _ in range(count):
        draw = rng.random()
        result = reference_sample(
            scores,
            prompt=prompt,
            published=tuple(generated),
            temperature=1.0,
            top_p=0.95,
            frequency_penalty=0.05,
            uniform=draw,
        )
        generated.append(result.token)
        if eos is not None and result.token == eos:
            break
    return tuple(generated)


def lifecycle_check() -> dict:
    scores = _deterministic_scores()
    prompt = (10, 20)
    seed = 77
    expected = _reference_generation(scores, seed, prompt, 8)
    eos = expected[3]
    config = SamplingConfig(top_p=0.95, frequency_penalty=0.05)

    # EOS stops the canonical sequence and is delivered exactly once.
    eos_coordinator = DistributedGenerationCoordinator(
        sampler=SamplingCoordinator(
            make_even_shards(VOCAB_SIZE, WORKERS, scores, noncontiguous=True),
            vocab_size=VOCAB_SIZE,
        )
    )
    eos_coordinator.submit(
        "eos", prompt, config=config, seed=seed, eos=eos, max_new_tokens=8
    )
    eos_events = eos_coordinator.tick(8)
    eos_status = eos_coordinator.collect("eos")
    assert eos_status.tokens == expected[:4]
    assert eos_status.stopped_by == "eos"
    assert sum(event.token == eos for event in eos_events) == 1
    assert len(eos_events) == 4

    # Pause after one token; resume continues with the same seeded RNG state.
    pause_coordinator = DistributedGenerationCoordinator(
        sampler=SamplingCoordinator(
            make_even_shards(VOCAB_SIZE, WORKERS, scores, noncontiguous=False),
            vocab_size=VOCAB_SIZE,
        )
    )
    pause_coordinator.submit("pause", prompt, config=config, seed=seed, max_new_tokens=6)
    first = pause_coordinator.tick(1)
    assert [event.token for event in first] == [expected[0]]
    paused = pause_coordinator.pause("pause")
    assert paused.state == "paused" and paused.tokens == expected[:1]
    resumed = pause_coordinator.resume("pause")
    assert resumed.state == "ready"
    remaining_events = pause_coordinator.tick(5)
    pause_status = pause_coordinator.collect("pause")
    assert [event.token for event in remaining_events] == list(expected[1:6])
    assert pause_status.tokens == expected[:6]

    # Round-robin interleaving preserves each independent seeded sequence.
    interleave_coordinator = DistributedGenerationCoordinator(
        sampler=SamplingCoordinator(
            make_even_shards(VOCAB_SIZE, WORKERS, scores, noncontiguous=True),
            vocab_size=VOCAB_SIZE,
        )
    )
    other_prompt = (3, 7)
    other_seed = seed + 1
    expected_a = expected[:4]
    expected_b = _reference_generation(scores, other_seed, other_prompt, 4)
    interleave_coordinator.submit("a", prompt, config=config, seed=seed, max_new_tokens=4)
    interleave_coordinator.submit("b", other_prompt, config=config, seed=other_seed, max_new_tokens=4)
    first_tick = interleave_coordinator.tick(2)
    second_tick = interleave_coordinator.tick(4)
    third_tick = interleave_coordinator.tick(2)
    assert [event.request_id for event in first_tick] == ["a", "b"]
    assert [event.request_id for event in second_tick] == ["a", "b", "a", "b"]
    assert [event.request_id for event in third_tick] == ["a", "b"]
    assert interleave_coordinator.collect("a").tokens == expected_a
    assert interleave_coordinator.collect("b").tokens == expected_b

    # A fresh coordinator and fresh shard workers replay the same sequence.
    replay_coordinator = DistributedGenerationCoordinator(
        sampler=SamplingCoordinator(
            make_even_shards(VOCAB_SIZE, WORKERS, scores, noncontiguous=False),
            vocab_size=VOCAB_SIZE,
        )
    )
    replay_coordinator.submit("replay", prompt, config=config, seed=seed, max_new_tokens=6)
    replay_events = replay_coordinator.tick(6)
    assert tuple(event.token for event in replay_events) == expected[:6]

    return {
        "reference_sequence": expected,
        "eos_token": eos,
        "eos_tokens": eos_status.tokens,
        "eos_deliveries": sum(event.token == eos for event in eos_events),
        "paused_resumed_tokens": pause_status.tokens,
        "interleaved_order": [
            event.request_id
            for events in (first_tick, second_tick, third_tick)
            for event in events
        ],
        "interleaved_tokens": {
            "a": expected_a,
            "b": expected_b,
        },
        "replay_tokens": tuple(event.token for event in replay_events),
        "sequences_preserved": True,
    }


def ordering_check() -> dict:
    scores = _deterministic_scores()
    prompt = (10, 20)
    config = SamplingConfig(top_p=0.90, frequency_penalty=0.05, seed=20261208)
    expected = reference_sample(
        scores,
        prompt=prompt,
        temperature=config.temperature,
        top_p=config.top_p,
        frequency_penalty=config.frequency_penalty,
        seed=config.seed,
    )
    permutations = (
        (0, 1, 2, 3),
        (3, 2, 1, 0),
        (1, 3, 0, 2),
        (2, 0, 3, 1),
    )
    tokens = []
    for order in permutations:
        shards = make_even_shards(VOCAB_SIZE, WORKERS, scores, noncontiguous=True)
        coordinator = SamplingCoordinator(
            [shards[index] for index in order], vocab_size=VOCAB_SIZE
        )
        result = coordinator.sample(prompt=prompt, config=config)
        assert result.token == expected.token
        tokens.append(result.token)

    shards = make_even_shards(VOCAB_SIZE, WORKERS, scores, noncontiguous=False)
    reversed_mapping = {
        str(shards[index].shard_id): shards[index] for index in (3, 2, 1, 0)
    }
    mapping_result = SamplingCoordinator(
        reversed_mapping, vocab_size=VOCAB_SIZE
    ).sample(prompt=prompt, config=config)
    assert mapping_result.token == expected.token
    return {
        "expected_token": expected.token,
        "permutation_tokens": tokens,
        "reversed_mapping_token": mapping_result.token,
        "order_invariant": True,
    }


def run_checks() -> dict:
    return {
        "python": sys.version.split()[0],
        "checks": {
            "boundary": boundary_check(),
            "penalty": penalty_check(),
            "differential": differential_check(),
            "resource": resource_check(),
            "lifecycle": lifecycle_check(),
            "ordering": ordering_check(),
        },
        "ok": True,
    }


def main() -> int:
    print(json.dumps(run_checks(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
