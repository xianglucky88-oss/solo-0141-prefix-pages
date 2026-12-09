import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict
from prefixpages import CapacityError, PrefixEngine, Scope
from prefixpages.fixtures import small_model


def setup(capacity=8):
    engine, scope = PrefixEngine(2, capacity), Scope('reference')
    engine.register(scope, small_model())
    return engine, scope


def reuse():
    engine, scope = setup()
    engine.run(scope, (0, 1, 2, 3, 4))
    tokens = (0, 1, 2, 5, 4)
    partial = engine.run(scope, tokens)
    hot = engine.run(scope, tokens)
    cold = engine.cold(scope, tokens)
    assert partial.logits == hot.logits == cold
    assert partial.stats.reused_tokens == 2 and hot.stats.reused_tokens == 4
    assert hot.stats.projected_tokens == 1
    return {'forked': asdict(partial.stats), 'hot': asdict(hot.stats), 'equal_logits': True}


def isolate():
    engine, base = setup()
    tuned, same = Scope(base.model, 'variant'), Scope('other-model')
    engine.register(tuned, small_model(0.5))
    engine.register(same, small_model())
    tokens = (0, 1, 4, 3)
    original = engine.run(base, tokens)
    alternate = engine.run(tuned, tokens)
    separate = engine.run(same, tokens)
    assert alternate.logits == engine.cold(tuned, tokens) and original.logits != alternate.logits
    assert alternate.stats.reused_tokens == separate.stats.reused_tokens == 0
    assert separate.logits == original.logits
    with TestCase().assertRaises(ValueError):
        engine.register(base, small_model(0.5))
    assert engine.run(base, tokens).stats.reused_tokens == 4
    return {'isolated_first_hits': [alternate.stats.reused_tokens, separate.stats.reused_tokens], 'adapter_changes_logits': True}


def evict():
    engine, scope = setup(2)
    old, new = (0, 1, 2, 3), (0, 1, 4, 5)
    with engine.reserve(scope, old):
        with TestCase().assertRaises(CapacityError):
            engine.run(scope, new)
        assert engine.stats().references == 2
    result = engine.run(scope, new)
    assert result.logits == engine.cold(scope, new) and result.stats.evicted_pages == 1
    assert engine.stats().resident_pages == 2
    replay = engine.run(scope, old)
    assert replay.logits == engine.cold(scope, old) and replay.stats.reused_tokens == 2
    return {'cache': asdict(engine.stats()), 'replay': asdict(replay.stats), 'all_pinned_rejects': True}


def lease():
    engine, scope = setup(3)
    with engine.reserve(scope, (0, 1, 2, 3)) as first:
        before = first.pages
        with engine.reserve(scope, (0, 1)):
            engine.run(scope, (4, 5))
            engine.run(scope, (2, 2))
            assert first.pages == before and engine.stats().references == 3
        assert engine.stats().references == 2
    with TestCase().assertRaises(RuntimeError):
        first.pages
    assert engine.stats().references == 0
    return {'pages_held': len(before), 'references_after_close': 0, 'closed_read_rejected': True}


def tail():
    engine, scope = setup()
    short, long = (0, 1, 2), (0, 1, 2, 5)
    original = engine.run(scope, short)
    assert original.stats.transient_tokens == 1 and engine.stats().resident_pages == 1
    expanded = engine.run(scope, long)
    repeated = engine.run(scope, short)
    assert expanded.stats.transient_tokens == 0 and expanded.logits == engine.cold(scope, long)
    assert repeated.logits == original.logits == engine.cold(scope, short)
    assert repeated.stats.reused_tokens == 2
    with TestCase().assertRaises(ValueError):
        engine.run(scope, ())
    with TestCase().assertRaises(ValueError):
        engine.run(scope, (0, 1, 999))
    return {'short_transient_tokens': 1, 'long_transient_tokens': 0, 'short_result_stable': True}


def decode_fixture(capacity=8):
    from dataclasses import replace
    from prefixpages import DecodeScheduler

    engine, target = setup(capacity)
    draft = Scope('draft')
    model = small_model()
    engine.register(draft, replace(model, value=tuple(tuple(-v for v in row) for row in model.value)))
    return engine, target, draft, DecodeScheduler(engine, max_context=80, max_requests=3)


def cold_tokens(engine, scope, prompt, count):
    result = []
    for _ in range(count):
        logits = engine.cold(scope, (*prompt, *result))
        result.append(max(range(len(logits)), key=logits.__getitem__))
    return tuple(result)


def agreement():
    engine, target, _, scheduler = decode_fixture()
    prompt = (0, 1, 2)
    scheduler.submit('same', target, prompt, max_new_tokens=5, draft=target)
    spans = scheduler.tick(5)
    assert [event.span.accepted for event in spans] == [4, 1]
    assert scheduler.collect('same').tokens == cold_tokens(engine, target, prompt, 5)
    return {'spans': [asdict(event.span) for event in spans]}


def correction():
    engine, target, draft, scheduler = decode_fixture()
    prompt = (0, 1, 2)
    assert cold_tokens(engine, target, prompt, 1) != cold_tokens(engine, draft, prompt, 1)
    scheduler.submit('repair', target, prompt, max_new_tokens=6, draft=draft)
    spans = scheduler.tick(6)
    assert spans[0].span.rejected == 1 and spans[0].span.accepted == 0
    assert scheduler.collect('repair').tokens == cold_tokens(engine, target, prompt, 6)
    return {'corrections': sum(event.span.rejected for event in spans)}


def fair_budget():
    _, target, _, scheduler = decode_fixture()
    for name in ('left', 'right', 'other'):
        scheduler.submit(name, target, (0, 2), max_new_tokens=3, draft=target)
    first = scheduler.tick(2)
    second = scheduler.tick(2)
    assert [event.request_id for event in (*first, *second)] == ['left', 'right', 'other', 'left']
    assert sum(len(event.span.tokens) for event in second) == 2
    return {'second_tick': [event.request_id for event in second]}


def request_lifecycle():
    engine, target, _, scheduler = decode_fixture()
    prompt = (2, 3)
    stop = cold_tokens(engine, target, prompt, 1)[0]
    scheduler.submit('eos', target, prompt, max_new_tokens=4, eos=stop, draft=target)
    scheduler.submit('pause', target, prompt, max_new_tokens=4)
    scheduler.pause('pause')
    assert len(scheduler.tick(4)) == 1
    assert scheduler.collect('eos').stopped_by == 'eos'
    assert scheduler.resume('pause').state == 'ready'
    scheduler.tick(1)
    assert scheduler.cancel('pause').stopped_by == 'client'
    assert scheduler.collect('pause').tokens == (stop,)
    return {'terminal_reasons': ['eos', 'client']}


def pinned_fallback():
    engine, target, _, scheduler = decode_fixture(1)
    scheduler.submit('cold', target, (2, 3, 4), max_new_tokens=3, draft=target)
    with engine.reserve(target, (0, 1, 2)):
        events = scheduler.tick(3)
        assert sum(event.span.cold_calls for event in events) > 0
    assert scheduler.collect('cold').tokens == cold_tokens(engine, target, (2, 3, 4), 3)
    return {'cold_calls': sum(event.span.cold_calls for event in events)}


def split_workflow():
    """Projection-weight split-end deployment: sharding, cache migration,
    offline isolation and 1e-9 vocabulary-score agreement at every position."""
    from dataclasses import replace

    from prefixpages import (
        ComputeFleet,
        DecodeScheduler,
        DeploymentUnavailable,
        SplitPrefixEngine,
        deploy_split,
    )
    from prefixpages.cold import evaluate
    from prefixpages.model import Model

    tolerance = 1e-9
    model = small_model()
    reference, reference_scope = setup(capacity=16)

    def full_logits(tokens):
        return reference.cold(reference_scope, tokens)

    def max_abs_error(left, right):
        return max(abs(a - b) for a, b in zip(left, right, strict=True))

    observations = {'tolerance': tolerance, 'equivalence': [], 'generation': {},
                    'migration': {}, 'offline': {}, 'scheduler': {}, 'custom_shape': {}}

    # --- Requirement: each device loads and serves only its own shard --------
    # Row-shard every projection by output row; for >=2 devices no endpoint may
    # hold a complete projection matrix, and the shard rows must be the exact
    # original rows (no duplicated/foreign weights).
    prompts = [(0,), (0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4),
               (0, 1, 2, 3, 4, 5), (5, 4, 3, 2, 1, 0), (2, 5, 0, 3, 1, 4, 2)]
    for device_count in (1, 2, 3):
        deployment = deploy_split(model, device_count, name=f'split-eq-{device_count}',
                                   block_size=2, capacity_pages=16)
        placement = deployment.placement()
        vocab_indices = [i for group in placement['vocab_rows'].values() for i in group]
        channel_indices = [i for group in placement['channel_rows'].values() for i in group]
        assert sorted(vocab_indices) == list(range(len(model.embeddings)))
        assert sorted(channel_indices) == list(range(model.width))
        for endpoint in deployment.endpoints:
            shard = endpoint.shard
            for index, row in zip(shard.vocab_indices, shard.embedding_rows, strict=True):
                assert row is model.embeddings[index]
            for kind, matrix, indices in (('query', model.query, shard.channel_indices),
                                          ('key', model.key, shard.channel_indices),
                                          ('value', model.value, shard.channel_indices)):
                rows = getattr(shard, f'{kind}_rows')
                for index, row in zip(indices, rows, strict=True):
                    assert row is matrix[index]
            if device_count >= 2:
                assert shard.vocab_row_count < len(model.embeddings)
                assert shard.channel_row_count < model.width
        errors = []
        for prompt in prompts:
            result = deployment.run(prompt)
            expected = full_logits(prompt)
            error = max_abs_error(result.logits, expected)
            assert error <= tolerance, (device_count, prompt, error)
            errors.append(error)
            assert result.logits == deployment.cold(prompt)
        observations['equivalence'].append({
            'devices': device_count,
            'prompts': len(prompts),
            'max_abs_error': max(errors),
            'bit_exact': all(error == 0.0 for error in errors),
            'inventory': deployment.inventory(),
        })

    # --- Requirement: variable-length prompts + token-by-token decoding ------
    generation_dep = deploy_split(model, 2, name='split-generate', block_size=2, capacity_pages=16)
    for prompt, new_tokens in (((0, 1, 2), 6), ((4, 5), 5)):
        generated = generation_dep.generate(prompt, max_new_tokens=new_tokens)
        reference_tokens = []
        position_errors = []
        for step in range(new_tokens):
            sequence = (*prompt, *reference_tokens)
            expected_scores = full_logits(sequence)
            error = max_abs_error(generated.scores[step], expected_scores)
            assert error <= tolerance, (prompt, step, error)
            position_errors.append(error)
            reference_tokens.append(max(range(len(expected_scores)), key=expected_scores.__getitem__))
        assert tuple(reference_tokens) == generated.tokens
        observations['generation'][str(prompt)] = {
            'tokens': list(generated.tokens),
            'reference_tokens': reference_tokens,
            'position_errors': position_errors,
            'max_abs_error': max(position_errors),
            'bit_exact': all(error == 0.0 for error in position_errors),
        }

    # --- Requirement: hot prefix + weight migration keeps projected_tokens ---
    fleet = ComputeFleet()
    for device_id in ('mig-1', 'mig-2', 'mig-3', 'mig-4'):
        fleet.add_device(device_id)
    migrated = fleet.deploy('migrate-hot', model, ('mig-1', 'mig-2'),
                            block_size=2, capacity_pages=8)
    hot_prompt = (0, 1, 2, 3, 4)
    first = migrated.run(hot_prompt)
    hot = migrated.run(hot_prompt)
    assert first.stats.reused_tokens == 0 and first.stats.projected_tokens == 5
    assert hot.stats.reused_tokens == 4 and hot.stats.projected_tokens == 1
    hot_projected = hot.stats.projected_tokens
    hot_reused = hot.stats.reused_tokens

    moved_shard = fleet.migrate('migrate-hot', 'mig-2', 'mig-3')
    assert fleet.device('mig-2').shard is None
    assert fleet.device('mig-3').shard is moved_shard
    assert migrated.device_ids == ('mig-1', 'mig-3')
    after_first = migrated.run(hot_prompt)
    assert after_first.stats.projected_tokens == hot_projected == 1
    assert after_first.stats.reused_tokens == hot_reused == 4
    migration_error = max_abs_error(after_first.logits, full_logits(hot_prompt))
    assert migration_error <= tolerance
    assert migrated.stats().resident_pages == 2

    fleet.migrate('migrate-hot', 'mig-1', 'mig-4')
    after_second = migrated.run(hot_prompt)
    assert after_second.stats.projected_tokens == hot_projected
    assert after_second.stats.reused_tokens == hot_reused
    assert max_abs_error(after_second.logits, full_logits(hot_prompt)) <= tolerance

    # Same invariant with block_size=4 and a longer prompt (tail of 3 tokens).
    fleet_b4 = ComputeFleet()
    for device_id in ('b4-1', 'b4-2', 'b4-3'):
        fleet_b4.add_device(device_id)
    migrated_b4 = fleet_b4.deploy('migrate-block4', model, ('b4-1', 'b4-2'),
                                  block_size=4, capacity_pages=8)
    long_prompt = (0, 1, 2, 3, 4, 5, 0)
    migrated_b4.run(long_prompt)
    hot_b4 = migrated_b4.run(long_prompt)
    assert hot_b4.stats.reused_tokens == 4 and hot_b4.stats.projected_tokens == 3
    fleet_b4.migrate('migrate-block4', 'b4-2', 'b4-3')
    after_b4 = migrated_b4.run(long_prompt)
    assert after_b4.stats.projected_tokens == hot_b4.stats.projected_tokens == 3
    assert after_b4.stats.reused_tokens == hot_b4.stats.reused_tokens == 4
    assert max_abs_error(after_b4.logits, full_logits(long_prompt)) <= tolerance

    observations['migration'] = {
        'prompt': list(hot_prompt),
        'before_hot_stats': asdict(hot.stats),
        'after_migrate_stats': asdict(after_first.stats),
        'after_second_migrate_stats': asdict(after_second.stats),
        'block4_long_prompt': list(long_prompt),
        'block4_hot_stats': asdict(hot_b4.stats),
        'block4_after_migration_stats': asdict(after_b4.stats),
        'max_logit_error': migration_error,
        'resident_pages_preserved': migrated.stats().resident_pages,
    }

    # --- Requirement: offline endpoint -> explicit unavailable; others serve -
    fleet_down = ComputeFleet()
    for device_id in ('down-c1', 'down-c2', 'up-o1', 'up-o2', 'up-solo'):
        fleet_down.add_device(device_id)
    critical = fleet_down.deploy('critical-deployment', model, ('down-c1', 'down-c2'),
                                 block_size=2, capacity_pages=8)
    other = fleet_down.deploy('other-deployment', model, ('up-o1', 'up-o2'),
                              block_size=2, capacity_pages=8)
    solo = fleet_down.deploy('solo-deployment', model, ('up-solo',),
                             block_size=2, capacity_pages=8)
    offline_prompt = (0, 1, 2, 3)
    critical.run(offline_prompt)
    other.run(offline_prompt)
    solo.run(offline_prompt)
    fleet_down.offline('down-c1')

    reported = None
    try:
        critical.run(offline_prompt)
    except DeploymentUnavailable as exc:
        reported = exc
    assert reported is not None and isinstance(reported, RuntimeError)
    assert reported.deployment == 'critical-deployment'
    assert 'down-c1' in reported.offline_endpoints
    assert 'unavailable' in str(reported).lower()
    for failing_call in (lambda: critical.cold(offline_prompt),
                         lambda: critical.generate(offline_prompt, 2),
                         lambda: critical.greedy_trace(offline_prompt)):
        try:
            failing_call()
        except DeploymentUnavailable:
            pass
        else:
            raise AssertionError('offline deployment must report DeploymentUnavailable')

    other_result = other.run(offline_prompt)
    other_error = max_abs_error(other_result.logits, full_logits(offline_prompt))
    assert other_error <= tolerance
    solo_result = solo.run(offline_prompt)
    solo_error = max_abs_error(solo_result.logits, full_logits(offline_prompt))
    assert solo_error <= tolerance

    fleet_down.reconnect('down-c1')
    recovered = critical.run(offline_prompt)
    assert max_abs_error(recovered.logits, full_logits(offline_prompt)) <= tolerance
    observations['offline'] = {
        'offline_endpoint': 'down-c1',
        'reported': str(reported),
        'other_deployment_max_error': other_error,
        'solo_deployment_max_error': solo_error,
        'recovered_max_error': max_abs_error(recovered.logits, full_logits(offline_prompt)),
    }

    # --- Requirement: the existing DecodeScheduler drives split deployments -
    adapter = SplitPrefixEngine(block_size=2, capacity_pages=16)
    target = Scope('split-target')
    draft = Scope('split-draft')
    adapter.register(target, model, endpoints=('sched-t0', 'sched-t1'))
    negated_value = replace(
        model, value=tuple(tuple(-value for value in row) for row in model.value))
    adapter.register(draft, negated_value, endpoints=('sched-d0', 'sched-d1'))
    scheduler = DecodeScheduler(adapter, max_context=80, max_requests=3)
    scheduler.submit('split-same', target, (0, 1, 2), max_new_tokens=5, draft=target)
    agreement_events = scheduler.tick(5)
    agreement_spans = [(event.span.accepted, event.span.rejected, list(event.span.tokens))
                       for event in agreement_events]
    agreement_tokens = scheduler.collect('split-same').tokens
    assert agreement_spans == [(4, 0, [0, 0, 0, 0]), (1, 0, [0])]
    assert agreement_tokens == cold_tokens(reference, reference_scope, (0, 1, 2), 5)

    repair_scheduler = DecodeScheduler(adapter, max_context=80, max_requests=3)
    repair_scheduler.submit('split-repair', target, (0, 1, 2), max_new_tokens=6, draft=draft)
    repair_events = repair_scheduler.tick(6)
    assert repair_events[0].span.rejected == 1 and repair_events[0].span.accepted == 0
    repair_tokens = repair_scheduler.collect('split-repair').tokens
    assert repair_tokens == cold_tokens(reference, reference_scope, (0, 1, 2), 6)
    observations['scheduler'] = {
        'agreement_spans': agreement_spans,
        'agreement_tokens': list(agreement_tokens),
        'correction_rejections': sum(event.span.rejected for event in repair_events),
        'repair_tokens': list(repair_tokens),
    }

    # --- General shape check: a wider custom model with unequal partitions --
    wide = Model(
        embeddings=tuple(
            tuple(0.1 * ((token + 1) * (channel + 1) + channel) for channel in range(4))
            for token in range(8)),
        query=((0.5, -0.2, 0.4, 0.1), (0.0, 0.9, 0.1, -0.3),
               (0.3, 0.2, 0.5, 0.2), (-0.4, 0.5, -0.6, 0.7)),
        key=((0.4, 0.3, 0.1, 0.2), (-0.5, 0.6, 0.1, 0.4),
             (0.1, 0.4, 0.7, -0.2), (0.2, -0.3, 0.5, 0.1)),
        value=((0.8, 0.0, 0.5, 0.2), (0.1, 0.9, 0.3, -0.1),
               (0.2, 0.1, -0.6, 0.4), (-0.3, 0.2, 0.5, 0.6)),
    )
    wide_dep = deploy_split(wide, 3, name='split-wide', block_size=3, capacity_pages=8)
    for prompt in ((0, 1, 2, 3), (7, 6, 5, 4, 3, 2), (1,)):
        split_scores = wide_dep.run(prompt).logits
        full_scores = evaluate(wide, prompt)
        error = max_abs_error(split_scores, full_scores)
        assert error <= tolerance, ('wide', prompt, error)
        observations['custom_shape'][str(prompt)] = error
    wide_generation = wide_dep.generate((0, 1), 4)
    wide_reference = []
    for step in range(4):
        scores = evaluate(wide, (*(0, 1), *wide_reference))
        wide_reference.append(max(range(8), key=scores.__getitem__))
        assert max_abs_error(wide_generation.scores[step], scores) <= tolerance
    assert wide_generation.tokens == tuple(wide_reference)
    observations['custom_shape']['generated_tokens'] = list(wide_generation.tokens)

    return observations


WORKFLOWS = {'reuse': reuse, 'isolate': isolate, 'evict': evict, 'lease': lease, 'tail': tail}
DECODE_CHECKS = {'agreement': agreement, 'correction': correction, 'fairness': fair_budget,
                 'lifecycle': request_lifecycle, 'pinned': pinned_fallback}
SPLIT_CHECKS = {'split': split_workflow}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inspect prefix cache and speculative token traces')
    parser.add_argument('workflow', nargs='?', default='all',
                        choices=('all', 'decode', *WORKFLOWS, *DECODE_CHECKS, *SPLIT_CHECKS))
    selection = parser.parse_args().workflow
    traces = WORKFLOWS | DECODE_CHECKS | SPLIT_CHECKS
    chosen = traces if selection == 'all' else DECODE_CHECKS if selection == 'decode' else {selection: traces[selection]}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(),
                      'workflows': {label: trace_check() for label, trace_check in chosen.items()}}))
