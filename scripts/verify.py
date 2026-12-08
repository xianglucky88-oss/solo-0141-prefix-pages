import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict
from prefixpages import CapacityError, DeadlineScheduler, PrefixEngine, Scope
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


def deadline_commitment():
    engine, target = setup(16)
    scheduler = DeadlineScheduler(
        engine, round_budgets=(2, 2, 2, 2), max_context=80, max_requests=4
    )
    prompt = (0, 1, 2)
    decision = scheduler.submit('cross', target, prompt, max_new_tokens=2, deadline=4)
    assert decision.accepted, decision.reason
    reports = [scheduler.run_round() for _ in range(4)]
    assert all(report.used <= report.budget for report in reports)
    status = scheduler.status('cross')
    expected = cold_tokens(engine, target, prompt, 2)
    assert status.tokens == expected
    charged = sum(event.charge.units for report in reports for event in report.events)
    assert charged == decision.estimated_cost == 7
    event_trace = [
        (event.round, event.phase, event.token, event.charge.units)
        for report in reports for event in report.events
    ]

    admission_engine, admission_target = setup(16)
    admission = DeadlineScheduler(
        admission_engine, round_budgets=(4, 4), max_context=80, max_requests=4
    )
    first = admission.submit('a', admission_target, (0, 1), max_new_tokens=2, deadline=2)
    rejected = admission.submit('b', admission_target, (0, 1), max_new_tokens=2, deadline=2)
    assert first.accepted and not rejected.accepted and rejected.reason
    assert admission.status('a').state == 'ready'
    admission.cancel('a')
    readmitted = admission.submit('b2', admission_target, (0, 1), max_new_tokens=2, deadline=2)
    assert readmitted.accepted, readmitted.reason
    for _ in range(2):
        admission.run_round()
    assert admission.status('b2').state == 'finished'

    release_engine, release_target = setup(16)
    release_prompt = (2, 3)
    stop = cold_tokens(release_engine, release_target, release_prompt, 1)[0]
    release = DeadlineScheduler(
        release_engine, round_budgets=(10, 10), max_context=80, max_requests=4
    )
    eos_decision = release.submit(
        'eos', release_target, release_prompt, max_new_tokens=4, deadline=2, eos=stop
    )
    assert eos_decision.accepted
    release.run_round()
    eos_status = release.status('eos')
    assert eos_status.stopped_by == 'eos' and eos_status.tokens == (stop,)
    heavy = release.submit('heavy', release_target, release_prompt, max_new_tokens=4, deadline=2)
    assert heavy.accepted, heavy.reason
    release.run_round()
    heavy_status = release.status('heavy')
    assert heavy_status.state == 'finished'
    assert heavy_status.tokens == cold_tokens(release_engine, release_target, release_prompt, 4)

    spec_engine, spec_target, spec_draft, _ = decode_fixture(8)
    speculative = DeadlineScheduler(
        spec_engine, round_budgets=(80,), max_context=80, max_requests=4
    )
    spec_decision = speculative.submit(
        'speculative', spec_target, (0, 1, 2), max_new_tokens=6, deadline=1, draft=spec_draft
    )
    assert spec_decision.accepted, spec_decision.reason
    spec_report = speculative.run_round()
    spec_status = speculative.status('speculative')
    assert spec_status.tokens == cold_tokens(spec_engine, spec_target, (0, 1, 2), 6)
    assert all(event.speculative for event in spec_report.events)
    assert spec_report.used <= spec_report.budget

    return {
        'cross_round_events': event_trace,
        'cross_tokens': list(status.tokens),
        'expected_tokens': list(expected),
        'charged_units': charged,
        'rejected_reason': rejected.reason,
        'cancel_readmitted': readmitted.accepted,
        'eos_stop': stop,
        'early_eos_released_capacity': heavy.accepted,
        'speculative_tokens': list(spec_status.tokens),
        'speculative_actual_charge': spec_report.used,
        'budgets_respected': True,
    }


WORKFLOWS = {'reuse': reuse, 'isolate': isolate, 'evict': evict, 'lease': lease, 'tail': tail}
DECODE_CHECKS = {'agreement': agreement, 'correction': correction, 'fairness': fair_budget,
                 'lifecycle': request_lifecycle, 'pinned': pinned_fallback,
                 'deadline': deadline_commitment}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inspect prefix cache and speculative token traces')
    parser.add_argument('workflow', nargs='?', default='all', choices=('all', 'decode', *WORKFLOWS, *DECODE_CHECKS))
    selection = parser.parse_args().workflow
    traces = WORKFLOWS | DECODE_CHECKS
    chosen = traces if selection == 'all' else DECODE_CHECKS if selection == 'decode' else {selection: traces[selection]}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(),
                      'workflows': {label: trace_check() for label, trace_check in chosen.items()}}))
