import argparse
import json
import os
import platform
import sys
from unittest import TestCase

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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


def _max_abs_diff(left, right):
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def _argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def window():
    """Absolute-position sliding window reuse, isolation and bounded pages."""
    engine, scope = setup(8)
    width = 4
    prompt = (0, 1, 2, 3, 4, 5)
    twin = (5, 0, 2, 3, 4, 5)  # earlier divergence; window positions 2..5 identical

    first = engine.run_window(scope, prompt, width)
    first_ref = engine.cold_window(scope, prompt, width)
    assert _max_abs_diff(first.logits, first_ref) <= 1e-10
    assert _argmax(first.logits) == _argmax(first_ref)
    assert first.stats.reused_tokens == 0 and first.stats.projected_tokens == 4

    shared = engine.run_window(scope, twin, width)
    shared_ref = engine.cold_window(scope, twin, width)
    assert _max_abs_diff(shared.logits, shared_ref) <= 1e-10
    assert _argmax(shared.logits) == _argmax(shared_ref)
    assert shared.logits == first.logits  # same tokens at same absolute positions
    assert shared.stats.reused_tokens == 4
    assert shared.stats.projected_tokens == 0  # hits do not add public projections
    again = engine.run(scope, twin, window=width)
    assert again.stats.reused_tokens == 4 and again.stats.projected_tokens == 0
    assert again.logits == shared.logits

    # Scope / adapter isolation: foreign namespaces never score the base hits.
    foreign_name = Scope('window-other')
    engine.register(foreign_name, small_model())
    foreign = engine.run_window(foreign_name, twin, width)
    assert foreign.stats.reused_tokens == 0
    assert foreign.logits == engine.cold_window(foreign_name, twin, width)
    tuned = Scope('reference', 'window-variant')
    engine.register(tuned, small_model(0.5))
    adapted = engine.run_window(tuned, twin, width)
    assert adapted.stats.reused_tokens == 0
    assert adapted.logits == engine.cold_window(tuned, twin, width)
    assert adapted.logits != shared.logits
    assert engine.run_window(scope, twin, width).stats.reused_tokens == 4

    # Two-page residency budget with a window crossing absolute pages.
    bounded = PrefixEngine(block_size=2, capacity_pages=2)
    bounded_scope = Scope('window-bounded')
    bounded.register(bounded_scope, small_model())
    capped = bounded.run_window(bounded_scope, prompt, width)
    capped_ref = bounded.cold_window(bounded_scope, prompt, width)
    assert _max_abs_diff(capped.logits, capped_ref) <= 1e-10
    assert _argmax(capped.logits) == _argmax(capped_ref)
    assert bounded.stats().resident_pages == 2
    capped_twin = bounded.run_window(bounded_scope, twin, width)
    assert capped_twin.stats.reused_tokens == 4 and capped_twin.stats.projected_tokens == 0
    assert capped_twin.logits == bounded.cold_window(bounded_scope, twin, width)
    # A wider window touching three absolute blocks still succeeds on two pages.
    wide = bounded.run_window(bounded_scope, prompt, 5)
    wide_ref = bounded.cold_window(bounded_scope, prompt, 5)
    assert _max_abs_diff(wide.logits, wide_ref) <= 1e-10
    assert _argmax(wide.logits) == _argmax(wide_ref)
    assert bounded.stats().resident_pages <= 2

    # Single prompt followed by word-by-word appends stays cold-consistent.
    append_engine = PrefixEngine(block_size=2, capacity_pages=8)
    append_scope = Scope('window-append')
    append_engine.register(append_scope, small_model())
    sequence = (0, 1, 2)
    append_trace = []
    assert append_engine.run_window(append_scope, sequence, 3).logits == \
        append_engine.cold_window(append_scope, sequence, 3)
    for token in (3, 4, 5, 0, 1, 2):
        sequence = (*sequence, token)
        result = append_engine.run_window(append_scope, sequence, 3)
        reference = append_engine.cold_window(append_scope, sequence, 3)
        assert _max_abs_diff(result.logits, reference) <= 1e-10
        assert _argmax(result.logits) == _argmax(reference)
        append_trace.append({'length': len(sequence), 'reused': result.stats.reused_tokens,
                             'projected': result.stats.projected_tokens})

    # Request order swap, reversal and interleaving never move per-request results.
    order_requests = ((0, 1, 2, 3, 4, 5), (5, 0, 2, 3, 4, 5), (1, 1, 2, 3, 0, 5),
                       (4, 5, 2, 3, 4, 1), (2, 3, 4, 5, 0, 1))
    order_a = PrefixEngine(block_size=2, capacity_pages=16)
    order_b = PrefixEngine(block_size=2, capacity_pages=16)
    order_a.register(Scope('window-order'), small_model())
    order_b.register(Scope('window-order'), small_model())
    references = {q: order_a.cold_window(Scope('window-order'), q, width) for q in order_requests}
    forward = {q: order_a.run_window(Scope('window-order'), q, width).logits for q in order_requests}
    reverse = {q: order_b.run_window(Scope('window-order'), q, width).logits
               for q in reversed(order_requests)}
    for request in order_requests:
        assert forward[request] == references[request]
        assert reverse[request] == references[request]
        assert forward[request] == reverse[request]
    interleaved_engine = PrefixEngine(block_size=2, capacity_pages=16)
    interleaved_engine.register(Scope('window-order'), small_model())
    for round_index in range(3):
        for request in order_requests:
            result = interleaved_engine.run_window(Scope('window-order'), request, width)
            assert result.logits == references[request]

    with TestCase().assertRaises(ValueError):
        engine.run_window(scope, prompt, 0)
    with TestCase().assertRaises(ValueError):
        engine.run_window(scope, (), width)
    with TestCase().assertRaises(ValueError):
        engine.run_window(scope, (0, 1, 999), width)

    # The original full-context path remains available and unchanged.
    full_first = engine.run(scope, (0, 1, 2, 3, 4))
    assert full_first.logits == engine.cold(scope, (0, 1, 2, 3, 4))
    full_hot = engine.run(scope, (0, 1, 2, 3, 4))
    assert full_hot.stats.reused_tokens == 4 and full_hot.stats.projected_tokens == 1

    return {'canonical_hits': shared.stats.reused_tokens,
            'canonical_projected': shared.stats.projected_tokens,
            'max_abs_error': _max_abs_diff(shared.logits, shared_ref),
            'cap2_resident_pages': bounded.stats().resident_pages,
            'append_trace': append_trace,
            'order_invariant': True}


WORKFLOWS = {'reuse': reuse, 'isolate': isolate, 'evict': evict, 'lease': lease, 'tail': tail,
             'window': window}
DECODE_CHECKS = {'agreement': agreement, 'correction': correction, 'fairness': fair_budget,
                 'lifecycle': request_lifecycle, 'pinned': pinned_fallback}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inspect prefix cache and speculative token traces')
    parser.add_argument('workflow', nargs='?', default='all', choices=('all', 'decode', *WORKFLOWS, *DECODE_CHECKS))
    selection = parser.parse_args().workflow
    traces = WORKFLOWS | DECODE_CHECKS
    chosen = traces if selection == 'all' else DECODE_CHECKS if selection == 'decode' else {selection: traces[selection]}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(),
                      'workflows': {label: trace_check() for label, trace_check in chosen.items()}}))
