import argparse
import json
import platform
import random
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


def claim():
    engine, target, _, scheduler = decode_fixture()
    mapping = {0: b'{"id": 3, "ok": null}]', 1: b'',
               2: b'[{"id": 1, "ok": true}, {"id": 2, "ok": false}, ',
               3: b'', 4: b'', 5: b''}
    with TestCase().assertRaises(ValueError):
        scheduler.submit('bad', target, (4, 5), max_new_tokens=2, max_record_bytes=8)
    with TestCase().assertRaises(ValueError):
        scheduler.submit('bad', target, (4, 5), max_new_tokens=2, token_bytes={0: b'['})
    scheduler.submit('plain', target, (2, 3), max_new_tokens=1)
    with TestCase().assertRaises(ValueError):
        scheduler.claim('plain')
    with TestCase().assertRaises(ValueError):
        scheduler.record_status('plain')
    scheduler.cancel('plain')
    scheduler.collect('plain')
    scheduler.submit('json', target, (4, 5), max_new_tokens=4, eos=0, token_bytes=mapping)
    first = scheduler.tick(1)
    assert first[0].span.tokens == (2,) and first[0].state == 'ready'
    status = scheduler.record_status('json')
    assert (status.state, status.completed, status.pending) == ('open', 2, 2)
    one = scheduler.claim('json', 1)
    assert [record.index for record in one] == [0]
    assert one[0].raw == b'{"id": 1, "ok": true}' and one[0].value == {'id': 1, 'ok': True}
    two = scheduler.claim('json')
    assert [record.value for record in two] == [{'id': 2, 'ok': False}]
    second = scheduler.tick(1)
    assert second[0].span.tokens == (0,) and second[0].state == 'finished'
    done = scheduler.record_status('json')
    assert (done.state, done.completed, done.pending) == ('ok', 3, 1)
    last = scheduler.claim('json')
    assert [record.raw for record in last] == [b'{"id": 3, "ok": null}']
    values = [record.value for record in (*one, *two, *last)]
    assert values == json.loads(mapping[2] + mapping[0])
    assert scheduler.collect('json').stopped_by == 'eos'
    return {'streamed_values': values, 'final_state': done.state}


def chunking():
    from prefixpages import ArrayExtractor, RecordChannel

    text = ('[{"name": "héllo→世界", "ok": true}, [1, -2.5e+3, null], '
            '"x\\ny", "a\\"b\\u00e9", 42]')
    data = text.encode('utf-8')
    assert len(data) > len(text)
    whole = ArrayExtractor()
    whole.feed(data)
    assert whole.state == 'end'
    expected = [(record.index, record.raw, record.value) for record in whole.records]
    assert [record.value for record in whole.records] == json.loads(text)
    assert whole.records[2].raw == b'"x\\ny"' and whole.records[3].raw == b'"a\\"b\\u00e9"'

    def extract(chunks):
        extractor = ArrayExtractor()
        for chunk in chunks:
            extractor.feed(chunk)
        delivered = [(record.index, record.raw, record.value) for record in extractor.records]
        return delivered, extractor.state

    for size in (1, 2, 3, 5, 7, 13):
        assert extract(data[offset:offset + size] for offset in range(0, len(data), size)) == (expected, 'end')
    for cut in range(len(data) + 1):
        assert extract((data[:cut], data[cut:])) == (expected, 'end')
    rng = random.Random(20261209)
    for _ in range(25):
        chunks, offset = [], 0
        while offset < len(data):
            step = rng.randrange(1, 9)
            chunks.append(data[offset:offset + step])
            offset += step
        assert extract(chunks) == (expected, 'end')

    def channel_state(text, limit=None):
        channel = RecordChannel((text.encode('utf-8'),), max_record_bytes=limit)
        channel.feed_tokens((0,))
        channel.finish()
        return channel.state

    cases = {'[1, 2]': 'ok', '[1, 2]  ': 'ok', '[1, 2': 'truncated', '': 'truncated',
             '[1,': 'truncated', '[1] x': 'invalid', '{"a": 1}': 'invalid', '[1 2]': 'invalid',
             '[1,]': 'invalid', '["\\q"]': 'invalid', '["\\u12"]': 'invalid',
             '[[1], {"a": [true, null]}]': 'ok'}
    for text, want in cases.items():
        assert channel_state(text) == want, (text, channel_state(text), want)
    assert channel_state('["abcde"]', limit=7) == 'ok'
    assert channel_state('["abcde"]', limit=6) == 'overflow'
    return {'split_points': len(data) + 1, 'records': len(expected), 'terminal_cases': len(cases) + 2}


def backpressure():
    engine, target, _, scheduler = decode_fixture()
    mapping = {0: b'2,', 1: b'', 2: b'[1,', 3: b'', 4: b'', 5: b''}
    scheduler.submit('stream', target, (4, 5), max_new_tokens=6,
                     token_bytes=mapping, max_unclaimed=2)
    scheduler.submit('other', target, (2, 3), max_new_tokens=3)
    assert scheduler.tick(1)[0].request_id == 'stream'
    assert scheduler.record_status('stream').pending == 1
    events = scheduler.tick(2)
    assert [(event.request_id, event.state) for event in events] == [('other', 'ready'), ('stream', 'blocked')]
    assert scheduler.status('stream').state == 'blocked'
    assert [event.request_id for event in scheduler.tick(2)] == ['other', 'other']
    assert scheduler.status('other').state == 'finished'
    assert [record.value for record in scheduler.claim('stream')] == [1, 2]
    assert scheduler.status('stream').state == 'ready'
    scheduler.tick(1)
    scheduler.tick(1)
    assert scheduler.status('stream').state == 'blocked'
    assert [record.value for record in scheduler.claim('stream', 1)] == [2]
    assert scheduler.status('stream').state == 'ready'
    assert scheduler.cancel('stream').state == 'cancelled'
    assert scheduler.record_status('stream').state == 'truncated'
    assert [record.value for record in scheduler.claim('stream')] == [2]
    assert scheduler.collect('stream').stopped_by == 'client'
    assert scheduler.collect('other').stopped_by == 'limit'
    return {'blocked_states': 2, 'other_tokens': 3, 'claimed_after_cancel': True}


def overflow():
    engine, target, _, scheduler = decode_fixture()
    mapping = {0: b'{"ok": false}', 1: b'', 2: b'[{"ok": true}, ', 3: b'', 4: b'', 5: b''}
    scheduler.submit('long', target, (4, 5), max_new_tokens=4,
                     token_bytes=mapping, max_record_bytes=12)
    scheduler.submit('calm', target, (2, 3), max_new_tokens=2)
    assert scheduler.tick(1)[0].request_id == 'long'
    assert scheduler.record_status('long').completed == 1
    events = scheduler.tick(2)
    assert [(event.request_id, event.state) for event in events] == [('calm', 'ready'), ('long', 'finished')]
    assert scheduler.status('long').stopped_by == 'overflow'
    status = scheduler.record_status('long')
    assert (status.state, status.completed, status.pending) == ('overflow', 1, 1)
    assert [record.value for record in scheduler.claim('long')] == [{'ok': True}]
    assert [event.request_id for event in scheduler.tick(1)] == ['calm']
    assert scheduler.collect('long').stopped_by == 'overflow'
    assert scheduler.collect('calm').stopped_by == 'limit'
    return {'final_state': status.state, 'delivered': status.completed}


def truncated():
    engine, target, _, scheduler = decode_fixture()
    mapping = {0: b', {"id": 2', 1: b'', 2: b'[{"id": 1}', 3: b'', 4: b'', 5: b''}
    scheduler.submit('cut', target, (4, 5), max_new_tokens=2, token_bytes=mapping)
    events = scheduler.tick(2)
    assert [event.state for event in events] == ['ready', 'finished']
    status = scheduler.record_status('cut')
    assert (status.state, status.completed, status.pending) == ('truncated', 1, 1)
    assert [record.value for record in scheduler.claim('cut')] == [{'id': 1}]
    assert scheduler.collect('cut').stopped_by == 'limit'
    return {'final_state': status.state, 'completed': status.completed}


WORKFLOWS = {'reuse': reuse, 'isolate': isolate, 'evict': evict, 'lease': lease, 'tail': tail}
DECODE_CHECKS = {'agreement': agreement, 'correction': correction, 'fairness': fair_budget,
                 'lifecycle': request_lifecycle, 'pinned': pinned_fallback}
RECORD_CHECKS = {'claim': claim, 'chunking': chunking, 'backpressure': backpressure,
                 'overflow': overflow, 'truncated': truncated}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inspect prefix cache and speculative token traces')
    parser.add_argument('workflow', nargs='?', default='all',
                        choices=('all', 'decode', *WORKFLOWS, *DECODE_CHECKS, *RECORD_CHECKS))
    selection = parser.parse_args().workflow
    traces = WORKFLOWS | DECODE_CHECKS | RECORD_CHECKS
    chosen = traces if selection == 'all' else DECODE_CHECKS if selection == 'decode' else {selection: traces[selection]}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(),
                      'workflows': {label: trace_check() for label, trace_check in chosen.items()}}))
