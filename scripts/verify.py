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


def command_search():
    from itertools import product
    from prefixpages import CommandSearch, command_probability, search_commands

    engine, scope = setup()
    prompt = (0, 1, 2)

    def legal(tokens, required, forbidden, end):
        return (tokens[-1] == end
                and all(any(tokens[i:i + len(p)] == p for i in range(len(tokens) - len(p) + 1)) for p in required)
                and not any(any(tokens[i:i + len(p)] == p for i in range(len(tokens) - len(p) + 1)) for p in forbidden))

    def expected(required, forbidden, end, length, limit):
        found = [(command_probability(engine, scope, prompt, t), t)
                 for n in range(1, length + 1) for t in product(range(6), repeat=n)
                 if legal(t, required, forbidden, end)]
        found.sort(key=lambda item: (-item[0], item[1]))
        return found[:limit], len(found)

    configurations = (
        (((0, 1),), (), 5, 3),
        (((1, 2),), ((0, 0),), 5, 4),
        ((), ((0,),), 4, 3),
        (((0,), (0, 1)), (), 3, 4),
    )
    traces = []
    for required, forbidden, end, length in configurations:
        limit, exhausted = 6, False
        wanted, total = expected(required, forbidden, end, length, limit)
        whole = search_commands(engine, scope, prompt, required=required, forbidden=forbidden,
                                end=end, max_length=length, limit=limit)
        assert [(r.tokens, r.rank) for r in whole.results] == [(t, i) for i, (_, t) in enumerate(wanted, 1)]
        assert all(abs(r.probability - p) <= 1e-10 for r, (p, _) in zip(whole.results, wanted))
        assert whole.exhausted == (total <= limit)
        sliced = CommandSearch(engine, scope, prompt, required=required, forbidden=forbidden,
                               end=end, max_length=length, limit=limit)
        published, seen = [], ()
        while not sliced.done:
            page = sliced.advance(2)
            published.extend(page.published)
            assert page.results[:len(seen)] == seen and len(published) == len(page.results)
            seen = page.results
        assert [(r.tokens, r.probability, r.rank) for r in published] == \
               [(r.tokens, r.probability, r.rank) for r in whole.results]
        traces.append({'results': len(whole.results), 'exhausted': whole.exhausted})
    return {'configurations': traces, 'incremental_matches_whole': True}


def command_delivery():
    from dataclasses import replace
    from prefixpages import CommandSearch, CommandResult

    # A deterministic target where the strongest first word (3) leads straight
    # to the legal command (3, 1), which outranks every competing first word
    # and every other continuation of 3.  Rank 1 must therefore arrive within
    # two prefix evaluations, even with the only cached page pinned.
    base = small_model()
    embeddings = (
        (1.4916067795588077, 0.9671479570429176, 1.6807742622627866),
        (1.7698011351082013, 1.9595942989597228, 1.989299986661668),
        (-1.683979086865541, -0.9375093824875786, 2.7734268679932548),
        (0.1958982125476968, 2.103601967002491, -2.1471761413874226),
        (0.17627619112865495, -0.8137086695206788, -0.7249565630562783),
        (0.49576475171240314, -2.347543241644391, -1.0330807981446073),
    )
    query = (
        (-0.38207053595555873, 1.4653814872342077, 1.4629018065165669),
        (-1.361583150567847, 2.088587965724818, -1.3449303264043873),
        (0.7698100818644666, -1.2932030697989212, -1.4929005511898614),
    )
    key = (
        (1.8856189788971283, -0.8621744700195284, -1.0380753231010709),
        (1.429684435303701, 2.0896310617472076, -0.742779329012294),
        (1.9459119558003342, 0.5568938754832425, 1.4113219090023692),
    )
    value = (
        (-0.3808819418648286, 1.7639040043519962, 1.262567764427633),
        (1.9662572492687818, 2.474966710305914, -0.504844408584529),
        (-0.3552402611104634, -1.2361757714810175, -2.01719236183727),
    )
    from prefixpages.softmax import weights

    engine, target = PrefixEngine(2, 8), Scope('delivery')
    engine.register(target, replace(base, embeddings=embeddings, query=query, key=key, value=value))
    prompt = (0,)
    distribution = weights(engine.cold(target, prompt))
    lead = max(range(6), key=lambda token: (distribution[token], -token))
    continuation = weights(engine.cold(target, (*prompt, lead)))
    end = max(range(6), key=lambda token: (continuation[token], -token))
    score = distribution[lead] * continuation[end]
    assert lead == 3 and end == 1
    assert all(distribution[token] < score for token in range(6) if token != lead)
    assert all(distribution[lead] * continuation[token] < score for token in range(6) if token != end)
    with engine.reserve(target, (2, 3)):
        search = CommandSearch(engine, target, prompt, required=(), forbidden=(),
                               end=end, max_length=4, limit=3)
        pinned = search.advance(2)
        assert len(pinned) >= 1, 'rank 1 must be delivered within two evaluations'
        assert pinned[0].tokens == (lead, end) and pinned[0].rank == 1
        assert abs(pinned[0].probability - score) <= 1e-10
    free = CommandSearch(engine, target, prompt, required=(), forbidden=(), end=end, max_length=4, limit=3)
    hot = free.advance(2)
    assert pinned.published == hot.published
    return {'first_result': list(pinned[0].tokens), 'first_probability': pinned[0].probability,
            'pinned_matches_hot': True}


WORKFLOWS = {'reuse': reuse, 'isolate': isolate, 'evict': evict, 'lease': lease, 'tail': tail}
DECODE_CHECKS = {'agreement': agreement, 'correction': correction, 'fairness': fair_budget,
                 'lifecycle': request_lifecycle, 'pinned': pinned_fallback}
COMMAND_CHECKS = {'commands': command_search, 'delivery': command_delivery}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inspect prefix cache and speculative token traces')
    parser.add_argument('workflow', nargs='?', default='all',
                        choices=('all', 'decode', 'commands', *WORKFLOWS, *DECODE_CHECKS, *COMMAND_CHECKS))
    selection = parser.parse_args().workflow
    traces = WORKFLOWS | DECODE_CHECKS | COMMAND_CHECKS
    chosen = traces if selection == 'all' else DECODE_CHECKS if selection == 'decode' else COMMAND_CHECKS if selection == 'commands' else {selection: traces[selection]}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(),
                      'workflows': {label: trace_check() for label, trace_check in chosen.items()}}))
