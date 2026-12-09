import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict, replace
from prefixpages import CapacityError, DecodeScheduler, PrefixEngine, Scope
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


WORKFLOWS = {'reuse': reuse, 'isolate': isolate, 'evict': evict, 'lease': lease, 'tail': tail}
DECODE_CHECKS = {'agreement': agreement, 'correction': correction, 'fairness': fair_budget,
                 'lifecycle': request_lifecycle, 'pinned': pinned_fallback}


# ---------------------------------------------------------------------------
# Temperature sampling with exact speculative verification
# ---------------------------------------------------------------------------

def _sampling_world(kind='negated', capacity=16):
    engine = PrefixEngine(block_size=2, capacity_pages=capacity)
    target = Scope('target')
    draft = Scope('draft')
    model = small_model()
    engine.register(target, model)
    if kind == 'negated':
        draft_model = replace(model, value=tuple(
            tuple(-value for value in row) for row in model.value))
    elif kind == 'same':
        draft_model = model
    elif kind == 'mixed':
        draft_model = replace(
            model,
            query=((0.1, 0.8, -0.3), (-0.6, 0.2, 0.7), (0.4, -0.5, 0.1)),
            key=((-0.2, 0.5, 0.6), (0.7, -0.4, 0.2), (0.1, 0.3, -0.8)),
            value=((0.2, -0.7, 0.4), (-0.5, 0.1, 0.8), (0.6, 0.3, -0.2)))
    else:
        raise ValueError(kind)
    engine.register(draft, draft_model)
    return engine, target, draft, len(model.embeddings)


class _LogitsProvider:
    """Memoized cold logits for generated suffix contexts (independent path).

    Uses :func:`prefixpages.cold.evaluate` on the registered model directly;
    the shipped engine trace/cache path is cross-checked separately with
    ``engine.logits_trace`` against ``engine.cold``.
    """

    def __init__(self, engine, scope, prompt, vocab):
        self.engine, self.scope, self.prompt, self.vocab = engine, scope, tuple(prompt), vocab
        self._model = None
        self._logits, self._probs = {}, {}

    def logits(self, ctx):
        ctx = tuple(ctx)
        if ctx not in self._logits:
            if self._model is None:
                _identity, self._model = self.engine._models.lookup(self.scope)
            from prefixpages.cold import evaluate
            self._logits[ctx] = evaluate(self._model, (*self.prompt, *ctx))
        return self._logits[ctx]

    def probs(self, ctx, temperature):
        key = (tuple(ctx), temperature)
        if key not in self._probs:
            from prefixpages.sampling import temperature_distribution
            self._probs[key] = temperature_distribution(self.logits(ctx), temperature)
        return self._probs[key]

    def greedy(self, ctx):
        values = self.logits(ctx)
        return max(range(len(values)), key=values.__getitem__)


def _ar_reference(provider, temperature, eos, quota):
    """Independent autoregressive enumeration of terminal sequence probabilities."""
    law = {}

    def walk(ctx, probability):
        for token, p_token in enumerate(provider.probs(ctx, temperature)):
            nxt = ctx + (token,)
            weight = probability * p_token
            if eos is not None and token == eos:
                law[nxt] = law.get(nxt, 0.0) + weight
            elif len(nxt) == quota:
                law[nxt] = law.get(nxt, 0.0) + weight
            else:
                walk(nxt, weight)

    walk((), 1.0)
    return law


def _greedy_spec_law(draft_provider, target_provider, temperature, eos, quota, width, schedule=None):
    """Composed greedy-draft block process via the shipped block kernel law."""
    from prefixpages.sampling import block_outcome_law
    law = {}

    def walk(ctx, probability, block_index):
        width_now = min(width, quota - len(ctx))
        if schedule is not None:
            width_now = min(schedule[block_index % len(schedule)], quota - len(ctx))
        proposal = []
        for _ in range(width_now):
            proposal.append(draft_provider.greedy(ctx + tuple(proposal)))
            if proposal[-1] == eos:
                break
        p_vectors = [target_provider.probs(ctx + tuple(proposal[:i]), temperature)
                     for i in range(len(proposal))]
        for span, block_weight in block_outcome_law(tuple(p_vectors), tuple(proposal)).items():
            assert eos is None or eos not in span[:-1]
            nxt = ctx + span
            weight = probability * block_weight
            if eos is not None and span[-1] == eos:
                law[nxt] = law.get(nxt, 0.0) + weight
            elif len(nxt) == quota:
                law[nxt] = law.get(nxt, 0.0) + weight
            else:
                walk(nxt, weight, block_index + 1)

    walk((), 1.0, 0)
    return law


def _stochastic_spec_law(draft_provider, target_provider, target_temperature, draft_temperature,
                         eos, quota, width):
    """General-kernel process with draft tokens sampled from draft q vectors."""
    from prefixpages.sampling import block_outcome_law
    law = {}

    def finish_block(ctx, probability, proposal, q_vectors, draft_weight):
        p_vectors = [target_provider.probs(ctx + tuple(proposal[:i]), target_temperature)
                     for i in range(len(proposal))]
        block_law = block_outcome_law(tuple(p_vectors), proposal, draft_probs=tuple(q_vectors))
        for span, block_weight in block_law.items():
            assert eos is None or eos not in span[:-1]
            nxt = ctx + span
            weight = probability * draft_weight * block_weight
            if eos is not None and span[-1] == eos:
                law[nxt] = law.get(nxt, 0.0) + weight
            elif len(nxt) == quota:
                law[nxt] = law.get(nxt, 0.0) + weight
            else:
                continue_walk(nxt, weight)

    def draft_tree(ctx, slot, width_now, proposal, q_vectors, draft_weight, probability):
        if slot == width_now:
            finish_block(ctx, probability, proposal, q_vectors, draft_weight)
            return
        q = draft_provider.probs(ctx + tuple(proposal), draft_temperature)
        for token, q_token in enumerate(q):
            if q_token == 0.0:
                continue
            next_proposal = proposal + (token,)
            next_weight = draft_weight * q_token
            if eos is not None and token == eos:
                finish_block(ctx, probability, next_proposal, q_vectors + [q], next_weight)
            else:
                draft_tree(ctx, slot + 1, width_now, next_proposal, q_vectors + [q],
                           next_weight, probability)

    def continue_walk(ctx, probability):
        draft_tree(ctx, 0, min(width, quota - len(ctx)), (), [], 1.0, probability)

    continue_walk((), 1.0)
    return law


def _law_error(ref, got):
    keys = set(ref) | set(got)
    max_error = max((abs(ref.get(key, 0.0) - got.get(key, 0.0)) for key in keys), default=0.0)
    assert set(ref) == set(got), (set(ref) - set(got), set(got) - set(ref))
    assert max_error <= 1e-10, max_error
    assert abs(sum(ref.values()) - 1.0) < 1e-12 and abs(sum(got.values()) - 1.0) < 1e-12
    return max_error


def sampling_distribution():
    """Exact joint law of sequences+stop positions vs an independent AR reference."""
    from prefixpages.sampling import block_outcome_law
    # Hand-built p/q with exact zero entries: averaged kernel first-token law == p0.
    p_vectors = ((0.10, 0.20, 0.30, 0.40), (0.50, 0.00, 0.50, 0.00), (0.05, 0.05, 0.45, 0.45))
    q_vectors = ((0.00, 0.50, 0.00, 0.50), (0.25, 0.25, 0.25, 0.25), (0.00, 0.00, 1.00, 0.00))
    synthetic_law = {}

    def chain_enum(slot, proposal, qs, weight):
        if slot == len(p_vectors):
            for outcome, block_weight in block_outcome_law(p_vectors, proposal, draft_probs=qs).items():
                synthetic_law[outcome] = synthetic_law.get(outcome, 0.0) + weight * block_weight
            return
        for token, q_token in enumerate(q_vectors[slot]):
            if q_token > 0.0:
                chain_enum(slot + 1, proposal + (token,), qs + [q_vectors[slot]], weight * q_token)

    chain_enum(0, (), [], 1.0)
    marginal = [0.0, 0.0, 0.0, 0.0]
    for outcome, weight in synthetic_law.items():
        marginal[outcome[0]] += weight
    synthetic_error = max(abs(marginal[i] - p_vectors[0][i]) for i in range(4))
    assert synthetic_error <= 1e-12 and abs(sum(synthetic_law.values()) - 1.0) < 1e-12

    prompt = (0, 1, 2)
    configs = [
        ('negated', 1.0, 5, 5, 4, None, None),
        ('negated', 0.6, 0, 6, 3, None, (1, 3, 2)),
        ('mixed', 1.3, 2, 5, 2, None, None),
        ('negated', 0.9, 4, 5, 2, 0.7, None),
        ('mixed', 1.1, 1, 4, 3, 1.4, None),
    ]
    observations = []
    overall = synthetic_error
    for kind, temperature, eos, quota, width, draft_temperature, schedule in configs:
        engine, target, draft, vocab = _sampling_world(kind)
        target_provider = _LogitsProvider(engine, target, prompt, vocab)
        draft_provider = _LogitsProvider(engine, draft, prompt, vocab)
        # The shipped trace path must agree bit-for-bit with cold logits.
        trace = engine.logits_trace(target, prompt, (0, 2))
        for index in range(3):
            cold = engine.cold(target, (*prompt, *(0, 2)[:index]))
            assert trace.logits[index] == cold
        ref = _ar_reference(target_provider, temperature, eos, quota)
        if draft_temperature is None:
            got = _greedy_spec_law(draft_provider, target_provider, temperature, eos, quota, width)
            error = _law_error(ref, got)
            if schedule is not None:
                varied = _greedy_spec_law(draft_provider, target_provider, temperature, eos,
                                          quota, width, schedule=schedule)
                error = max(error, _law_error(ref, varied))
                chunk_diff = max(abs(got[key] - varied.get(key, 0.0)) for key in set(got) | set(varied))
                assert chunk_diff <= 1e-12
            else:
                chunk_diff = 0.0
        else:
            got = _stochastic_spec_law(draft_provider, target_provider, temperature,
                                       draft_temperature, eos, quota, width)
            error = _law_error(ref, got)
            chunk_diff = 0.0
        observations.append({'draft': kind, 'temperature': temperature, 'eos': eos,
                             'quota': quota, 'width': width,
                             'draft_temperature': draft_temperature,
                             'sequences': len(ref), 'max_abs_error': error,
                             'chunk_schedule_diff': chunk_diff})
        overall = max(overall, error, chunk_diff)
    return {'threshold': 1e-10, 'max_abs_error': overall,
            'synthetic_zero_q_error': synthetic_error,
            'trace_matches_cold': True, 'configs': observations}


def _replay_scenario():
    from prefixpages import DecodeScheduler
    specs = [
        ('eos1', (0, 1, 2), 6, 5, 'neg', 0.8, 42, None),
        ('pause', (0, 2), 10, None, 'neg', 0.8, 202, None),
        ('cancel', (2, 3), 9, None, 'same', 0.7, 303, 0.9),
        ('long', (1, 2, 3), 8, None, 'neg', 1.1, 404, 0.8),
    ]
    script = [('tick', 3), ('tick', 4), ('pause', 'pause'), ('tick', 3),
              ('resume', 'pause'), ('tick', 2), ('tick', 6), ('cancel', 'cancel'),
              ('tick', 4), ('tick', 1), ('tick', 5)]

    def run():
        engine, target, draft, _ = _sampling_world('negated')
        # The 'same' spec needs the target model as its draft scope.
        scheduler = DecodeScheduler(engine, max_context=128, max_requests=8, max_span=4)
        for rid, prompt, quota, eos, kind, temperature, seed, draft_temperature in specs:
            draft_scope = target if kind == 'same' else draft
            kwargs = dict(max_new_tokens=quota, eos=eos, draft=draft_scope,
                          temperature=temperature, seed=seed)
            if draft_temperature is not None:
                kwargs['draft_temperature'] = draft_temperature
            scheduler.submit(rid, target, prompt, **kwargs)
        log, budgets = [], []
        for action, arg in script:
            if action == 'tick':
                events = scheduler.tick(arg)
                emitted = sum(len(event.span.tokens) for event in events)
                assert emitted <= arg
                budgets.append((arg, emitted))
                for event in events:
                    log.append((event.request_id, event.offset, event.span.tokens,
                                 event.span.accepted, event.span.rejected, event.state))
            elif action == 'pause':
                scheduler.pause(arg)
            elif action == 'resume':
                scheduler.resume(arg)
            else:
                scheduler.cancel(arg)
        finals = {}
        for rid, *_ in specs:
            status = scheduler.status(rid)
            finals[rid] = (status.state, status.stopped_by, status.tokens)
            if status.state in {'finished', 'cancelled'}:
                scheduler.collect(rid)
        return log, budgets, finals

    first = run()
    second = run()
    assert first == second, 'seeded scenario is not token-by-token replayable'
    log, budgets, finals = first
    published = {}
    quota_map = {spec[0]: spec[2] for spec in specs}
    eos_map = {spec[0]: spec[3] for spec in specs}
    for rid, offset, tokens, accepted, rejected, _state in log:
        assert tokens and all(type(token) is int and 0 <= token < 6 for token in tokens)
        assert offset == len(published.get(rid, ()))
        published[rid] = published.get(rid, ()) + tokens
        assert (accepted == len(tokens) if rejected == 0
                else rejected == 1 and accepted + 1 == len(tokens))
    for rid, (state, reason, tokens) in finals.items():
        assert len(tokens) <= quota_map[rid]
        eos = eos_map[rid]
        if eos is not None and eos in tokens:
            assert tokens.count(eos) == 1 and tokens[-1] == eos and reason == 'eos'
    assert finals['eos1'] == ('finished', 'eos', (5,))
    return {'events': len(log), 'ticks': len(budgets),
            'budgets': budgets, 'finals': {rid: list(value) for rid, value in finals.items()},
            'replay_identical': True}


def sampling_replay():
    """Seeded replay under interleaving/pause/resume/budget changes plus EOS and multi-accept."""
    from prefixpages.sampling import sample_block
    scenario = _replay_scenario()

    # Pause timing: a paused request emits nothing and resume matches uninterrupted.
    engine, target, draft, _ = _sampling_world('negated')
    scheduler = DecodeScheduler(engine, max_context=128, max_requests=2, max_span=4)
    scheduler.submit('p', target, (0, 2), max_new_tokens=10, eos=None, draft=draft,
                     temperature=0.8, seed=202)
    assert len(scheduler.tick(2)) == 2
    held = scheduler.status('p').tokens
    scheduler.pause('p')
    assert scheduler.tick(5) == () and scheduler.status('p').tokens == held
    scheduler.resume('p')
    while scheduler.status('p').state == 'ready':
        scheduler.tick(3)
    paused_tokens = scheduler.collect('p').tokens

    engine2, t2, d2, _ = _sampling_world('negated')
    plain = DecodeScheduler(engine2, max_context=128, max_requests=2, max_span=4)
    plain.submit('p', t2, (0, 2), max_new_tokens=10, eos=None, draft=d2,
                  temperature=0.8, seed=202)
    plain.tick(2)
    while plain.status('p').state == 'ready':
        plain.tick(3)
    plain_tokens = plain.collect('p').tokens
    assert paused_tokens == plain_tokens

    # Cross schedule invariance: tick(1) interleaved vs serial generous ticks
    # must yield identical per-request token streams for the same seeds.
    cross_specs = [
        ('eos1', (0, 1, 2), 6, 5, 'neg', 0.8, 42, None),
        ('pause', (0, 2), 10, None, 'neg', 0.8, 202, None),
        ('cancel', (2, 3), 9, None, 'same', 0.7, 303, 0.9),
        ('long', (1, 2, 3), 8, None, 'neg', 1.1, 404, 0.8),
    ]
    engine_x, tx, dx, _ = _sampling_world('negated')
    interleaved = DecodeScheduler(engine_x, max_context=128, max_requests=8, max_span=4)
    for rid, prompt, quota, eos, kind, temperature, seed, dt in cross_specs:
        dscope = tx if kind == 'same' else dx
        kwargs = dict(max_new_tokens=quota, eos=eos, draft=dscope,
                      temperature=temperature, seed=seed)
        if dt is not None:
            kwargs['draft_temperature'] = dt
        interleaved.submit(rid, tx, prompt, **kwargs)
    while any(interleaved.status(rid).state == 'ready' for rid, *_ in cross_specs):
        interleaved.tick(1)
    tick1_tokens = {rid: interleaved.collect(rid).tokens for rid, *_ in cross_specs}

    for rid, prompt, quota, eos, kind, temperature, seed, dt in cross_specs:
        engine_s, ts, ds, _ = _sampling_world('negated')
        serial = DecodeScheduler(engine_s, max_context=128, max_requests=2, max_span=4)
        dscope = ts if kind == 'same' else ds
        kwargs = dict(max_new_tokens=quota, eos=eos, draft=dscope,
                      temperature=temperature, seed=seed)
        if dt is not None:
            kwargs['draft_temperature'] = dt
        serial.submit(rid, ts, prompt, **kwargs)
        while serial.status(rid).state == 'ready':
            serial.tick(4)
        assert serial.collect(rid).tokens == tick1_tokens[rid], rid
    assert tuple(scenario['finals']['eos1'][2]) == tick1_tokens['eos1'] == (5,)
    assert tuple(scenario['finals']['long'][2]) == tick1_tokens['long']
    assert tuple(scenario['finals']['pause'][2]) == tick1_tokens['pause']

    # Pinned EOS delivery exactly once and terminal no-refill.
    engine3, t3, d3, _ = _sampling_world('negated')
    eos_scheduler = DecodeScheduler(engine3, max_context=128, max_requests=2, max_span=4)
    eos_scheduler.submit('eos', t3, (0, 1, 2), max_new_tokens=4, eos=5, draft=d3,
                        temperature=0.8, seed=42)
    events = eos_scheduler.tick(3)
    assert len(events) == 1 and events[0].span.tokens == (5,)
    eos_status = eos_scheduler.collect('eos')
    assert eos_status.tokens == (5,) and eos_status.stopped_by == 'eos'
    assert eos_scheduler.tick(5) == ()

    # Kernel contracts: multi-admit and disagreement correction tail discard.
    decision = sample_block(((1.0, 0.0, 0.0, 0.0),) * 3, (0, 0, 0), seed=1)
    assert decision.tokens == (0, 0, 0) and decision.accepted == 3
    decision = sample_block(((0.0, 1.0, 0.0, 0.0),), (0,), seed=1)
    assert decision.tokens == (1,) and decision.rejected == 1
    decision = sample_block(((1.0, 0.0, 0.0, 0.0), (0.2, 0.2, 0.0, 0.6)),
                            (0, 2), seed=7)
    assert decision.accepted == 1 and decision.rejected == 1
    assert decision.tokens[0] == 0 and decision.tokens[1] in (0, 1, 3)

    # Real scheduler seed scan observes multi-token admitted spans.
    multi_spans = 0
    for seed in range(40):
        world, wt, wd, _ = _sampling_world('same')
        scanner = DecodeScheduler(world, max_context=128, max_requests=2, max_span=4)
        scanner.submit('m', wt, (0, 1, 2), max_new_tokens=8, eos=None, draft=wt,
                        temperature=0.3, seed=seed)
        for event in scanner.tick(100):
            multi_spans += int(event.span.accepted >= 2)
        scanner.collect('m')
    assert multi_spans > 0

    # Monte Carlo wiring: seeded first-token frequencies track target temperature law.
    from prefixpages.sampling import temperature_distribution
    mc_engine, mc_target, mc_draft, vocab = _sampling_world('negated')
    mc_scheduler = DecodeScheduler(mc_engine, max_context=128, max_requests=2, max_span=4)
    expected = temperature_distribution(mc_engine.cold(mc_target, (0, 1, 2)), 1.0)
    counts = [0] * vocab
    samples = 1200
    for seed in range(samples):
        mc_scheduler.submit('mc', mc_target, (0, 1, 2), max_new_tokens=1, eos=None,
                            draft=mc_draft, temperature=1.0, seed=seed)
        mc_events = mc_scheduler.tick(10)
        assert len(mc_events) == 1 and len(mc_events[0].span.tokens) == 1
        counts[mc_events[0].span.tokens[0]] += 1
        mc_scheduler.collect('mc')
    frequency_error = max(abs(counts[i] / samples - expected[i]) for i in range(vocab))
    assert frequency_error < 0.06

    return {'scenario': scenario, 'pause_matches_uninterrupted': True,
            'cross_budget_interleave_invariant': True,
            'eos_pinned': (5,), 'multi_accept_spans_seed_scan': multi_spans,
            'monte_carlo_samples': samples, 'monte_carlo_max_error': frequency_error}


DECODE_CHECKS['sampling'] = sampling_distribution
DECODE_CHECKS['replay'] = sampling_replay


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inspect prefix cache and speculative token traces')
    parser.add_argument('workflow', nargs='?', default='all', choices=('all', 'decode', *WORKFLOWS, *DECODE_CHECKS))
    selection = parser.parse_args().workflow
    traces = WORKFLOWS | DECODE_CHECKS
    chosen = traces if selection == 'all' else DECODE_CHECKS if selection == 'decode' else {selection: traces[selection]}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(),
                      'workflows': {label: trace_check() for label, trace_check in chosen.items()}}))
