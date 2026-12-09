"""Deterministic unit tests for temperature speculative sampling and replay.

Run with either::

    python3 -B -m unittest discover -s tests -v
    python3 -m pytest tests

The heavier exhaustive 1e-10 sequence enumeration lives in
``scripts/verify.py sampling``; these tests cover the same contracts with
small bounded cases and never use statistical tolerances.
"""

import os
import sys
import unittest
from dataclasses import replace
from math import exp, fsum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prefixpages import DecodeScheduler, PrefixEngine, Scope, sample_request
from prefixpages.fixtures import small_model
from prefixpages.sampling import (
    acceptance_probability,
    block_outcome_law,
    residual_distribution,
    seeded_uniform,
    temperature_distribution,
)


def make_world():
    engine = PrefixEngine(block_size=2, capacity_pages=16)
    target = Scope('target')
    draft = Scope('draft')
    model = small_model()
    engine.register(target, model)
    negated = replace(model, value=tuple(tuple(-v for v in row) for row in model.value))
    engine.register(draft, negated)
    return engine, target, draft


def cold_greedy(engine, scope, prompt, count):
    result = []
    for _ in range(count):
        logits = engine.cold(scope, (*prompt, *result))
        result.append(max(range(len(logits)), key=logits.__getitem__))
    return tuple(result)


class KernelMathTests(unittest.TestCase):
    def test_temperature_distribution_matches_independent_softmax(self):
        logits = (0.639669, 0.316313, -0.449416, 0.058749, 0.570929, -0.032728)
        for temperature in (0.5, 0.7, 1.0, 1.7):
            scaled = [value / temperature for value in logits]
            peak = max(scaled)
            numerators = [exp(value - peak) for value in scaled]
            total = fsum(numerators)
            reference = tuple(value / total for value in numerators)
            got = temperature_distribution(logits, temperature)
            self.assertEqual(len(got), len(reference))
            for left, right in zip(got, reference, strict=True):
                self.assertAlmostEqual(left, right, places=12)
            self.assertAlmostEqual(fsum(got), 1.0, places=12)

    def test_seeded_uniform_is_deterministic_and_valid(self):
        first = seeded_uniform(42, 3, 0)
        self.assertEqual(first, seeded_uniform(42, 3, 0))
        self.assertNotEqual(first, seeded_uniform(42, 4, 0))
        self.assertNotEqual(first, seeded_uniform(42, 3, 1))
        for step in range(100):
            for lane in range(3):
                value = seeded_uniform(1234, step, lane)
                self.assertTrue(0.0 <= value < 1.0)

    def test_zero_draft_probability_branch(self):
        target = (0.1, 0.4, 0.5)
        draft = (0.0, 0.5, 0.5)
        # Proposed token with no draft mass but positive target mass: accept.
        self.assertEqual(acceptance_probability(target, draft, 0), 1.0)
        probability, mass = residual_distribution(target, draft)
        self.assertAlmostEqual(mass, fsum(max(0.0, p - q) for p, q in zip(target, draft)), places=15)
        self.assertAlmostEqual(fsum(probability), 1.0, places=15)
        # Fully supported q == p leaves no residual mass; fallback stays valid.
        _, zero_mass = residual_distribution(target, target)
        self.assertEqual(zero_mass, 0.0)

    def test_averaged_general_kernel_reproduces_target_first_token_law(self):
        p_vectors = ((0.10, 0.20, 0.30, 0.40),
                      (0.50, 0.00, 0.50, 0.00),
                      (0.05, 0.05, 0.45, 0.45))
        q_vectors = ((0.00, 0.50, 0.00, 0.50),
                     (0.25, 0.25, 0.25, 0.25),
                     (0.00, 0.00, 1.00, 0.00))
        law = {}

        def enumerate_chains(slot, proposal, qs, weight):
            if slot == len(p_vectors):
                for outcome, block_weight in block_outcome_law(
                        p_vectors, proposal, draft_probs=qs).items():
                    law[outcome] = law.get(outcome, 0.0) + weight * block_weight
                return
            for token, q_token in enumerate(q_vectors[slot]):
                if q_token > 0.0:
                    enumerate_chains(slot + 1, proposal + (token,),
                                     qs + [q_vectors[slot]], weight * q_token)

        enumerate_chains(0, (), [], 1.0)
        marginal = [0.0] * 4
        for outcome, weight in law.items():
            marginal[outcome[0]] += weight
        for token, expected in enumerate(p_vectors[0]):
            self.assertLess(abs(marginal[token] - expected), 1e-12)
        self.assertAlmostEqual(sum(law.values()), 1.0, places=12)

    def test_point_draft_block_matches_ar_prefix_products(self):
        # With greedy point drafts the block law weights are exactly the AR
        # transition products over the emitted prefix.
        p0 = (0.2, 0.3, 0.5)
        p1 = (0.1, 0.6, 0.3)
        draft = (2, 1)  # d0 = target mode at slot0? p0[2]=0.5; d1 arbitrary
        law = block_outcome_law((p0, p1), draft)
        # Rejection at slot 0 correction outcomes: (x,) with x != 2, weight p0[x].
        self.assertAlmostEqual(law[(0,)], p0[0], places=15)
        self.assertAlmostEqual(law[(1,)], p0[1], places=15)
        self.assertNotIn((2,), law)
        # All accepted outcome weight = p0[2] * p1[1].
        self.assertAlmostEqual(law[(2, 1)], p0[2] * p1[1], places=15)
        total = sum(law.values())
        self.assertAlmostEqual(total, 1.0, places=12)


class SchedulerSamplingTests(unittest.TestCase):
    def run_script(self, engine, target, draft, script, specs):
        scheduler = DecodeScheduler(engine, max_context=128, max_requests=8, max_span=4)
        for rid, prompt, quota, eos, kind, temperature, seed, dt in specs:
            draft_scope = target if kind == 'same' else draft
            kwargs = dict(max_new_tokens=quota, eos=eos, draft=draft_scope,
                          temperature=temperature, seed=seed)
            if dt is not None:
                kwargs['draft_temperature'] = dt
            scheduler.submit(rid, target, prompt, **kwargs)
        log, usage = [], []
        for action, arg in script:
            if action == 'tick':
                events = scheduler.tick(arg)
                emitted = sum(len(event.span.tokens) for event in events)
                self.assertLessEqual(emitted, arg)
                usage.append((arg, emitted))
                for event in events:
                    log.append((event.request_id, event.offset, event.span.tokens,
                                event.span.accepted, event.span.rejected, event.state))
            elif action == 'pause':
                scheduler.pause(arg)
            elif action == 'resume':
                scheduler.resume(arg)
            else:
                scheduler.cancel(arg)
        finals = {rid: scheduler.status(rid).tokens for rid, *_ in specs}
        for rid, *_ in specs:
            status = scheduler.status(rid)
            if status.state in {'finished', 'cancelled'}:
                scheduler.collect(rid)
        return log, usage, finals

    def test_seeded_script_replays_token_by_token(self):
        specs = [
            ('a', (0, 1, 2), 6, 5, 'neg', 0.8, 42, None),
            ('b', (0, 2), 10, None, 'neg', 0.8, 202, None),
            ('c', (2, 3), 9, None, 'same', 0.7, 303, 0.9),
        ]
        script = [('tick', 3), ('tick', 4), ('pause', 'b'), ('tick', 3),
                  ('resume', 'b'), ('tick', 2), ('tick', 6), ('cancel', 'c'),
                  ('tick', 4), ('tick', 1)]
        world1 = make_world()
        world2 = make_world()
        first = self.run_script(*world1, script, specs)
        second = self.run_script(*world2, script, specs)
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])
        self.assertEqual(first[2]['a'], (5,))

    def test_budget_is_never_exceeded_and_spans_are_legal(self):
        engine, target, draft = make_world()
        scheduler = DecodeScheduler(engine, max_context=128, max_requests=2)
        scheduler.submit('r', target, (0, 1, 2), max_new_tokens=8, eos=None,
                         draft=draft, temperature=0.9, seed=7)
        for budget in (1, 1, 2, 3):
            events = scheduler.tick(budget)
            self.assertLessEqual(sum(len(e.span.tokens) for e in events), budget)
            for event in events:
                self.assertTrue(event.span.tokens)
                self.assertTrue(all(0 <= token < 6 for token in event.span.tokens))
                if event.span.rejected == 0:
                    self.assertEqual(event.span.accepted, len(event.span.tokens))
                else:
                    self.assertEqual(event.span.accepted + 1, len(event.span.tokens))
        scheduler.cancel('r')
        scheduler.collect('r')

    def test_eos_delivered_once_and_terminates(self):
        engine, target, draft = make_world()
        scheduler = DecodeScheduler(engine)
        scheduler.submit('eos', target, (0, 1, 2), max_new_tokens=4, eos=5,
                         draft=draft, temperature=0.8, seed=42)
        events = scheduler.tick(3)
        self.assertEqual([e.span.tokens for e in events], [(5,)])
        status = scheduler.collect('eos')
        self.assertEqual(status.tokens, (5,))
        self.assertEqual(status.stopped_by, 'eos')
        self.assertEqual(scheduler.tick(5), ())

    def test_stream_invariant_to_tick_budget_chunking(self):
        # tick(1) chunking
        engine1, target1, draft1 = make_world()
        s1 = DecodeScheduler(engine1)
        s1.submit('r', target1, (0, 2), max_new_tokens=6, eos=None, draft=draft1,
                  temperature=0.8, seed=202)
        while s1.status('r').state == 'ready':
            s1.tick(1)
        tokens_small = s1.collect('r').tokens
        # generous chunking
        engine2, target2, draft2 = make_world()
        s2 = DecodeScheduler(engine2)
        s2.submit('r', target2, (0, 2), max_new_tokens=6, eos=None, draft=draft2,
                  temperature=0.8, seed=202)
        while s2.status('r').state == 'ready':
            s2.tick(4)
        tokens_large = s2.collect('r').tokens
        self.assertEqual(tokens_small, tokens_large)
        self.assertEqual(len(tokens_small), 6)

    def test_legacy_greedy_path_unchanged(self):
        engine, target, draft = make_world()
        scheduler = DecodeScheduler(engine, max_context=80, max_requests=3, max_span=4)
        prompt = (0, 1, 2)
        scheduler.submit('same', target, prompt, max_new_tokens=5, draft=target)
        spans = scheduler.tick(5)
        self.assertEqual([event.span.accepted for event in spans], [4, 1])
        status = scheduler.collect('same')
        self.assertEqual(status.tokens, cold_greedy(engine, target, prompt, 5))

    def test_sample_request_convenience(self):
        engine, target, draft = make_world()
        result = sample_request(engine, target, (0, 1, 2), max_new_tokens=4,
                                temperature=0.7, seed=3, eos=None, draft=draft)
        self.assertLessEqual(len(result.tokens), 4)
        self.assertTrue(all(0 <= token < 6 for token in result.tokens))
        self.assertTrue(result.events)

    def test_draft_none_pure_target_sampling(self):
        engine, target, _draft = make_world()
        scheduler = DecodeScheduler(engine, max_context=128, max_requests=2, max_span=4)
        scheduler.submit('nodraft', target, (0, 1, 2), max_new_tokens=6, eos=None,
                         draft=None, temperature=0.8, seed=99)
        events = scheduler.tick(10)
        tokens = scheduler.collect('nodraft').tokens
        self.assertEqual(len(tokens), 6)
        self.assertEqual(sum(len(e.span.tokens) for e in events), 6)
        # Replay with the same seed and chunking must match.
        engine2, target2, _ = make_world()
        scheduler2 = DecodeScheduler(engine2, max_context=128, max_requests=2, max_span=4)
        scheduler2.submit('nodraft', target2, (0, 1, 2), max_new_tokens=6, eos=None,
                          draft=None, temperature=0.8, seed=99)
        events2 = scheduler2.tick(10)
        tokens2 = scheduler2.collect('nodraft').tokens
        self.assertEqual(tokens, tokens2)
        self.assertEqual([e.span.tokens for e in events],
                         [e.span.tokens for e in events2])

    def test_sample_request_without_draft(self):
        engine, target, _draft = make_world()
        result = sample_request(engine, target, (0, 1, 2), max_new_tokens=3,
                                temperature=1.0, seed=5, eos=5, draft=None)
        self.assertLessEqual(len(result.tokens), 3)
        if 5 in result.tokens:
            self.assertEqual(result.tokens[-1], 5)
            self.assertEqual(result.stopped_by, 'eos')


if __name__ == '__main__':
    unittest.main(verbosity=2)
