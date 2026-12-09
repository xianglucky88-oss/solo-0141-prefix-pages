"""Acceptance tests for projection-weight split-end deployment.

Run from the repository root:

    python3 -m unittest discover -s tests -v

These tests exercise only the public ``prefixpages`` API and encode the task's
acceptance contract: shard-only device holdings, length/generation coverage,
1e-9 vocabulary-score agreement at every position, projected-token stability
after weight migration, and explicit unavailability with other deployments
still serving.
"""

import unittest

from prefixpages import (
    ComputeFleet,
    DeploymentUnavailable,
    PrefixEngine,
    Scope,
    SplitPrefixEngine,
    deploy_split,
)
from prefixpages.cold import evaluate
from prefixpages.fixtures import small_model
from dataclasses import replace

TOLERANCE = 1e-9
PROMPTS = ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3, 4),
           (0, 1, 2, 3, 4, 5), (5, 4, 3, 2, 1, 0), (2, 5, 0, 3, 1, 4, 2))


def max_abs_error(left, right):
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


class SplitDeploymentEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.model = small_model()
        self.engine = PrefixEngine(block_size=2, capacity_pages=16)
        self.scope = Scope('full-reference')
        self.engine.register(self.scope, self.model)

    def full_logits(self, tokens):
        return self.engine.cold(self.scope, tokens)

    def test_every_prompt_and_topology_matches_full_deployment(self):
        for device_count in (1, 2, 3):
            deployment = deploy_split(self.model, device_count,
                                     name=f'test-eq-{device_count}',
                                     block_size=2, capacity_pages=16)
            for prompt in PROMPTS:
                with self.subTest(devices=device_count, prompt=prompt):
                    result = deployment.run(prompt)
                    self.assertLessEqual(
                        max_abs_error(result.logits, self.full_logits(prompt)), TOLERANCE)
                    self.assertEqual(result.logits, deployment.cold(prompt))

    def test_devices_hold_only_their_assigned_rows(self):
        deployment = deploy_split(self.model, 2, name='test-shards')
        placement = deployment.placement()
        self.assertEqual(
            sorted(i for group in placement['vocab_rows'].values() for i in group),
            list(range(len(self.model.embeddings))))
        self.assertEqual(
            sorted(i for group in placement['channel_rows'].values() for i in group),
            list(range(self.model.width)))
        for endpoint in deployment.endpoints:
            shard = endpoint.shard
            self.assertLess(shard.vocab_row_count, len(self.model.embeddings))
            self.assertLess(shard.channel_row_count, self.model.width)
            for index, row in zip(shard.vocab_indices, shard.embedding_rows, strict=True):
                self.assertIs(row, self.model.embeddings[index])
            for kind, matrix in (('query', self.model.query),
                                ('key', self.model.key),
                                ('value', self.model.value)):
                rows = getattr(shard, f'{kind}_rows')
                for index, row in zip(shard.channel_indices, rows, strict=True):
                    self.assertIs(row, matrix[index])
            # The endpoint's weight view exposes exactly its shard matrices.
            self.assertEqual(set(endpoint.weights), {'embeddings', 'query', 'key', 'value'})

    def test_generation_scores_match_at_every_position(self):
        deployment = deploy_split(self.model, 2, name='test-generate')
        for prompt, count in (((0, 1, 2), 6), ((4, 5), 5)):
            with self.subTest(prompt=prompt):
                generated = deployment.generate(prompt, max_new_tokens=count)
                reference_tokens = []
                for step in range(count):
                    scores = self.full_logits((*prompt, *reference_tokens))
                    self.assertLessEqual(
                        max_abs_error(generated.scores[step], scores), TOLERANCE)
                    reference_tokens.append(max(range(len(scores)), key=scores.__getitem__))
                self.assertEqual(generated.tokens, tuple(reference_tokens))

    def test_invalid_inputs_rejected_before_compute(self):
        deployment = deploy_split(self.model, 2, name='test-validation')
        for bad in ((), (0, 99), (999, 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    deployment.run(bad)


class MigrationMetricTests(unittest.TestCase):
    def test_migrating_shard_keeps_hot_projected_token_count(self):
        model = small_model()
        fleet = ComputeFleet()
        for device_id in ('m-1', 'm-2', 'm-3', 'm-4'):
            fleet.add_device(device_id)
        deployment = fleet.deploy('migrate', model, ('m-1', 'm-2'),
                                  block_size=2, capacity_pages=8)
        prompt = (0, 1, 2, 3, 4)
        deployment.run(prompt)
        hot = deployment.run(prompt)
        self.assertEqual((hot.stats.reused_tokens, hot.stats.projected_tokens), (4, 1))

        fleet.migrate('migrate', 'm-2', 'm-3')
        self.assertEqual(fleet.device('m-2').shard, None)
        self.assertIsNotNone(fleet.device('m-3').shard)
        after = deployment.run(prompt)
        self.assertEqual(after.stats.projected_tokens, hot.stats.projected_tokens)
        self.assertEqual(after.stats.reused_tokens, hot.stats.reused_tokens)
        self.assertEqual(after.logits, evaluate(model, prompt))
        self.assertEqual(deployment.stats().resident_pages, 2)

        fleet.migrate('migrate', 'm-1', 'm-4')
        after_second = deployment.run(prompt)
        self.assertEqual(after_second.stats.projected_tokens, 1)
        self.assertEqual(after_second.stats.reused_tokens, 4)
        self.assertEqual(after_second.logits, evaluate(model, prompt))

    def test_migration_with_block_size_four_long_prompt(self):
        model = small_model()
        fleet = ComputeFleet()
        for device_id in ('b-1', 'b-2', 'b-3'):
            fleet.add_device(device_id)
        deployment = fleet.deploy('migrate-b4', model, ('b-1', 'b-2'),
                                  block_size=4, capacity_pages=8)
        prompt = (0, 1, 2, 3, 4, 5, 0)
        deployment.run(prompt)
        hot = deployment.run(prompt)
        self.assertEqual(hot.stats.projected_tokens, 3)
        fleet.migrate('migrate-b4', 'b-2', 'b-3')
        after = deployment.run(prompt)
        self.assertEqual(after.stats.projected_tokens, hot.stats.projected_tokens)
        self.assertEqual(after.stats.reused_tokens, hot.stats.reused_tokens)
        self.assertLessEqual(max_abs_error(after.logits, evaluate(model, prompt)), TOLERANCE)


class OfflineIsolationTests(unittest.TestCase):
    def test_offline_endpoint_reports_unavailable_others_serve(self):
        model = small_model()
        fleet = ComputeFleet()
        for device_id in ('crit-1', 'crit-2', 'ok-1', 'ok-2'):
            fleet.add_device(device_id)
        critical = fleet.deploy('critical', model, ('crit-1', 'crit-2'),
                                block_size=2, capacity_pages=8)
        other = fleet.deploy('other', model, ('ok-1', 'ok-2'),
                            block_size=2, capacity_pages=8)
        prompt = (0, 1, 2, 3)
        critical.run(prompt)
        other.run(prompt)

        fleet.offline('crit-1')
        with self.assertRaises(DeploymentUnavailable) as context:
            critical.run(prompt)
        error = context.exception
        self.assertEqual(error.deployment, 'critical')
        self.assertIn('crit-1', error.offline_endpoints)
        self.assertIn('unavailable', str(error).lower())
        for call in (lambda: critical.cold(prompt),
                     lambda: critical.generate(prompt, 2),
                     lambda: critical.greedy_trace(prompt),
                     lambda: critical.reserve(prompt)):
            with self.subTest(call=call.__name__ if hasattr(call, '__name__') else 'call'):
                with self.assertRaises(DeploymentUnavailable):
                    call()

        result = other.run(prompt)
        self.assertLessEqual(max_abs_error(result.logits, evaluate(model, prompt)), TOLERANCE)

        fleet.reconnect('crit-1')
        recovered = critical.run(prompt)
        self.assertEqual(recovered.logits, evaluate(model, prompt))
        # The failed request never touched the cache; the warm blocks are still
        # fully reused after the endpoint returns.
        self.assertEqual(recovered.stats.reused_tokens, 4)
        self.assertEqual(recovered.stats.projected_tokens, 0)


class SchedulerIntegrationTests(unittest.TestCase):
    def test_decode_scheduler_runs_on_split_engine(self):
        from prefixpages import DecodeScheduler

        model = small_model()
        adapter = SplitPrefixEngine(block_size=2, capacity_pages=16)
        target = Scope('target')
        draft = Scope('draft')
        adapter.register(target, model, endpoints=('t0', 't1'))
        different = replace(
            model, value=tuple(tuple(-v for v in row) for row in model.value))
        adapter.register(draft, different, endpoints=('d0', 'd1'))

        scheduler = DecodeScheduler(adapter, max_context=80, max_requests=3)
        scheduler.submit('q', target, (0, 1, 2), max_new_tokens=5, draft=target)
        spans = scheduler.tick(5)
        self.assertEqual([(e.span.accepted, e.span.rejected) for e in spans], [(4, 0), (1, 0)])
        status = scheduler.collect('q')
        reference_engine = PrefixEngine(2, 16)
        reference_scope = Scope('ref')
        reference_engine.register(reference_scope, model)
        expected = []
        for _ in range(5):
            scores = reference_engine.cold(reference_scope, (*(0, 1, 2), *expected))
            expected.append(max(range(6), key=scores.__getitem__))
        self.assertEqual(status.tokens, tuple(expected))


if __name__ == '__main__':
    unittest.main(verbosity=2)
