import json
import math
import tempfile
import unittest
from pathlib import Path

from prefixpages import PrefixEngine, Scope
from prefixpages.continuous import (
    BaseIdentityMismatch,
    CalibrationCondition,
    CalibrationSpec,
    SlotSpec,
    calibrate,
    load_adapter,
)
from prefixpages.fixtures import small_model


class ContinuousAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = small_model()
        cls.spec = CalibrationSpec(
            slots=(SlotSpec("style"),),
            conditions=(CalibrationCondition((0, 1, 2), (3, 4), "margin", -0.30),),
            norm_budget=5.0,
            random_starts=8,
            max_kkt_solves=96,
            adapter_id="unit-style",
        )
        cls.report = calibrate(cls.model, cls.spec)
        if not cls.report.publishable:
            raise AssertionError(cls.report.reason)
        cls.temp = tempfile.TemporaryDirectory()
        cls.artifact_path = Path(cls.temp.name) / "adapter.json"
        cls.report.write_artifact(cls.artifact_path)
        cls.adapter = load_adapter(cls.artifact_path, cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_constraint_and_minimum_norm(self):
        observation = self.report.condition_observations[0]
        self.assertGreaterEqual(observation["slack"], -1e-8)
        self.assertAlmostEqual(
            self.report.norm,
            math.sqrt(sum(x * x for _, values in self.report.slots for x in values)),
            places=12,
        )
        # The deterministic KKT solution is a small nonzero minimum.
        self.assertAlmostEqual(self.report.norm, 1.264016341, delta=1e-6)
        self.assertLess(self.report.norm, self.spec.norm_budget)

    def test_artifact_roundtrip_and_base_identity(self):
        reloaded = load_adapter(json.loads(self.artifact_path.read_text()), self.model)
        self.assertEqual(reloaded.artifact.base_identity, self.report.base_identity)
        for key, values in self.report.slots:
            for actual, expected in zip(reloaded.slots[key], values, strict=True):
                self.assertAlmostEqual(actual, expected, places=14)
        wrong = small_model(adapter_strength=0.37)
        with self.assertRaises(BaseIdentityMismatch):
            load_adapter(self.artifact_path, wrong)

    def test_cache_matches_reference_across_prefixes_and_pages(self):
        engine = PrefixEngine(block_size=2, capacity_pages=8)
        scope = Scope("unit-base")
        engine.register(scope, self.model)
        prompt = (0, 1, 2, 5, 4, 3)
        for length in range(1, len(prompt) + 1):
            prefix = prompt[:length]
            reference = self.adapter.logits(prefix)
            cached = self.adapter.run(engine, scope, prefix)
            self.assertEqual(len(cached.logits), len(reference))
            self.assertTrue(all(abs(a - b) <= 1e-12 for a, b in zip(cached.logits, reference)))
            self.assertEqual(
                max(range(len(reference)), key=reference.__getitem__),
                max(range(len(cached.logits)), key=cached.logits.__getitem__),
            )

    def test_budget_failure_is_not_published(self):
        spec = CalibrationSpec(
            slots=(SlotSpec("s"),),
            conditions=(CalibrationCondition((0, 1, 2), (3, 4), "margin", 0.6),),
            norm_budget=1.0,
            random_starts=8,
            max_kkt_solves=80,
        )
        report = calibrate(self.model, spec)
        self.assertFalse(report.publishable)
        self.assertEqual(report.status, "over_budget")

    def test_json_request_alias_and_protection_zero_origin(self):
        request = {
            "slots": ["protected"],
            "conditions": [
                {"prompt": [0, 1, 2], "pair": [3, 4], "max_change": 0.5}
            ],
        }
        report = calibrate(self.model, request)
        self.assertTrue(report.publishable, report.reason)
        self.assertEqual(report.norm, 0.0)
        self.assertAlmostEqual(report.condition_observations[0]["absolute_change"], 0.09909450489195137, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
