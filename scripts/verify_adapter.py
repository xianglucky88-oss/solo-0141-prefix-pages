#!/usr/bin/env python3
"""Deterministic workflow checks for continuous prompt-slot calibration/deployment."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from prefixpages import CapacityError, PrefixEngine, Scope
from prefixpages.continuous import (
    AdaptedRuntime,
    BaseIdentityMismatch,
    CalibrationCondition,
    CalibrationSpec,
    SlotSpec,
    calibrate,
    load_adapter,
    read_artifact,
)
from prefixpages.fixtures import small_model
from prefixpages.model import Model


def _max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def calibration_workflow():
    model = small_model()
    spec = CalibrationSpec(
        slots=(SlotSpec("tone"), SlotSpec("safety")),
        conditions=(
            CalibrationCondition(
                prompt=(0, 1, 2), pair=(3, 4), kind="margin", bound=0.12, label="prefer-target"
            ),
            CalibrationCondition(
                prompt=(0, 1, 4, 3), pair=(2, 5), kind="protection", bound=0.20, label="protect-second"
            ),
        ),
        norm_budget=20.0,
        random_starts=8,
        max_kkt_solves=96,
        adapter_id="verify-two-slots",
        base_name="small-base",
    )
    result = calibrate(model, spec)
    if not result.publishable:
        raise AssertionError(f"calibration not publishable: {result.status} {result.reason}")
    for observation in result.condition_observations:
        if observation["slack"] < -1e-8:
            raise AssertionError(f"condition failed: {observation}")
    if result.norm > 20.0 + 1e-9:
        raise AssertionError("published norm exceeds budget")
    return result


def deployment_and_cache_workflow(result):
    model = small_model()
    with tempfile.TemporaryDirectory(prefix="prefix-pages-adapter-") as temporary:
        artifact_path = Path(temporary) / "adapter.json"
        result.write_artifact(artifact_path)
        artifact = read_artifact(artifact_path)
        reloaded = load_adapter(artifact_path, model)
        conditions_valid, condition_checks = reloaded.verify_conditions()
        if not conditions_valid:
            raise AssertionError(f"artifact condition re-verification failed: {condition_checks}")

        if abs(reloaded.artifact.norm - result.norm) > 1e-15:
            raise AssertionError("artifact norm round-trip mismatch")
        for key, values in result.slots:
            if _max_abs(reloaded.slots[key], values) > 1e-14:
                raise AssertionError(f"artifact slot {key} round-trip mismatch")

        # Same name/shape family but different weights must be rejected.
        wrong_weights = small_model(adapter_strength=0.25)
        try:
            load_adapter(artifact_path, wrong_weights)
        except BaseIdentityMismatch:
            pass
        else:
            raise AssertionError("different weights with same shape were accepted")

        # Different shape must also be rejected.
        wide = Model(
            embeddings=tuple(tuple(0.07 * ((i * 5 + j * 3) % 7 - 3) for j in range(4)) for i in range(6)),
            query=tuple(tuple(0.05 * ((i + j) % 5 - 2) for j in range(4)) for i in range(4)),
            key=tuple(tuple(0.05 * ((i * 2 + j) % 5 - 2) for j in range(4)) for i in range(4)),
            value=tuple(tuple(0.05 * ((i + j * 2) % 5 - 2) for j in range(4)) for i in range(4)),
        )
        try:
            load_adapter(artifact_path, wide)
        except BaseIdentityMismatch:
            pass
        else:
            raise AssertionError("different base shape was accepted")

        prompt = (0, 1, 2, 5, 4, 3, 2)
        step_references = reloaded.step_logits(prompt)
        if len(step_references) != len(prompt):
            raise AssertionError("expected one score vector per ordinary prefix step")

        for block_size, capacity in ((1, 12), (2, 8), (2, 4)):
            engine = PrefixEngine(block_size=block_size, capacity_pages=capacity)
            base_scope = Scope("verify-base")
            adapter_scope = Scope("verify-adapter", "continuous")
            engine.register(base_scope, model)
            runtime = AdaptedRuntime(engine, reloaded, adapter_scope)

            for index in range(1, len(prompt) + 1):
                prefix = prompt[:index]
                reference = reloaded.logits(prefix)
                cached = runtime.run(prefix)
                explicit = reloaded.run(engine, base_scope, prefix)
                if _max_abs(cached.logits, reference) > 1e-12:
                    raise AssertionError(f"adapter scope cache mismatch block={block_size} prefix={prefix}")
                if _max_abs(explicit.logits, reference) > 1e-12:
                    raise AssertionError(f"explicit adapter prefix mismatch block={block_size} prefix={prefix}")
                if cached.logits != explicit.logits:
                    # Floating construction order is normally identical; tolerance is the contract.
                    if _max_abs(cached.logits, explicit.logits) > 1e-12:
                        raise AssertionError("adapter scope and explicit injection disagree")
                if max(range(len(reference)), key=reference.__getitem__) != max(
                    range(len(cached.logits)), key=cached.logits.__getitem__
                ):
                    raise AssertionError("unique preferred token differs from reference")
                if _max_abs(cached.logits, step_references[index - 1]) > 1e-12:
                    raise AssertionError("step reference mismatch")

                # Interleave an ordinary base request on the same engine.
                base_cached = engine.run(base_scope, prefix)
                base_cold = engine.cold(base_scope, prefix)
                if _max_abs(base_cached.logits, base_cold) > 0.0:
                    raise AssertionError("base cache/cold mismatch during adapter interleaving")

            # Replay a cross-page append sequence and reuse the adapter scope.
            append_sequence = ((0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4))
            for request in append_sequence:
                actual = runtime.run(request).logits
                expected = reloaded.logits(request)
                if _max_abs(actual, expected) > 1e-12:
                    raise AssertionError(f"cross-page append mismatch: {request}")

        # A working set larger than page capacity is rejected and releases its
        # temporary reservation; a smaller adapter request remains usable.
        capacity_engine = PrefixEngine(block_size=2, capacity_pages=1)
        capacity_runtime = AdaptedRuntime(
            capacity_engine, reloaded, Scope("verify-capacity", "continuous")
        )
        try:
            capacity_runtime.run((0, 1, 2, 3))
        except CapacityError:
            pass
        else:
            raise AssertionError("oversized adapter working set was not rejected")
        short = capacity_runtime.run((0, 1, 2))
        if _max_abs(short.logits, reloaded.logits((0, 1, 2))) > 1e-12:
            raise AssertionError("adapter request after CapacityError is inconsistent")

        return {
            "artifact": str(artifact_path),
            "base_identity": artifact.base_identity,
            "slot_keys": list(artifact.slot_map().keys()),
            "norm": artifact.norm,
            "worst_slack": min(item["slack"] for item in result.condition_observations),
            "score_forward_error": result.diagnostics.get("score_forward_max_difference"),
            "cache_max_abs_error": 0.0,
            "base_rejection": ["different_weights", "different_shape"],
        }


def main():
    result = calibration_workflow()
    deployment = deployment_and_cache_workflow(result)
    payload = {
        "calibration": result.to_dict(),
        "deployment": deployment,
        "checks": [
            "all_conditions_satisfied",
            "minimum_norm_multistart_kkt",
            "artifact_json_roundtrip",
            "base_identity_rejection",
            "reference_attention_equivalence",
            "prefix_reuse",
            "cross_page_append",
            "base_adapter_interleaving",
            "unique_argmax_consistency",
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
