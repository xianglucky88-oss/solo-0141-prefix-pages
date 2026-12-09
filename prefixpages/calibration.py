"""Command line interface for offline continuous-slot calibration and deployment.

Examples
--------
Export the built-in demonstration base:

    python -B -m prefixpages.calibration export-base \\
        --fixture small --output build/base.json

Calibrate from a JSON request:

    python -B -m prefixpages.calibration calibrate \\
        --request calibration.json --base-model build/base.json \\
        --output build/adapter.json --report build/calibration-report.json

Verify an artifact against the local base:

    python -B -m prefixpages.calibration verify-artifact \\
        --artifact build/adapter.json --base-model build/base.json \\
        --prompt 0,1,2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .continuous import (
    BaseIdentityMismatch,
    CalibrationRequestError,
    CalibrationResult,
    CalibrationSpec,
    ArtifactFormatError,
    calibrate,
    load_adapter,
    model_from_dict,
    model_to_dict,
    read_base_model,
    write_base_model,
)
from .fixtures import small_model
from .identity import model_identity


def _load_base(args: argparse.Namespace):
    if getattr(args, "base_model", None):
        return read_base_model(args.base_model)
    fixture = getattr(args, "base_fixture", None)
    if fixture == "small":
        return small_model(getattr(args, "adapter_strength", 0.0))
    raise CalibrationRequestError("either --base-model or --base-fixture small is required")


def _print_json(payload: dict[str, Any], *, stream: Any = sys.stdout) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), file=stream)


def _parse_prompt(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _cmd_export_base(args: argparse.Namespace) -> int:
    model = _load_base(args)
    path = write_base_model(args.output, model, name=args.name or args.base_fixture or "local-base")
    _print_json({"written": str(path), "identity": model_identity(model)})
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    request_data = json.loads(Path(args.request).read_text(encoding="utf-8"))
    spec = CalibrationSpec.from_dict(request_data)
    model = _load_base(args)
    if args.adapter_id:
        import dataclasses

        spec = dataclasses.replace(spec, adapter_id=args.adapter_id)
    result: CalibrationResult = calibrate(model, spec)
    payload = result.to_dict()
    artifact_path = None
    if result.publishable and args.output:
        artifact = result.artifact(adapter_id=args.adapter_id or spec.adapter_id, base_name=spec.base_name)
        artifact_path = str(artifact.write(args.output))
        payload["artifact_path"] = artifact_path
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        payload["report_path"] = str(report_path)
    _print_json(payload)
    return 0 if result.publishable else 2


def _cmd_verify_artifact(args: argparse.Namespace) -> int:
    model = _load_base(args)
    adapter = load_adapter(args.artifact, model)
    payload: dict[str, Any] = {
        "valid": True,
        "artifact": args.artifact,
        "adapter_id": adapter.adapter_id,
        "base_identity": adapter.artifact.base_identity,
        "slot_keys": list(adapter.artifact.slot_map().keys()),
        "norm": adapter.artifact.norm,
    }
    prompt = _parse_prompt(args.prompt)
    if prompt is not None:
        logits = adapter.logits(prompt)
        preferred = max(range(len(logits)), key=logits.__getitem__)
        payload["prompt"] = list(prompt)
        payload["logits"] = list(logits)
        payload["preferred_token"] = preferred
        if args.pair:
            left, right = (int(x) for x in args.pair.split(","))
            payload["pair_difference"] = logits[left] - logits[right]
    if getattr(args, "check_conditions", False):
        conditions_valid, condition_checks = adapter.verify_conditions()
        payload["conditions_valid"] = conditions_valid
        payload["condition_checks"] = list(condition_checks)
        if not conditions_valid:
            _print_json(payload, stream=sys.stderr)
            return 4
    _print_json(payload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m prefixpages.calibration", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export-base", help="write a local base model as JSON")
    export.add_argument("--base-model", help="input base model JSON (not needed for fixture)")
    export.add_argument("--base-fixture", choices=("small",), default="small")
    export.add_argument("--adapter-strength", type=float, default=0.0)
    export.add_argument("--name", default="small-base")
    export.add_argument("--output", required=True)
    export.set_defaults(func=_cmd_export_base)

    calibrate = sub.add_parser("calibrate", help="calibrate fixed-key slots and publish an artifact")
    calibrate.add_argument("--request", required=True, help="calibration request JSON")
    calibrate.add_argument("--base-model", help="local base model JSON")
    calibrate.add_argument("--base-fixture", choices=("small",), help="use built-in fixture base")
    calibrate.add_argument("--adapter-strength", type=float, default=0.0)
    calibrate.add_argument("--output", help="adapter artifact JSON to write when publishable")
    calibrate.add_argument("--report", help="write full calibration report JSON")
    calibrate.add_argument("--adapter-id", help="override artifact adapter ID")
    calibrate.set_defaults(func=_cmd_calibrate)

    verify = sub.add_parser("verify-artifact", help="load artifact with local base and run a prompt")
    verify.add_argument("--artifact", required=True)
    verify.add_argument("--base-model", help="local base model JSON")
    verify.add_argument("--base-fixture", choices=("small",), help="use built-in fixture base")
    verify.add_argument("--adapter-strength", type=float, default=0.0)
    verify.add_argument("--prompt", help="comma-separated ordinary token IDs")
    verify.add_argument("--pair", help="optional comma-separated token pair")
    verify.add_argument("--check-conditions", action="store_true",
                        help="re-evaluate all condition observations stored in the artifact")
    verify.set_defaults(func=_cmd_verify_artifact)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (BaseIdentityMismatch, ArtifactFormatError, CalibrationRequestError, FileNotFoundError, json.JSONDecodeError) as exc:
        _print_json({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, stream=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
