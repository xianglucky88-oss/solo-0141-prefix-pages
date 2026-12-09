"""Offline calibration and deployment of fixed-key continuous prompt slots.

The calibration variables are continuous vectors in the base model width.  Each
condition is evaluated through the existing one-layer attention implementation:
virtual slot K/V entries are placed before the ordinary prompt history, while
ordinary token positions remain the absolute indices used by the base cache.

The public solver is pure standard-library Python.  It uses analytic attention
gradients, multi-start penalty optimization, and exact KKT polishing of active
constraint sets.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from hmac import compare_digest
from pathlib import Path
from typing import Any, Mapping, Sequence

from .attention import attend
from .cold import evaluate
from .identity import model_identity
from .kv import KV
from .linear import dot, project
from .model import Model
from .output import logits
from .positions import positioned
from .scope import Scope
from .projection import encode_token
from .softmax import weights
from .tokens import validate_tokens

ARTIFACT_FORMAT = "prefixpages.continuous-adapter.v1"
MODEL_FORMAT = "prefixpages.model.v1"

MARGIN_KINDS = {"margin", "target_margin", "preference", "lower_bound", "lower"}
PROTECTION_KINDS = {
    "protection",
    "protection_change",
    "change",
    "score_change",
    "delta",
    "upper_bound",
}


class ContinuousAdapterError(ValueError):
    """Base class for continuous adapter requests and deployment failures."""


class CalibrationRequestError(ContinuousAdapterError):
    """The calibration request is malformed or inconsistent with the base."""


class NotPublishableError(ContinuousAdapterError):
    """A calibration result cannot be published because constraints/budget fail."""

    def __init__(self, report: "CalibrationResult"):
        self.report = report
        super().__init__(report.reason or report.status)


class BaseIdentityMismatch(ContinuousAdapterError):
    """The local base weights/shape do not match the artifact fingerprint."""


class ArtifactFormatError(ContinuousAdapterError):
    """An adapter artifact is missing fields or has an unsupported format."""


# ---------------------------------------------------------------------------
# Request and artifact data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotSpec:
    key: str
    initial: tuple[float, ...] | None = None


@dataclass(frozen=True)
class CalibrationCondition:
    prompt: tuple[int, ...]
    pair: tuple[int, int]
    kind: str
    bound: float
    label: str | None = None

    def __post_init__(self) -> None:
        if not self.prompt or any(type(token) is not int for token in self.prompt):
            raise CalibrationRequestError("condition prompt must be a nonempty integer tuple")
        if len(self.pair) != 2 or any(type(token) is not int for token in self.pair):
            raise CalibrationRequestError("condition pair must contain two integer token IDs")
        if self.kind not in {"margin", "protection"}:
            raise CalibrationRequestError(f"unknown condition kind: {self.kind!r}")
        if not math.isfinite(self.bound):
            raise CalibrationRequestError("condition bound must be finite")


@dataclass(frozen=True)
class CalibrationSpec:
    slots: tuple[SlotSpec, ...]
    conditions: tuple[CalibrationCondition, ...]
    norm_budget: float | None = None
    encoding: str = "raw"
    slot_position_start: int = 0
    adapter_id: str | None = None
    base_name: str | None = None
    random_starts: int = 24
    max_kkt_solves: int = 320
    solver_tolerance: float = 1e-11

    def __post_init__(self) -> None:
        if not self.slots:
            raise CalibrationRequestError("at least one fixed-key virtual slot is required")
        keys = [slot.key for slot in self.slots]
        if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
            raise CalibrationRequestError("slot keys must be nonempty and unique")
        if not self.conditions:
            raise CalibrationRequestError("at least one calibration condition is required")
        if self.encoding not in {"raw", "positioned"}:
            raise CalibrationRequestError("encoding must be 'raw' or 'positioned'")
        if type(self.slot_position_start) is not int:
            raise CalibrationRequestError("slot_position_start must be an integer")
        if self.norm_budget is not None and (
            not isinstance(self.norm_budget, (int, float))
            or isinstance(self.norm_budget, bool)
            or not math.isfinite(self.norm_budget)
            or self.norm_budget < 0
        ):
            raise CalibrationRequestError("norm_budget must be a nonnegative finite number")
        if type(self.random_starts) is not int or self.random_starts < 0:
            raise CalibrationRequestError("random_starts must be a nonnegative integer")
        if type(self.max_kkt_solves) is not int or self.max_kkt_solves < 1:
            raise CalibrationRequestError("max_kkt_solves must be a positive integer")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationSpec":
        if not isinstance(data, Mapping):
            raise CalibrationRequestError("calibration request must be a JSON object")

        raw_slots = data.get("slots", data.get("virtual_slots", data.get("slot_keys")))
        if raw_slots is None:
            raise CalibrationRequestError("request must contain 'slots'")
        slots = _normalize_slots(raw_slots)

        raw_conditions = data.get("conditions", data.get("calibration_conditions", data.get("constraints")))
        if raw_conditions is None:
            raise CalibrationRequestError("request must contain 'conditions'")
        if not isinstance(raw_conditions, Sequence) or isinstance(raw_conditions, (str, bytes)):
            raise CalibrationRequestError("conditions must be a list")
        conditions = tuple(_condition_from_dict(item) for item in raw_conditions)

        budget = _first_number(
            data,
            ("norm_budget", "budget", "max_norm", "maximum_norm", "total_norm_budget", "max_total_norm"),
            allow_none=True,
        )
        encoding = str(data.get("encoding", data.get("slot_encoding", "raw")))
        position_start = data.get("slot_position_start", data.get("position_start", 0))
        if isinstance(position_start, bool) or not isinstance(position_start, int):
            raise CalibrationRequestError("slot_position_start must be an integer")
        random_starts = int(data.get("random_starts", 24))
        max_kkt = int(data.get("max_kkt_solves", 320))
        tolerance = float(data.get("solver_tolerance", 1e-11))
        return cls(
            slots=slots,
            conditions=conditions,
            norm_budget=budget,
            encoding=encoding,
            slot_position_start=position_start,
            adapter_id=data.get("adapter_id", data.get("id")),
            base_name=data.get("base_name", data.get("base", {}).get("name") if isinstance(data.get("base"), Mapping) else None),
            random_starts=random_starts,
            max_kkt_solves=max_kkt,
            solver_tolerance=tolerance,
        )

    @classmethod
    def from_parts(
        cls,
        slots: Sequence[str | Mapping[str, Any] | SlotSpec],
        conditions: Sequence[CalibrationCondition | Mapping[str, Any]],
        *,
        norm_budget: float | None = None,
        encoding: str = "raw",
        adapter_id: str | None = None,
        base_name: str | None = None,
        **options: Any,
    ) -> "CalibrationSpec":
        normalized_slots = tuple(
            item if isinstance(item, SlotSpec) else _normalize_slot(item) for item in slots
        )
        normalized_conditions = tuple(
            item if isinstance(item, CalibrationCondition) else _condition_from_dict(item)
            for item in conditions
        )
        return cls(
            slots=normalized_slots,
            conditions=normalized_conditions,
            norm_budget=norm_budget,
            encoding=encoding,
            adapter_id=adapter_id,
            base_name=base_name,
            **options,
        )


@dataclass(frozen=True)
class AdapterArtifact:
    format: str
    adapter_id: str
    base_identity: str
    base_name: str | None
    vocabulary_size: int
    width: int
    encoding: str
    slot_position_start: int
    slots: tuple[tuple[str, tuple[float, ...]], ...]
    norm: float
    minimum_norm: float | None
    norm_budget: float | None
    conditions: tuple[dict[str, Any], ...]
    calibration: dict[str, Any] = field(default_factory=dict)

    def slot_map(self) -> dict[str, tuple[float, ...]]:
        return {key: value for key, value in self.slots}

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "adapter_id": self.adapter_id,
            "base": {
                "name": self.base_name,
                "identity": self.base_identity,
                "vocabulary_size": self.vocabulary_size,
                "width": self.width,
                "parameter_shape": {
                    "embeddings": [self.vocabulary_size, self.width],
                    "query": [self.width, self.width],
                    "key": [self.width, self.width],
                    "value": [self.width, self.width],
                },
            },
            "encoding": self.encoding,
            "slot_position_start": self.slot_position_start,
            "slot_order": [key for key, _ in self.slots],
            "slots": {key: list(value) for key, value in self.slots},
            "norm": self.norm,
            "minimum_norm": self.minimum_norm,
            "norm_budget": self.norm_budget,
            "conditions": list(self.conditions),
            "calibration": self.calibration,
        }

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdapterArtifact":
        if not isinstance(data, Mapping):
            raise ArtifactFormatError("artifact must be a JSON object")
        if data.get("format") != ARTIFACT_FORMAT:
            raise ArtifactFormatError(f"unsupported artifact format: {data.get('format')!r}")
        base = data.get("base")
        if not isinstance(base, Mapping) or not isinstance(base.get("identity"), str):
            raise ArtifactFormatError("artifact is missing base.identity")
        raw_slots = data.get("slots")
        if not isinstance(raw_slots, Mapping) or not raw_slots:
            raise ArtifactFormatError("artifact must contain a nonempty slots object")
        order = data.get("slot_order")
        if order is None:
            order = tuple(raw_slots.keys())
        if not isinstance(order, Sequence) or isinstance(order, (str, bytes)):
            raise ArtifactFormatError("artifact slot_order must be a list")
        slots: list[tuple[str, tuple[float, ...]]] = []
        width = int(base.get("width", -1))
        for key in order:
            if key not in raw_slots:
                raise ArtifactFormatError(f"slot {key!r} missing from slots")
            value = raw_slots[key]
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
                raise ArtifactFormatError(f"slot {key!r} value must be a vector")
            vector = tuple(float(x) for x in value)
            if any(not math.isfinite(x) for x in vector):
                raise ArtifactFormatError(f"slot {key!r} contains a non-finite value")
            if width > 0 and len(vector) != width:
                raise ArtifactFormatError(f"slot {key!r} has width {len(vector)}, expected {width}")
            slots.append((str(key), vector))
        conditions = data.get("conditions", ())
        if not isinstance(conditions, Sequence) or isinstance(conditions, (str, bytes)):
            raise ArtifactFormatError("artifact conditions must be a list")
        calibration = data.get("calibration", {})
        if not isinstance(calibration, Mapping):
            raise ArtifactFormatError("artifact calibration must be an object")
        return cls(
            format=str(data["format"]),
            adapter_id=str(data.get("adapter_id") or "continuous-adapter"),
            base_identity=base["identity"],
            base_name=base.get("name"),
            vocabulary_size=int(base.get("vocabulary_size", 0)),
            width=width,
            encoding=str(data.get("encoding", "raw")),
            slot_position_start=int(data.get("slot_position_start", 0)),
            slots=tuple(slots),
            norm=float(data.get("norm", 0.0)),
            minimum_norm=_optional_float(data.get("minimum_norm")),
            norm_budget=_optional_float(data.get("norm_budget")),
            conditions=tuple(dict(item) for item in conditions),
            calibration=dict(calibration),
        )


@dataclass(frozen=True)
class CalibrationResult:
    publishable: bool
    status: str
    reason: str | None
    slots: tuple[tuple[str, tuple[float, ...]], ...]
    norm: float
    minimum_norm: float | None
    norm_budget: float | None
    base_identity: str
    condition_observations: tuple[dict[str, Any], ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def slot_map(self) -> dict[str, tuple[float, ...]]:
        return {key: value for key, value in self.slots}

    def to_dict(self) -> dict[str, Any]:
        return {
            "publishable": self.publishable,
            "status": self.status,
            "reason": self.reason,
            "norm": self.norm,
            "minimum_norm": self.minimum_norm,
            "norm_budget": self.norm_budget,
            "base_identity": self.base_identity,
            "slots": {key: list(value) for key, value in self.slots},
            "conditions": list(self.condition_observations),
            "diagnostics": self.diagnostics,
        }

    def artifact(self, adapter_id: str | None = None, base_name: str | None = None) -> AdapterArtifact:
        if not self.publishable:
            raise NotPublishableError(self)
        return AdapterArtifact(
            format=ARTIFACT_FORMAT,
            adapter_id=adapter_id or self.diagnostics.get("adapter_id", "continuous-adapter"),
            base_identity=self.base_identity,
            base_name=base_name if base_name is not None else self.diagnostics.get("base_name"),
            vocabulary_size=int(self.diagnostics.get("vocabulary_size", 0)),
            width=int(self.diagnostics.get("width", 0)),
            encoding=str(self.diagnostics.get("encoding", "raw")),
            slot_position_start=int(self.diagnostics.get("slot_position_start", 0)),
            slots=self.slots,
            norm=self.norm,
            minimum_norm=self.minimum_norm,
            norm_budget=self.norm_budget,
            conditions=self.condition_observations,
            calibration={
                "objective": "minimum_total_euclidean_norm",
                "solver": self.diagnostics.get("solver", "analytic-kkt-multistart"),
                "iterations": self.diagnostics.get("iterations"),
                "kkt_candidates": self.diagnostics.get("kkt_candidates"),
                "verification_tolerance": self.diagnostics.get("verification_tolerance"),
            },
        )

    def write_artifact(self, path: str | Path, *, adapter_id: str | None = None) -> Path:
        return self.artifact(adapter_id=adapter_id).write(path)

    def raise_if_not_publishable(self) -> None:
        if not self.publishable:
            raise NotPublishableError(self)


# ---------------------------------------------------------------------------
# Request normalization
# ---------------------------------------------------------------------------


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ArtifactFormatError(f"expected finite number or null, got {value!r}")
    return float(value)


def _first_number(data: Mapping[str, Any], keys: Sequence[str], *, allow_none: bool = False) -> float | None:
    for key in keys:
        if key in data and data[key] is not None:
            value = data[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise CalibrationRequestError(f"{key} must be a finite number")
            return float(value)
    if allow_none:
        return None
    raise CalibrationRequestError(f"one of {keys} is required")


def _normalize_slot(item: Any) -> SlotSpec:
    if isinstance(item, SlotSpec):
        return item
    if isinstance(item, str):
        if not item:
            raise CalibrationRequestError("slot key must be nonempty")
        return SlotSpec(key=item)
    if isinstance(item, Mapping):
        key = item.get("key", item.get("name", item.get("id")))
        if not isinstance(key, str) or not key:
            raise CalibrationRequestError("each slot object requires a nonempty string 'key'")
        initial = item.get("initial", item.get("value", item.get("vector", item.get("values"))))
        if initial is None:
            return SlotSpec(key=key)
        if isinstance(initial, (str, bytes)) or not isinstance(initial, Sequence):
            raise CalibrationRequestError(f"slot {key!r} initial value must be a vector")
        vector = tuple(float(x) for x in initial)
        if any(not math.isfinite(x) for x in vector):
            raise CalibrationRequestError(f"slot {key!r} initial value contains non-finite numbers")
        return SlotSpec(key=key, initial=vector)
    raise CalibrationRequestError("slots must be string keys or objects with a key")


def _normalize_slots(raw: Any) -> tuple[SlotSpec, ...]:
    if isinstance(raw, Mapping):
        return tuple(
            SlotSpec(key=str(key), initial=_as_optional_vector(value))
            for key, value in raw.items()
        )
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(_normalize_slot(item) for item in raw)
    raise CalibrationRequestError("slots must be a mapping or list")


def _as_optional_vector(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise CalibrationRequestError("slot values must be vectors")
    vector = tuple(float(x) for x in value)
    if any(not math.isfinite(x) for x in vector):
        raise CalibrationRequestError("slot values contain non-finite numbers")
    return vector


def _token_sequence(value: Any, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise CalibrationRequestError(f"{name} must be a sequence of token IDs")
    result = tuple(value)
    if not result or any(type(token) is not int for token in result):
        raise CalibrationRequestError(f"{name} must be a nonempty sequence of integer token IDs")
    return result


def _pair_from_dict(data: Mapping[str, Any]) -> tuple[int, int]:
    pair = None
    for key in ("pair", "token_pair", "tokens_pair", "last_pair", "target_pair", "preferred_pair"):
        if key in data and data[key] is not None:
            pair = data[key]
            break
    if pair is not None:
        if isinstance(pair, Mapping):
            left = pair.get("preferred", pair.get("target", pair.get("positive", pair.get("a"))))
            right = pair.get("competitor", pair.get("rejected", pair.get("negative", pair.get("b"))))
            pair = (left, right)
        return _token_sequence(pair, "token pair")[:2] if len(pair) == 2 else (_token_sequence(pair, "token pair")[0], _token_sequence(pair, "token pair")[1])
    left = data.get("target_token", data.get("preferred_token", data.get("positive", data.get("target"))))
    right = data.get(
        "competitor_token",
        data.get("rejected_token", data.get("other_token", data.get("negative", data.get("competitor")))),
    )
    if left is None or right is None:
        raise CalibrationRequestError("condition must specify a token pair or target/competitor tokens")
    return (int(left), int(right))


def _condition_from_dict(data: Any) -> CalibrationCondition:
    if isinstance(data, CalibrationCondition):
        return data
    if not isinstance(data, Mapping):
        raise CalibrationRequestError("each condition must be an object")
    prompt_value = None
    for key in ("prompt", "tokens", "context", "input", "prompt_tokens"):
        if key in data and data[key] is not None:
            prompt_value = data[key]
            break
    if prompt_value is None:
        raise CalibrationRequestError("condition must contain a 'prompt'")
    prompt = _token_sequence(prompt_value, "prompt")
    pair = _pair_from_dict(data)

    lower = None
    for key in (
        "lower_bound",
        "min_margin",
        "minimum_margin",
        "target_margin",
        "margin",
        "required_margin",
        "score_gap_lower",
        "minimum_difference",
        "min_score_difference",
    ):
        if key in data and data[key] is not None:
            lower = float(data[key])
            break
    upper = None
    for key in (
        "upper_bound",
        "max_change",
        "maximum_change",
        "change_limit",
        "max_delta",
        "protection_bound",
        "score_change_upper",
        "max_abs_change",
        "maximum_abs_change",
        "change_tolerance",
    ):
        if key in data and data[key] is not None:
            upper = float(data[key])
            break

    kind_value = str(data.get("kind", data.get("type", data.get("constraint_kind", "")))).strip().lower()
    if kind_value in MARGIN_KINDS:
        kind = "margin"
    elif kind_value in PROTECTION_KINDS:
        kind = "protection"
    elif lower is not None and upper is None:
        kind = "margin"
    elif upper is not None and lower is None:
        kind = "protection"
    elif lower is not None and upper is not None:
        raise CalibrationRequestError(
            "a condition must be either a target margin (lower bound) or a protection change (upper bound)"
        )
    else:
        raise CalibrationRequestError("condition must provide a lower margin or upper change bound")

    bound = lower if kind == "margin" else upper
    if bound is None or not math.isfinite(bound):
        raise CalibrationRequestError("condition bound must be finite")
    if kind == "protection" and bound < 0:
        raise CalibrationRequestError("protection change upper bound must be nonnegative")
    label = data.get("label", data.get("name", data.get("id")))
    return CalibrationCondition(
        prompt=prompt,
        pair=pair,
        kind=kind,
        bound=float(bound),
        label=str(label) if label is not None else None,
    )


# ---------------------------------------------------------------------------
# Model serialization and artifact deployment
# ---------------------------------------------------------------------------


def model_to_dict(model: Model, *, name: str | None = None) -> dict[str, Any]:
    return {
        "format": MODEL_FORMAT,
        "name": name,
        "embeddings": [list(row) for row in model.embeddings],
        "query": [list(row) for row in model.query],
        "key": [list(row) for row in model.key],
        "value": [list(row) for row in model.value],
    }


def model_from_dict(data: Mapping[str, Any]) -> Model:
    if not isinstance(data, Mapping) or data.get("format") != MODEL_FORMAT:
        raise ArtifactFormatError(f"unsupported local model format: {data.get('format')!r}")
    try:
        return Model(
            embeddings=tuple(tuple(float(x) for x in row) for row in data["embeddings"]),
            query=tuple(tuple(float(x) for x in row) for row in data["query"]),
            key=tuple(tuple(float(x) for x in row) for row in data["key"]),
            value=tuple(tuple(float(x) for x in row) for row in data["value"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactFormatError(f"invalid local model artifact: {exc}") from exc


def write_base_model(path: str | Path, model: Model, *, name: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model_to_dict(model, name=name), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def read_base_model(path: str | Path) -> Model:
    return model_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def as_model(source: Model | Mapping[str, Any] | str | Path) -> Model:
    """Accept a live Model, model JSON mapping, or model JSON path."""
    if isinstance(source, Model):
        return source
    if isinstance(source, Mapping):
        return model_from_dict(source)
    if isinstance(source, (str, Path)):
        return read_base_model(source)
    raise CalibrationRequestError("a local prefixpages.Model, model mapping, or model path is required")


def read_artifact(source: str | Path | Mapping[str, Any] | AdapterArtifact) -> AdapterArtifact:
    if isinstance(source, AdapterArtifact):
        return source
    if isinstance(source, Mapping):
        return AdapterArtifact.from_dict(source)
    path = Path(source)
    return AdapterArtifact.from_dict(json.loads(path.read_text(encoding="utf-8")))


def build_slot_entries(
    model: Model,
    slots: Sequence[tuple[str, Sequence[float]]],
    *,
    encoding: str = "raw",
    slot_position_start: int = 0,
) -> tuple[KV, ...]:
    """Build immutable K/V entries for calibrated continuous slot vectors."""
    entries: list[KV] = []
    for index, (_, value) in enumerate(slots):
        vector = tuple(float(x) for x in value)
        if len(vector) != model.width:
            raise CalibrationRequestError("slot vector width does not match model width")
        if encoding == "raw":
            embedded = vector
        elif encoding == "positioned":
            embedded = positioned(vector, slot_position_start + index)
        else:
            raise CalibrationRequestError(f"unsupported slot encoding {encoding!r}")
        entries.append(KV(project(model.key, embedded), project(model.value, embedded)))
    return tuple(entries)


def adapted_logits(
    model: Model,
    slot_entries: Sequence[KV],
    prompt: Sequence[int],
) -> tuple[float, ...]:
    """Reference adapted forward pass: slots and ordinary tokens in one attention."""
    tokens = validate_tokens(tuple(prompt), len(model.embeddings))
    ordinary: list[KV] = []
    query = None
    for index, token in enumerate(tokens):
        query, entry = encode_token(model, token, index)
        ordinary.append(entry)
    history = (*slot_entries, *ordinary)
    if query is None:  # pragma: no cover - validate_tokens rejects empty input
        raise ValueError("prompt must not be empty")
    return tuple(logits(model, attend(query, history)))


def adapted_step_logits(
    model: Model,
    slot_entries: Sequence[KV],
    prompt: Sequence[int],
) -> tuple[tuple[float, ...], ...]:
    tokens = validate_tokens(tuple(prompt), len(model.embeddings))
    return tuple(adapted_logits(model, slot_entries, tokens[:index]) for index in range(1, len(tokens) + 1))


def pair_difference(logits: Sequence[float], pair: tuple[int, int]) -> float:
    left, right = pair
    return float(logits[left] - logits[right])


class DeployedAdapter:
    """Artifact bound to the exact local base weights that calibrated it."""

    def __init__(self, artifact: AdapterArtifact, model: Model, *, verify_identity: bool = True):
        if not isinstance(artifact, AdapterArtifact):
            raise ArtifactFormatError("DeployedAdapter requires an AdapterArtifact")
        if not isinstance(model, Model):
            raise CalibrationRequestError("deployment requires a prefixpages.Model base")
        expected = model_identity(model)
        if verify_identity and not compare_digest(expected, artifact.base_identity):
            raise BaseIdentityMismatch(
                "artifact base identity does not match the local base; "
                "same name/shape with different weights is rejected"
            )
        if artifact.width != model.width or artifact.vocabulary_size != len(model.embeddings):
            raise BaseIdentityMismatch("artifact base shape does not match the local base")
        self.artifact = artifact
        self.model = model
        self.slot_entries = build_slot_entries(
            model,
            artifact.slots,
            encoding=artifact.encoding,
            slot_position_start=artifact.slot_position_start,
        )

    @property
    def adapter_id(self) -> str:
        return self.artifact.adapter_id

    @property
    def slots(self) -> dict[str, tuple[float, ...]]:
        return self.artifact.slot_map()

    def logits(self, prompt: Sequence[int]) -> tuple[float, ...]:
        return adapted_logits(self.model, self.slot_entries, prompt)

    def step_logits(self, prompt: Sequence[int]) -> tuple[tuple[float, ...], ...]:
        return adapted_step_logits(self.model, self.slot_entries, prompt)

    def score_difference(self, prompt: Sequence[int], pair: tuple[int, int]) -> float:
        return pair_difference(self.logits(prompt), pair)

    def preferred_token(self, prompt: Sequence[int]) -> int:
        values = self.logits(prompt)
        return max(range(len(values)), key=values.__getitem__)

    def verify_conditions(self, *, tolerance: float = 1e-8) -> tuple[bool, tuple[dict[str, Any], ...]]:
        """Re-evaluate the condition observations stored in a published artifact."""
        checks: list[dict[str, Any]] = []
        for observation in self.artifact.conditions:
            prompt = tuple(int(token) for token in observation["prompt"])
            pair = tuple(int(token) for token in observation["pair"])
            adapted = self.score_difference(prompt, pair)
            kind = observation.get("kind")
            if kind == "margin":
                bound = float(observation["lower_bound"])
                actual_slack = adapted - bound
                valid = actual_slack >= -tolerance
                checks.append({"kind": kind, "prompt": list(prompt), "pair": list(pair),
                               "adapted_difference": adapted, "slack": actual_slack, "valid": valid})
            elif kind == "protection":
                base = float(observation["base_difference"])
                bound = float(observation["upper_bound"])
                absolute_change = abs(adapted - base)
                slack = bound - absolute_change
                valid = slack >= -tolerance
                checks.append({"kind": kind, "prompt": list(prompt), "pair": list(pair),
                               "base_difference": base, "adapted_difference": adapted,
                               "absolute_change": absolute_change, "slack": slack, "valid": valid})
        return all(check["valid"] for check in checks), tuple(checks)

    def run(self, engine: Any, scope: Any, prompt: Sequence[int]) -> Any:
        """Run through a PrefixEngine while adding this adapter's slot history."""
        return engine.run(scope, tuple(prompt), prefix_history=self.slot_entries)

    def cold(self, prompt: Sequence[int]) -> tuple[float, ...]:
        return self.logits(prompt)


# Convenience aliases.
PromptAdapter = DeployedAdapter


def load_adapter(
    source: str | Path | Mapping[str, Any] | AdapterArtifact,
    model: Model | Mapping[str, Any] | str | Path,
) -> DeployedAdapter:
    return DeployedAdapter(read_artifact(source), as_model(model))


class AdaptedRuntime:
    """Bind a deployed adapter to a PrefixEngine scope for cache-backed runs."""

    def __init__(
        self,
        engine: Any,
        adapter: DeployedAdapter,
        scope: Scope | str | None = None,
    ):
        if not isinstance(adapter, DeployedAdapter):
            raise CalibrationRequestError("AdaptedRuntime requires a loaded DeployedAdapter")
        self.engine = engine
        self.adapter = adapter
        if scope is None:
            scope = Scope(
                f"continuous:{adapter.adapter_id}",
                adapter.artifact.base_identity[:16],
            )
        elif isinstance(scope, str):
            scope = Scope(scope, "continuous")
        if not isinstance(scope, Scope):
            raise CalibrationRequestError("scope must be a Scope or nonempty string")
        self.scope = scope
        engine.register_adapter(scope, adapter)

    def run(self, prompt: Sequence[int]) -> Any:
        return self.engine.run(self.scope, tuple(prompt))

    def cold(self, prompt: Sequence[int]) -> tuple[float, ...]:
        return self.engine.cold(self.scope, tuple(prompt))

    def logits(self, prompt: Sequence[int]) -> tuple[float, ...]:
        return self.adapter.logits(prompt)

    def step_logits(self, prompt: Sequence[int]) -> tuple[tuple[float, ...], ...]:
        return self.adapter.step_logits(prompt)

    def score_difference(self, prompt: Sequence[int], pair: tuple[int, int]) -> float:
        return self.adapter.score_difference(prompt, pair)


# ---------------------------------------------------------------------------
# Differentiable calibration problem
# ---------------------------------------------------------------------------


def euclidean_norm(values: Sequence[float]) -> float:
    return math.sqrt(math.fsum(float(x) * float(x) for x in values))


def _solve_dense(matrix: Sequence[Sequence[float]], rhs: Sequence[float], *, ridge: float = 0.0) -> list[float]:
    n = len(rhs)
    if n == 0:
        return []
    a = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(n)]
    if ridge:
        for i in range(n):
            a[i][i] += ridge
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-15:
            raise ArithmeticError("singular calibration linear system")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        pivot_value = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= pivot_value
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                a[row][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


class PairScore:
    """Exact pair score and analytic derivatives for one calibration prompt."""

    def __init__(
        self,
        model: Model,
        prompt: Sequence[int],
        pair: tuple[int, int],
        slot_count: int,
        encoding: str,
        position_start: int,
    ) -> None:
        self.model = model
        self.prompt = tuple(prompt)
        self.pair = pair
        self.slot_count = slot_count
        self.width = model.width
        self.encoding = encoding
        self.position_start = position_start
        self.dimension = slot_count * model.width

        tokens = validate_tokens(self.prompt, len(model.embeddings))
        if pair[0] >= len(model.embeddings) or pair[1] >= len(model.embeddings):
            raise CalibrationRequestError("condition token pair is outside the vocabulary")

        self.base_difference = pair_difference(evaluate(model, tokens), pair)
        embedding = model.embeddings
        query_matrix = model.query
        key_matrix = model.key
        value_matrix = model.value
        a_token, b_token = pair
        self.w = [embedding[a_token][j] - embedding[b_token][j] for j in range(model.width)]

        ordinary: list[KV] = []
        query = None
        for index, token in enumerate(tokens):
            query, entry = encode_token(model, token, index)
            ordinary.append(entry)
        assert query is not None
        self.query = query
        scale = math.sqrt(model.width)
        self.ordinary_scores = [dot(query, entry.key) / scale for entry in ordinary]
        self.ordinary_heights = [dot(self.w, entry.value) for entry in ordinary]

        self.slot_a: list[list[float]] = []
        self.slot_r: list[list[float]] = []
        self.slot_u0: list[float] = []
        self.slot_h0: list[float] = []
        for k in range(slot_count):
            a = [
                math.fsum(key_matrix[row][j] * query[row] for row in range(model.width)) / scale
                for j in range(model.width)
            ]
            r = [
                math.fsum(value_matrix[row][j] * self.w[row] for row in range(model.width))
                for j in range(model.width)
            ]
            if encoding == "raw":
                bias = (0.0,) * model.width
            else:
                bias = positioned((0.0,) * model.width, position_start + k)
            self.slot_a.append(a)
            self.slot_r.append(r)
            self.slot_u0.append(dot(a, bias))
            self.slot_h0.append(dot(r, bias))

    def _blocks(self, z: Sequence[float]) -> list[list[float]]:
        if len(z) != self.dimension:
            raise CalibrationRequestError("calibration vector has incorrect dimension")
        w = self.width
        return [list(z[k * w:(k + 1) * w]) for k in range(self.slot_count)]

    def evaluate(
        self, z: Sequence[float], *, hessian: bool = False
    ) -> tuple[float, list[float], list[list[float]] | None]:
        blocks = self._blocks(z)
        scores: list[float] = []
        heights: list[float] = []
        slot_h: list[float] = []
        for k, x in enumerate(blocks):
            h_k = self.slot_h0[k] + dot(self.slot_r[k], x)
            u_k = self.slot_u0[k] + dot(self.slot_a[k], x)
            slot_h.append(h_k)
            heights.append(h_k)
            scores.append(u_k)
        scores.extend(self.ordinary_scores)
        heights.extend(self.ordinary_heights)

        probabilities = weights(scores)
        d_value = math.fsum(
            probabilities[index] * heights[index] for index in range(len(heights))
        )

        gradient = [0.0] * self.dimension
        slot_probabilities = probabilities[:self.slot_count]
        gradient_blocks: list[list[float]] = []
        for k in range(self.slot_count):
            p_k = slot_probabilities[k]
            t_k = slot_h[k] - d_value
            block = [
                p_k * t_k * self.slot_a[k][j] + p_k * self.slot_r[k][j]
                for j in range(self.width)
            ]
            gradient_blocks.append(block)
            gradient[k * self.width:(k + 1) * self.width] = block

        hessian_matrix: list[list[float]] | None = None
        if hessian:
            p = self.dimension
            hessian_matrix = [[0.0] * p for _ in range(p)]
            for k in range(self.slot_count):
                for l in range(self.slot_count):
                    delta = 1.0 if k == l else 0.0
                    p_k = slot_probabilities[k]
                    p_l = slot_probabilities[l]
                    dp = [
                        p_k * (delta - p_l) * self.slot_a[l][j]
                        for j in range(self.width)
                    ]
                    d_t = [
                        (delta * self.slot_r[k][j] if k == l else 0.0) - gradient_blocks[l][j]
                        for j in range(self.width)
                    ]
                    p_t_gradient = [
                        (slot_h[k] - d_value) * dp[j] + p_k * d_t[j]
                        for j in range(self.width)
                    ]
                    for i in range(self.width):
                        row = k * self.width + i
                        a_i = self.slot_a[k][i]
                        r_i = self.slot_r[k][i]
                        for j in range(self.width):
                            col = l * self.width + j
                            hessian_matrix[row][col] = (
                                a_i * p_t_gradient[j] + r_i * dp[j]
                            )
        return d_value, gradient, hessian_matrix


@dataclass
class Constraint:
    condition: CalibrationCondition
    score: PairScore
    sign: float
    offset: float
    kind: str
    bound: float
    base_difference: float

    def evaluate(
        self, z: Sequence[float], *, hessian: bool = False
    ) -> tuple[float, list[float], list[list[float]] | None, float]:
        d_value, gradient, hessian = self.score.evaluate(z, hessian=hessian)
        c_value = self.sign * d_value + self.offset
        c_gradient = [self.sign * value for value in gradient]
        c_hessian = None
        if hessian and hessian is not None:
            c_hessian = [[self.sign * value for value in row] for row in hessian]
        return c_value, c_gradient, c_hessian, d_value


@dataclass
class CalibrationProblem:
    model: Model
    spec: CalibrationSpec
    constraints: tuple[Constraint, ...]
    dimension: int

    @property
    def slot_count(self) -> int:
        return len(self.spec.slots)


def build_problem(model: Model, spec: CalibrationSpec) -> CalibrationProblem:
    if not isinstance(model, Model):
        raise CalibrationRequestError("calibration requires a prefixpages.Model")
    width = model.width
    for slot in spec.slots:
        if slot.initial is not None and len(slot.initial) != width:
            raise CalibrationRequestError(f"slot {slot.key!r} initial vector has wrong width")
    constraints: list[Constraint] = []
    for condition in spec.conditions:
        score = PairScore(
            model,
            condition.prompt,
            condition.pair,
            len(spec.slots),
            spec.encoding,
            spec.slot_position_start,
        )
        if condition.kind == "margin":
            constraints.append(
                Constraint(
                    condition=condition,
                    score=score,
                    sign=1.0,
                    offset=-condition.bound,
                    kind="margin",
                    bound=condition.bound,
                    base_difference=score.base_difference,
                )
            )
        else:
            delta0 = score.base_difference
            u = condition.bound
            # U - (D-D0) >= 0  => -D + (U + D0) >= 0
            constraints.append(
                Constraint(
                    condition=condition,
                    score=score,
                    sign=-1.0,
                    offset=u + delta0,
                    kind="protection_upper",
                    bound=u,
                    base_difference=delta0,
                )
            )
            # U + (D-D0) >= 0  => D + (U - D0) >= 0
            constraints.append(
                Constraint(
                    condition=condition,
                    score=score,
                    sign=1.0,
                    offset=u - delta0,
                    kind="protection_lower",
                    bound=u,
                    base_difference=delta0,
                )
            )
    return CalibrationProblem(model, spec, tuple(constraints), len(spec.slots) * width)


def evaluate_constraints(
    problem: CalibrationProblem, z: Sequence[float], *, hessian: bool = False
) -> tuple[list[float], list[list[float]], list[list[list[float]]] | None, list[float]]:
    values: list[float] = []
    gradients: list[list[float]] = []
    hessians: list[list[list[float]]] = [] if hessian else None
    differences: list[float] = []
    for constraint in problem.constraints:
        c, g, h, d = constraint.evaluate(z, hessian=hessian)
        values.append(c)
        gradients.append(g)
        differences.append(d)
        if hessian:
            assert h is not None
            hessians.append(h)
    return values, gradients, hessians, differences


# ---------------------------------------------------------------------------
# Pure-Python optimization
# ---------------------------------------------------------------------------


def _norm(values: Sequence[float]) -> float:
    return euclidean_norm(values)


def bfgs_minimize(
    objective_gradient: Callable[[list[float]], tuple[float, list[float]]],
    x0: Sequence[float],
    *,
    max_iterations: int = 250,
    gradient_tolerance: float = 1e-12,
) -> tuple[list[float], float, int, float]:
    x = [float(value) for value in x0]
    p = len(x)
    f, g = objective_gradient(x)
    inverse_hessian = [[0.0] * p for _ in range(p)]
    for i in range(p):
        inverse_hessian[i][i] = 1.0

    iterations = 0
    for iterations in range(1, max_iterations + 1):
        gradient_norm = _norm(g)
        if gradient_norm <= gradient_tolerance * max(1.0, _norm(x)):
            break
        direction = [-math.fsum(inverse_hessian[i][j] * g[j] for j in range(p)) for i in range(p)]
        directional = dot(g, direction)
        if directional >= 0.0 or not math.isfinite(directional):
            direction = [-value for value in g]
            directional = -gradient_norm * gradient_norm

        alpha = 1.0
        accepted = False
        x_new = x
        f_new = f
        g_new = g
        for _ in range(70):
            candidate = [x[i] + alpha * direction[i] for i in range(p)]
            f_candidate, g_candidate = objective_gradient(candidate)
            if math.isfinite(f_candidate) and f_candidate <= f + 1e-4 * alpha * directional + 1e-18:
                x_new, f_new, g_new = candidate, f_candidate, g_candidate
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

        step = [alpha * direction[i] for i in range(p)]
        y = [g_new[i] - g[i] for i in range(p)]
        sy = dot(step, y)
        if sy > 1e-15:
            rho = 1.0 / sy
            hy = [math.fsum(inverse_hessian[i][j] * y[j] for j in range(p)) for i in range(p)]
            sh = [math.fsum(step[i] * inverse_hessian[i][j] for i in range(p)) for j in range(p)]
            yhs = dot(y, sh)
            for i in range(p):
                for j in range(p):
                    inverse_hessian[i][j] += (
                        -rho * (step[i] * hy[j] + sh[i] * y[j])
                        + rho * rho * yhs * step[i] * step[j]
                        + rho * step[i] * step[j]
                    )
        x, f, g = x_new, f_new, g_new

    return x, f, iterations, _norm(g)


def _penalty_objective(problem: CalibrationProblem, rho: float) -> Callable[[list[float]], tuple[float, list[float]]]:
    def objective(z: list[float]) -> tuple[float, list[float]]:
        values, gradients, _, _ = evaluate_constraints(problem, z)
        f_value = 0.5 * dot(z, z)
        gradient = list(z)
        for c_value, c_gradient in zip(values, gradients, strict=True):
            if c_value < 0.0:
                f_value += rho * c_value * c_value
                coefficient = 2.0 * rho * c_value
                for i in range(len(z)):
                    gradient[i] += coefficient * c_gradient[i]
        return f_value, gradient

    return objective


def penalty_search(problem: CalibrationProblem, start: Sequence[float]) -> list[float]:
    x = [float(value) for value in start]
    for rho in (10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0, 10_000_000.0):
        x, _, _, _ = bfgs_minimize(
            _penalty_objective(problem, rho), x, max_iterations=180, gradient_tolerance=1e-10
        )
        values, _, _, _ = evaluate_constraints(problem, x)
        if min(values) >= -1e-9:
            break
    return x


def _kkt_residual(problem: CalibrationProblem, y: Sequence[float], active: Sequence[int]) -> list[float]:
    p = problem.dimension
    z = list(y[:p])
    lambdas = list(y[p:])
    values, gradients, _, _ = evaluate_constraints(problem, z)
    residual = [z[i] - math.fsum(lambdas[k] * gradients[active[k]][i] for k in range(len(active))) for i in range(p)]
    residual.extend(values[index] for index in active)
    return residual


def kkt_polish(
    problem: CalibrationProblem,
    z0: Sequence[float],
    active: Sequence[int],
    *,
    max_iterations: int = 80,
    tolerance: float = 1e-12,
) -> tuple[list[float], list[float], float, int]:
    active = tuple(active)
    p = problem.dimension
    q = len(active)
    z = [float(value) for value in z0]
    if q == 0:
        return z, [], 0.0, 0

    values, gradients, _, _ = evaluate_constraints(problem, z)
    matrix = [[dot(gradients[active[k]], gradients[active[l]]) for l in range(q)] for k in range(q)]
    rhs = [dot(gradients[active[k]], z) for k in range(q)]
    try:
        lambdas = _solve_dense(matrix, rhs, ridge=1e-12)
    except ArithmeticError:
        lambdas = [0.0] * q

    y = z + lambdas
    residual_norm = float("inf")
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        z = y[:p]
        lambdas = y[p:]
        values, gradients, hessians, _ = evaluate_constraints(problem, z, hessian=True)
        residual = _kkt_residual(problem, y, active)
        residual_norm = _norm(residual)
        active_constraint_error = max(abs(values[index]) for index in active)
        if residual_norm <= tolerance and active_constraint_error <= 1e-11:
            break

        size = p + q
        jacobian = [[0.0] * size for _ in range(size)]
        for i in range(p):
            jacobian[i][i] = 1.0
            for k, index in enumerate(active):
                lam = lambdas[k]
                if lam != 0.0 and hessians is not None:
                    hessian = hessians[index]
                    for j in range(p):
                        jacobian[i][j] -= lam * hessian[i][j]
                jacobian[i][p + k] = -gradients[index][i]
        for k, index in enumerate(active):
            for j in range(p):
                jacobian[p + k][j] = gradients[index][j]

        rhs_step = [-residual[i] for i in range(size)]
        delta = None
        for ridge in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
            try:
                delta = _solve_dense(jacobian, rhs_step, ridge=ridge)
                break
            except ArithmeticError:
                continue
        if delta is None:
            break

        alpha = 1.0
        accepted = False
        for _ in range(60):
            trial = [y[i] + alpha * delta[i] for i in range(size)]
            trial_residual = _kkt_residual(problem, trial, active)
            trial_norm = _norm(trial_residual)
            if trial_norm <= residual_norm * (1.0 - 1e-4 * alpha) + 1e-18:
                y = trial
                residual_norm = trial_norm
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    z = y[:p]
    lambdas = y[p:]
    return z, lambdas, residual_norm, iterations


def _active_set_refine(problem: CalibrationProblem, z0: Sequence[float]) -> tuple[list[float], list[float], tuple[int, ...]] | None:
    z = [float(value) for value in z0]
    active: tuple[int, ...] = ()
    last_lambdas: list[float] = []
    for _outer in range(10):
        values, _, _, _ = evaluate_constraints(problem, z)
        candidate_active = tuple(i for i, c in enumerate(values) if c <= 1e-6 or c < 0.0)
        if not candidate_active:
            candidate_active = active
        if not candidate_active:
            return z, [], ()
        z, lambdas, residual, _ = kkt_polish(problem, z, candidate_active)
        values, _, _, _ = evaluate_constraints(problem, z)
        negative = [k for k, lam in enumerate(lambdas) if lam < -1e-7]
        violated = [i for i, c in enumerate(values) if c < -1e-8 and i not in candidate_active]
        if not negative and not violated and min(values) >= -1e-8:
            return z, lambdas, candidate_active
        if negative:
            bad_index = min(negative, key=lambda k: lambdas[k])
            new_active = tuple(index for k, index in enumerate(candidate_active) if k != bad_index)
            if new_active == candidate_active:
                return z, lambdas, candidate_active
            active = new_active
            last_lambdas = lambdas
            z, _, _ = kkt_polish(problem, z, active)[:3]
            continue
        if violated:
            new_active = tuple(sorted(set(candidate_active) | set(violated)))
            active = new_active
            continue
        break
    values, _, _, _ = evaluate_constraints(problem, z)
    if min(values) >= -1e-8:
        return z, last_lambdas, active
    return None


def _candidate_valid(
    problem: CalibrationProblem,
    z: Sequence[float],
    *,
    constraint_tolerance: float = 1e-9,
    multiplier_tolerance: float = 1e-6,
) -> tuple[bool, dict[str, Any]]:
    if not all(math.isfinite(float(x)) for x in z):
        return False, {}
    values, gradients, hessians, differences = evaluate_constraints(problem, z, hessian=True)
    if min(values) < -constraint_tolerance:
        return False, {"min_constraint": min(values)}
    active = tuple(i for i, c in enumerate(values) if abs(c) <= 1e-7 or c < 0)
    multipliers: list[float] = []
    stationarity = math.inf
    if active:
        _, multipliers, residual, _ = kkt_polish(problem, z, active, max_iterations=30, tolerance=1e-11)
        if any(lam < -multiplier_tolerance for lam in multipliers):
            return False, {"negative_multiplier": min(multipliers) if multipliers else None}
        stationarity = _norm([
            z[i] - math.fsum(multipliers[k] * gradients[active[k]][i] for k in range(len(active)))
            for i in range(problem.dimension)
        ])
    return True, {
        "min_constraint": min(values),
        "active": active,
        "multipliers": multipliers,
        "stationarity": stationarity,
        "differences": differences,
    }


def _initial_starts(problem: CalibrationProblem, spec: CalibrationSpec) -> list[list[float]]:
    p = problem.dimension
    starts: list[list[float]] = [[0.0] * p]
    if any(slot.initial is not None for slot in spec.slots):
        initial_start: list[float] = []
        for slot in spec.slots:
            initial_start.extend(slot.initial if slot.initial is not None else [0.0] * problem.model.width)
        if len(initial_start) == p:
            starts.append(initial_start)

    values, gradients, _, _ = evaluate_constraints(problem, starts[0])
    for c_value, gradient in zip(values, gradients, strict=True):
        if c_value < 1e-6:
            g_norm = _norm(gradient)
            if g_norm > 1e-12:
                estimate = max(0.25, min(20.0, (-c_value) / g_norm))
                for factor in (0.25, 0.5, 1.0, 2.0, 4.0):
                    starts.append([factor * estimate * gradient[i] / g_norm for i in range(p)])
                for radius in (0.2, 0.7, 1.5, 3.0, 7.0, 12.0):
                    starts.append([radius * gradient[i] / g_norm for i in range(p)])

    rng = random.Random(0x5EED1234 ^ (p * 7919 + len(problem.constraints) * 104729))
    for scale in (0.15, 0.4, 1.0, 2.5, 5.0, 10.0):
        count = max(2, spec.random_starts // 6)
        for _ in range(count):
            starts.append([rng.gauss(0.0, scale) for _ in range(p)])
    # Deterministic unit-direction and signed coordinate starts help narrow basins.
    for scale in (0.5, 1.5, 4.0, 9.0):
        starts.append([scale * (1.0 if i % 2 == 0 else -1.0) for i in range(p)])
    return starts


def _search_candidates(problem: CalibrationProblem, spec: CalibrationSpec) -> tuple[list[tuple[float, list[float], dict[str, Any]]], dict[str, Any]]:
    starts = _initial_starts(problem, spec)
    raw_candidates: list[list[float]] = []
    penalty_successes = 0
    for start in starts:
        try:
            candidate = penalty_search(problem, start)
        except (ArithmeticError, OverflowError, ValueError):
            continue
        values, _, _, _ = evaluate_constraints(problem, candidate)
        if all(math.isfinite(x) for x in candidate) and min(values) > -1e-5:
            raw_candidates.append(candidate)
            penalty_successes += 1

    refined: list[list[float]] = []
    for candidate in raw_candidates[: max(12, spec.random_starts)]:
        refined_result = _active_set_refine(problem, candidate)
        if refined_result is not None:
            refined.append(refined_result[0])

    # Always refine the origin when it is close, and add KKT subset candidates.
    origin_refined = _active_set_refine(problem, [0.0] * problem.dimension)
    if origin_refined is not None:
        refined.append(origin_refined[0])

    accepted: list[tuple[float, list[float], dict[str, Any]]] = []
    seen_norm: list[float] = []
    kkt_solves = 0

    def consider(z: Sequence[float]) -> None:
        nonlocal kkt_solves
        if kkt_solves >= spec.max_kkt_solves:
            return
        ok, info = _candidate_valid(problem, z)
        kkt_solves += 1
        if not ok:
            return
        norm = _norm(z)
        # Deduplicate near-identical solutions.
        for existing_norm, existing_z in ((item[0], item[1]) for item in accepted):
            if abs(existing_norm - norm) <= 1e-10 and _norm([z[i] - existing_z[i] for i in range(len(z))]) <= 1e-8:
                return
        accepted.append((norm, list(z), info))

    for z in refined:
        consider(z)

    # Exhaustive/sampled active-set KKT enumeration around the best raw points.
    subset_starts = sorted(raw_candidates or [[0.0] * problem.dimension], key=lambda x: _norm(x))[:6]
    all_indices = tuple(range(len(problem.constraints)))
    enumerate_all = len(problem.constraints) <= 8
    for start in subset_starts:
        values, _, _, _ = evaluate_constraints(problem, start)
        near = tuple(i for i, c in sorted(enumerate(values), key=lambda item: item[1]) if c <= 1e-3)
        if not near:
            near = tuple(sorted(range(len(problem.constraints)), key=lambda i: values[i])[:min(4, len(values))])
        subsets: list[tuple[int, ...]] = []
        if enumerate_all:
            for size in range(1, len(all_indices) + 1):
                subsets.extend(itertools_comb(all_indices, size))
        else:
            near_list = near[:9]
            for size in range(1, min(5, len(near_list)) + 1):
                subsets.extend(itertools_comb(near_list, size))
            # A few single constraints outside the near set.
            for i in all_indices:
                subsets.append((i,))
        for active in subsets:
            if kkt_solves >= spec.max_kkt_solves:
                break
            try:
                z, _lam, _res, _it = kkt_polish(problem, start, active, max_iterations=50, tolerance=1e-11)
            except (ArithmeticError, OverflowError, ValueError):
                continue
            consider(z)

    accepted.sort(key=lambda item: item[0])
    diagnostics = {
        "starts": len(starts),
        "penalty_candidates": len(raw_candidates),
        "refined_candidates": len(refined),
        "accepted_candidates": len(accepted),
        "kkt_evaluations": kkt_solves,
    }
    return accepted, diagnostics


def itertools_comb(sequence: Sequence[int], size: int) -> tuple[tuple[int, ...], ...]:
    from itertools import combinations

    return tuple(combinations(sequence, size))


def _feasibility_search(problem: CalibrationProblem, spec: CalibrationSpec) -> dict[str, Any]:
    """Broad violation minimization used only when no KKT candidate validates."""
    best_z = [0.0] * problem.dimension
    best_violation = math.inf
    rng = random.Random(0xFEEDFACE ^ len(problem.constraints))
    starts = [[0.0] * problem.dimension]
    for scale in (0.5, 2.0, 8.0, 25.0, 80.0):
        for _ in range(12):
            starts.append([rng.gauss(0.0, scale) for _ in range(problem.dimension)])
    for start in starts:
        try:
            z = penalty_search(problem, start)
        except (ArithmeticError, OverflowError, ValueError):
            continue
        values, _, _, _ = evaluate_constraints(problem, z)
        violation = max((-c for c in values), default=0.0)
        if violation < best_violation:
            best_violation = violation
            best_z = z
    values, _, _, _ = evaluate_constraints(problem, best_z)
    return {"best_violation": best_violation, "best_min_constraint": min(values), "best_z": best_z}


# ---------------------------------------------------------------------------
# Calibration entry point
# ---------------------------------------------------------------------------


def _slots_to_values(spec: CalibrationSpec, z: Sequence[float], width: int) -> tuple[tuple[str, tuple[float, ...]], ...]:
    return tuple(
        (slot.key, tuple(float(z[k * width + j]) for j in range(width)))
        for k, slot in enumerate(spec.slots)
    )


def _observation(condition: CalibrationCondition, constraint: Constraint, adapted_difference: float) -> dict[str, Any]:
    base_difference = constraint.base_difference
    if condition.kind == "margin":
        return {
            "label": condition.label,
            "prompt": list(condition.prompt),
            "pair": list(condition.pair),
            "kind": "margin",
            "lower_bound": condition.bound,
            "base_difference": base_difference,
            "adapted_difference": adapted_difference,
            "slack": adapted_difference - condition.bound,
        }
    change = adapted_difference - base_difference
    return {
        "label": condition.label,
        "prompt": list(condition.prompt),
        "pair": list(condition.pair),
        "kind": "protection",
        "upper_bound": condition.bound,
        "base_difference": base_difference,
        "adapted_difference": adapted_difference,
        "score_change": change,
        "absolute_change": abs(change),
        "slack": condition.bound - abs(change),
    }


def _primary_constraint_for(problem: CalibrationProblem, condition: CalibrationCondition) -> Constraint:
    return next(
        constraint
        for constraint in problem.constraints
        if constraint.condition is condition and constraint.kind in {"margin", "protection_upper"}
    )


def _evaluate_observations(
    model: Model,
    spec: CalibrationSpec,
    problem: CalibrationProblem,
    z: Sequence[float],
) -> tuple[tuple[tuple[str, tuple[float, ...]], ...], tuple[KV, ...], tuple[dict[str, Any], ...], list[float]]:
    width = model.width
    slot_values = _slots_to_values(spec, z, width)
    entries = build_slot_entries(
        model,
        slot_values,
        encoding=spec.encoding,
        slot_position_start=spec.slot_position_start,
    )
    observations: list[dict[str, Any]] = []
    differences: list[float] = []
    for condition in spec.conditions:
        values = adapted_logits(model, entries, condition.prompt)
        difference = pair_difference(values, condition.pair)
        differences.append(difference)
        primary = _primary_constraint_for(problem, condition)
        observations.append(_observation(condition, primary, difference))
    return slot_values, entries, tuple(observations), differences


def calibrate(
    model: Model | Mapping[str, Any] | str | Path,
    spec: CalibrationSpec | Mapping[str, Any],
) -> CalibrationResult:
    """Find the minimum-Euclidean-norm slot values satisfying all conditions.

    Returns a :class:`CalibrationResult` even when publication is impossible.
    """
    model = as_model(model)
    if isinstance(spec, Mapping):
        spec = CalibrationSpec.from_dict(spec)
    problem = build_problem(model, spec)
    width = model.width
    base_identity = model_identity(model)

    zero_values = tuple((slot.key, (0.0,) * width) for slot in spec.slots)
    zero_constraints, _, _, zero_differences = evaluate_constraints(problem, [0.0] * problem.dimension)
    zero_feasible = min(zero_constraints) >= -1e-10

    chosen_z: list[float] | None = None
    diagnostics: dict[str, Any] = {"solver": "analytic-kkt-multistart", "adapter_id": spec.adapter_id, "base_name": spec.base_name, "vocabulary_size": len(model.embeddings), "width": width, "encoding": spec.encoding, "slot_position_start": spec.slot_position_start, "verification_tolerance": 1e-9}

    if zero_feasible:
        chosen_z = [0.0] * problem.dimension
        diagnostics["reason_choice"] = "origin_is_feasible"
    else:
        accepted, search_diagnostics = _search_candidates(problem, spec)
        diagnostics.update(search_diagnostics)
        if accepted:
            chosen_norm, chosen_z, _info = accepted[0]
            # A near-zero KKT solution is exactly the origin when origin is feasible.
            if chosen_norm < 1e-10:
                zero_values_check = evaluate_constraints(problem, [0.0] * problem.dimension)
                if min(zero_values_check[0]) >= -1e-9:
                    chosen_z = [0.0] * problem.dimension
                    chosen_norm = 0.0
            diagnostics["minimum_norm"] = _norm(chosen_z)
        else:
            feasibility = _feasibility_search(problem, spec)
            diagnostics["feasibility_search"] = {k: v for k, v in feasibility.items() if k != "best_z"}
            best_violation = float(feasibility["best_violation"])
            candidate_z = [float(x) for x in feasibility["best_z"]]
            if best_violation <= 1e-7:
                diagnostics["solver_warning"] = "near-feasible candidate failed high-precision KKT validation"
            slot_values, _entries, observations, _differences = _evaluate_observations(
                model, spec, problem, candidate_z
            )
            return CalibrationResult(
                publishable=False,
                status="infeasible",
                reason="no feasible slot values found",
                slots=slot_values,
                norm=_norm(candidate_z),
                minimum_norm=None,
                norm_budget=spec.norm_budget,
                base_identity=base_identity,
                condition_observations=observations,
                diagnostics=diagnostics,
            )

    assert chosen_z is not None
    # Final high-precision validation and, if needed, one more KKT polish.
    final_values, final_gradients, final_hessians, final_differences = evaluate_constraints(
        problem, chosen_z, hessian=True
    )
    active = tuple(i for i, c in enumerate(final_values) if abs(c) <= 1e-6 or c < 0)
    if active:
        polished_z, multipliers, kkt_residual, _ = kkt_polish(problem, chosen_z, active, max_iterations=100, tolerance=1e-13)
        polished_values, _, _, polished_differences = evaluate_constraints(problem, polished_z)
        if min(polished_values) >= -1e-10 and _norm(polished_z) <= _norm(chosen_z) + 1e-10:
            chosen_z = polished_z
            final_values = polished_values
            final_differences = polished_differences
            diagnostics["final_kkt_residual"] = kkt_residual
            diagnostics["final_multipliers"] = multipliers

    norm_value = _norm(chosen_z)
    # Independent forward check through the public attention/reference path.
    slot_values, entries, observations, aligned_differences = _evaluate_observations(
        model, spec, problem, chosen_z
    )
    primary_analytic_differences = _aligned_differences(problem, final_differences)
    worst_slack = min(float(obs["slack"]) for obs in observations)
    diagnostics["worst_condition_slack"] = worst_slack
    diagnostics["score_forward_max_difference"] = max(
        abs(aligned - analytic)
        for aligned, analytic in zip(aligned_differences, primary_analytic_differences, strict=True)
    )

    if worst_slack < -1e-8:
        return CalibrationResult(
            publishable=False,
            status="infeasible",
            reason=f"calibrated candidate violates a condition by {-worst_slack:.3g}",
            slots=slot_values,
            norm=norm_value,
            minimum_norm=diagnostics.get("minimum_norm", norm_value),
            norm_budget=spec.norm_budget,
            base_identity=base_identity,
            condition_observations=tuple(observations),
            diagnostics=diagnostics,
        )

    if spec.norm_budget is not None and norm_value > spec.norm_budget + 1e-9:
        return CalibrationResult(
            publishable=False,
            status="over_budget",
            reason=f"minimum total Euclidean norm {norm_value:.12g} exceeds budget {spec.norm_budget:.12g}",
            slots=slot_values,
            norm=norm_value,
            minimum_norm=norm_value,
            norm_budget=spec.norm_budget,
            base_identity=base_identity,
            condition_observations=tuple(observations),
            diagnostics=diagnostics,
        )

    return CalibrationResult(
        publishable=True,
        status="published",
        reason=None,
        slots=slot_values,
        norm=norm_value,
        minimum_norm=norm_value,
        norm_budget=spec.norm_budget,
        base_identity=base_identity,
        condition_observations=tuple(observations),
        diagnostics=diagnostics,
    )


def _primary_constraints(problem: CalibrationProblem) -> tuple[Constraint, ...]:
    return tuple(
        constraint for constraint in problem.constraints
        if constraint.kind in {"margin", "protection_upper"}
    )


def _aligned_differences(problem: CalibrationProblem, constraint_differences: Sequence[float]) -> list[float]:
    # Constraint evaluation order is one per margin and two per protection.
    result: list[float] = []
    cursor = 0
    for constraint in problem.constraints:
        if constraint.kind in {"margin", "protection_upper"}:
            result.append(constraint_differences[cursor])
        cursor += 1
    return result


def calibrate_slots(
    model: Model,
    slots: Sequence[str | Mapping[str, Any] | SlotSpec],
    conditions: Sequence[CalibrationCondition | Mapping[str, Any]],
    *,
    norm_budget: float | None = None,
    encoding: str = "raw",
    adapter_id: str | None = None,
    base_name: str | None = None,
    **options: Any,
) -> CalibrationResult:
    """Convenience API for callers constructing slot keys and conditions directly."""
    spec = CalibrationSpec.from_parts(
        slots,
        conditions,
        norm_budget=norm_budget,
        encoding=encoding,
        adapter_id=adapter_id,
        base_name=base_name,
        **options,
    )
    return calibrate(model, spec)


def calibrate_and_publish(
    model: Model,
    request: CalibrationSpec | Mapping[str, Any],
    artifact_path: str | Path,
    *,
    adapter_id: str | None = None,
) -> CalibrationResult:
    result = calibrate(model, request)
    if result.publishable:
        result.write_artifact(artifact_path, adapter_id=adapter_id)
    return result


# Descriptive aliases for callers using domain vocabulary.
VirtualSlot = SlotSpec
CalibrationRequest = CalibrationSpec
ContinuousPromptAdapter = DeployedAdapter
Adapter = DeployedAdapter
calibrate_adapter = calibrate
calibrate_continuous_prompt = calibrate
publish_adapter = calibrate_and_publish
deploy_adapter = load_adapter
