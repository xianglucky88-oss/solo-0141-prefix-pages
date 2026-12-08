from dataclasses import dataclass


@dataclass(frozen=True)
class OperationCharge:
    """One billed operation class: key/value projection or target scoring."""

    kind: str
    kv: int = 0
    score: int = 0

    @property
    def units(self) -> int:
        return self.kv + self.score


@dataclass(frozen=True)
class SpanCharge:
    """Actual compute charges for every trace call in a verification span.

    Reused KV pages reduce ``kv``.  Calls made for draft proposals are retained
    even when the proposal is later rejected.
    """

    operations: tuple[OperationCharge, ...] = ()

    @property
    def kv(self) -> int:
        return sum(item.kv for item in self.operations)

    @property
    def score(self) -> int:
        return sum(item.score for item in self.operations)

    @property
    def total(self) -> int:
        return self.kv + self.score


@dataclass(frozen=True)
class DecodeSpan:
    tokens: tuple[int, ...]
    accepted: int
    rejected: int
    resident_hits: int
    cold_calls: int
    charge: SpanCharge | None = None


def _trace_charge(kind, context_length, trace, suffix_length=0):
    # The trace starts with ``context_length`` base tokens.  Complete cached
    # pages account for ``trace.reused_tokens``; every other base token and
    # every teacher-forced suffix token gets a new KV entry.
    kv = context_length - trace.reused_tokens + suffix_length
    return OperationCharge(kind, kv=max(0, kv), score=len(trace.choices))


def verify_span(engine, target, draft, prompt, width, eos):
    """Verify a candidate suffix in one target trace and stop at the first mismatch."""
    if draft is None:
        result = engine.greedy_trace(target, prompt)
        charge = SpanCharge((_trace_charge('target', len(prompt), result),))
        return DecodeSpan(result.choices, 0, 0, result.reused_tokens, int(result.cold), charge)

    proposal = []
    hits = cold = 0
    charges = []
    for _ in range(width):
        draft_context = (*prompt, *proposal)
        result = engine.greedy_trace(draft, draft_context)
        charges.append(_trace_charge('draft', len(draft_context), result))
        hits += result.reused_tokens
        cold += result.cold
        guess = result.choices[0]
        proposal.append(guess)
        if guess == eos:
            break

    target_suffix = proposal[:-1]
    verified = engine.greedy_trace(target, prompt, target_suffix)
    charges.append(_trace_charge('target', len(prompt), verified, len(target_suffix)))
    hits += verified.reused_tokens
    cold += verified.cold
    charge = SpanCharge(tuple(charges))

    for index, (guess, actual) in enumerate(zip(proposal, verified.choices, strict=True)):
        if guess != actual:
            return DecodeSpan(
                (*proposal[:index], actual), index, 1, hits, cold, charge
            )
    return DecodeSpan(tuple(proposal), len(proposal), 0, hits, cold, charge)
