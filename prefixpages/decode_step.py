from dataclasses import dataclass

from .sampling import (
    LANE_ACCEPT,
    LANE_DRAFT,
    categorical_index,
    sample_block,
    seeded_uniform,
    temperature_distribution,
    validate_temperature,
)


@dataclass(frozen=True)
class DecodeSpan:
    tokens: tuple[int, ...]
    accepted: int
    rejected: int
    resident_hits: int
    cold_calls: int


def verify_span(engine, target, draft, prompt, width, eos):
    """Verify a candidate suffix in one target trace and stop at the first mismatch."""
    if draft is None:
        result = engine.greedy_trace(target, prompt)
        return DecodeSpan(result.choices, 0, 0, result.reused_tokens, int(result.cold))
    proposal = []
    hits = cold = 0
    for _ in range(width):
        result = engine.greedy_trace(draft, (*prompt, *proposal))
        guess = result.choices[0]
        hits += result.reused_tokens
        cold += result.cold
        proposal.append(guess)
        if guess == eos:
            break
    verified = engine.greedy_trace(target, prompt, proposal[:-1])
    hits += verified.reused_tokens
    cold += verified.cold
    for index, (guess, actual) in enumerate(zip(proposal, verified.choices, strict=True)):
        if guess != actual:
            return DecodeSpan((*proposal[:index], actual), index, 1, hits, cold)
    return DecodeSpan(tuple(proposal), len(proposal), 0, hits, cold)


def _trace_stats(trace, hits, cold):
    return hits + trace.reused_tokens, cold + int(trace.cold)


def verify_sampled_span(engine, target, draft, prompt, width, eos, *,
                        temperature, seed, step_offset=0, draft_temperature=None):
    """Temperature-sampled speculative verification with exact target marginals.

    The draft chain remains a deterministic multi-token greedy proposal (the
    same construction as :func:`verify_span`).  Every verification position
    is scored by the target at temperature ``temperature``; the accept/reject
    kernel of :mod:`prefixpages.sampling` admits a prefix of draft tokens and,
    at the first rejection, publishes one residual correction.  The rejected
    draft tail is never included in the returned span.

    Random draws are indexed by the absolute generated step
    (``step_offset + slot``), so grouping the same steps into different
    ``tick`` budgets cannot change the produced tokens for a fixed seed.
    """
    temperature = validate_temperature(temperature)
    draft_temperature = validate_temperature(draft_temperature)
    if seed is None:
        seed = 0

    if draft is None:
        # Pure target autoregressive sampling, several positions per call.
        emitted = []
        hits = cold = 0
        for slot in range(width):
            trace = engine.logits_trace(target, (*prompt, *emitted))
            hits, cold = _trace_stats(trace, hits, cold)
            probabilities = temperature_distribution(trace.logits[0], temperature)
            draw = seeded_uniform(seed, step_offset + slot, LANE_ACCEPT)
            token = categorical_index(probabilities, draw)
            emitted.append(token)
            if eos is not None and token == eos:
                break
        return DecodeSpan(tuple(emitted), 0, 0, hits, cold)

    proposal = []
    hits = cold = 0
    draft_probs = None

    if draft_temperature is None:
        # Deterministic multi-token greedy draft chain; its law is the point
        # mass q = delta_d at every slot.
        for _ in range(width):
            result = engine.greedy_trace(draft, (*prompt, *proposal))
            guess = result.choices[0]
            hits += result.reused_tokens
            cold += int(result.cold)
            proposal.append(guess)
            if guess == eos:
                break
    else:
        # Stochastic multi-token draft: each proposal is drawn from the draft
        # temperature distribution at the current chain tip.  The full q
        # vectors feed the general accept/reject kernel (including q = 0).
        draft_probs = []
        for slot in range(width):
            trace = engine.logits_trace(draft, prompt, tuple(proposal))
            hits, cold = _trace_stats(trace, hits, cold)
            probabilities = temperature_distribution(trace.logits[-1], draft_temperature)
            draft_probs.append(probabilities)
            draw = seeded_uniform(seed, step_offset + slot, LANE_DRAFT)
            guess = categorical_index(probabilities, draw)
            proposal.append(guess)
            if guess == eos:
                break

    verified = engine.logits_trace(target, prompt, proposal[:-1])
    hits, cold = _trace_stats(verified, hits, cold)
    target_probs = tuple(temperature_distribution(vector, temperature)
                         for vector in verified.logits)

    decision = sample_block(target_probs, tuple(proposal), seed=seed,
                            step_offset=step_offset, eos=eos,
                            draft_probs=draft_probs)
    return DecodeSpan(decision.tokens, decision.accepted, int(decision.rejected),
                      hits, cold)
