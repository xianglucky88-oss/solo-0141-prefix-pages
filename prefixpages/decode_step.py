from dataclasses import dataclass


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
