"""Target-temperature sampling and exact speculative-verification kernels.

The decode scheduler uses the kernels in this module so that the published
token stream (together with its stopping position) has exactly the same joint
law as autoregressive sampling from the target distribution conditioned on
the already published prefix::

    p(v | c) = softmax(target_logits(c) / temperature).

The verification implements the standard accept/reject speculative kernel.
For a draft proposal ``d`` carrying draft mass ``q(d)`` and target mass
``p(d)`` the proposal is accepted with probability

    alpha = min(1, p(d) / q(d))

and, on rejection, the correction token is drawn from the residual
distribution

    r(v) = max(0, p(v) - q(v)) / sum_u max(0, p(u) - q(u)).

When the draft chain is produced by greedy decoding the draft law is the
point mass ``q = delta_d``.  The same formulas then reduce to accepting the
greedy draft token with probability ``p(d)`` and otherwise sampling the
target distribution with ``d`` removed and renormalised; the marginal at
every generated position is exactly ``p``.  Zero draft probabilities are
handled explicitly (no division by zero on unsupported tokens).

Randomness for a request is derived from ``(seed, absolute_generated_step,
lane)`` through a deterministic splitmix64 stream.  Because the draw at step
``k`` depends only on the absolute output position, re-chunking verifications
with different tick budgets, interleaving requests or pausing/resuming never
changes the per-request token stream: replay is token-by-token deterministic.
"""

from dataclasses import dataclass
from math import fsum, isfinite

from .softmax import weights

MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB

# Draw lanes within one absolute generated step.
LANE_ACCEPT = 0
LANE_CORRECTION = 1
LANE_DRAFT = 2


def validate_temperature(temperature):
    """Normalise and validate a sampling temperature.

    ``None`` means greedy (the legacy deterministic path).  A positive finite
    number enables temperature sampling; ``temperature == 0`` is rejected here
    because greedy decoding is selected by omitting ``temperature``.
    """
    if temperature is None:
        return None
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError('temperature must be a positive number or None')
    value = float(temperature)
    if not isfinite(value) or value <= 0.0:
        raise ValueError('temperature must be a finite positive number')
    return value


def greedy_token(logits):
    """First argmax (stable tie break, matching ``max`` over range)."""
    return max(range(len(logits)), key=logits.__getitem__)


def temperature_distribution(logits, temperature=1.0):
    """Return ``softmax(logits / temperature)`` as a tuple of floats."""
    temperature = validate_temperature(temperature)
    if temperature is None:
        probabilities = [0.0] * len(logits)
        probabilities[greedy_token(logits)] = 1.0
        return tuple(probabilities)
    scaled = tuple(float(score) / temperature for score in logits)
    return weights(scaled)


def acceptance_probability(target, draft, token):
    """Acceptance ratio ``min(1, p(token) / q(token))`` with q == 0 safe."""
    p_token = target[token]
    q_token = draft[token]
    if q_token > 0.0:
        ratio = p_token / q_token
        return 1.0 if ratio >= 1.0 else ratio
    # The draft assigns no mass to this proposal: speculative sampling
    # accepts it outright when the target supports it.  If both masses are
    # zero the proposal cannot occur under the draft law; the branch is
    # unreachable for a well-formed proposal chain.
    return 1.0 if p_token > 0.0 else 0.0


def residual_distribution(target, draft):
    """Normalised ``max(0, p - q)`` correction distribution.

    Returns ``(probabilities, mass)`` where ``mass`` is the residual
    denominator.  When the residual mass vanishes the kernel cannot reach a
    rejection in exact arithmetic; the returned fallback is the target
    distribution itself so callers always receive a valid categorical.
    """
    residual = tuple(max(0.0, float(p) - float(q))
                     for p, q in zip(target, draft, strict=True))
    mass = fsum(residual)
    if mass > 0.0:
        return tuple(value / mass for value in residual), mass
    return tuple(target), 0.0


def point_draft_residual(target, draft_token):
    """Residual for the degenerate draft law ``q = delta_d``.

    ``r(d) = 0`` and ``r(v) = p(v) / (1 - p(d))`` for ``v != d``.  The
    denominator is summed over the supported entries to stay accurate when
    the softmax total differs from one by a rounding error.
    """
    denominator = fsum(p for index, p in enumerate(target) if index != draft_token)
    if denominator > 0.0:
        return (tuple(0.0 if index == draft_token else p / denominator
                      for index, p in enumerate(target)), denominator)
    point = [0.0] * len(target)
    point[draft_token] = 1.0
    return tuple(point), 0.0


def splitmix64(value):
    """Deterministic 64-bit mixing function."""
    x = (int(value) + _GOLDEN) & MASK64
    x = ((x ^ (x >> 30)) * _MIX1) & MASK64
    x = ((x ^ (x >> 27)) * _MIX2) & MASK64
    return x ^ (x >> 31)


def seeded_uniform(seed, step, lane=0):
    """Deterministic uniform sample in ``[0, 1)`` for ``(seed, step, lane)``.

    ``step`` is the absolute generated-token position of the decoding step
    and ``lane`` separates the accept/reject draw (0) from the correction
    draw (1).  Using the absolute position makes draws independent of how
    verification blocks are grouped into ticks.
    """
    key = (int(seed) & MASK64)
    key = (key + (int(step) & MASK64) * _GOLDEN) & MASK64
    key = (key + (int(lane) & MASK64) * _MIX1) & MASK64
    value = splitmix64(key)
    return (value >> 11) * (1.0 / (1 << 53))


def categorical_index(probabilities, uniform):
    """Inverse-CDF categorical draw from ``probabilities`` and ``u``."""
    if not 0.0 <= uniform < 1.0:
        raise ValueError('uniform draw must lie in [0, 1)')
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if uniform < cumulative:
            return index
    return len(probabilities) - 1


@dataclass(frozen=True)
class BlockDecision:
    """Published result of one target verification block."""

    tokens: tuple[int, ...]
    accepted: int
    rejected: int
    corrected: bool
    terminal: bool


@dataclass(frozen=True)
class SamplingConfig:
    """Decoding configuration for seeded target-temperature sampling.

    ``temperature`` is the target sampling temperature (must be positive).
    ``seed`` drives the deterministic per-request draw stream.  When
    ``draft_temperature`` is set the draft chain is additionally scored with a
    full softmax draft distribution for the general accept/reject ratio; the
    default ``None`` treats the greedy draft proposal as a point mass.
    """

    temperature: float = 1.0
    seed: int = 0
    draft_temperature: float | None = None

    def __post_init__(self):
        validate_temperature(self.temperature)
        validate_temperature(self.draft_temperature)
        if type(self.seed) is not int:
            raise ValueError('sampling seed must be an integer')


def sample_block(target_probs, draft_tokens, *, seed, step_offset=0,
                 eos=None, draft_probs=None):
    """Run the speculative kernel for one verification block with seeded draws.

    ``target_probs[i]`` is the target distribution at the prefix
    ``base + draft_tokens[:i]``; ``draft_tokens[i]`` is the proposed token at
    slot ``i``.  When ``draft_probs`` is ``None`` the draft law is the point
    mass on each proposed (greedy) token; otherwise ``draft_probs[i]`` is the
    full draft distribution used for the accept ratio and residual.

    The returned ``tokens`` are exactly the legal continuation that may be
    published: the accepted draft prefix followed by at most one residual
    correction.  The unverified draft suffix after a rejection is never
    returned.
    """
    tokens = []
    accepted = 0
    for slot, draft_token in enumerate(draft_tokens):
        target = target_probs[slot]
        step = step_offset + slot
        if draft_probs is None:
            alpha = target[draft_token]
        else:
            alpha = acceptance_probability(target, draft_probs[slot], draft_token)
        accept_draw = seeded_uniform(seed, step, LANE_ACCEPT)
        if accept_draw < alpha:
            tokens.append(draft_token)
            accepted += 1
            if eos is not None and draft_token == eos:
                return BlockDecision(tuple(tokens), accepted, 0, False, True)
            continue
        if draft_probs is None:
            correction, _ = point_draft_residual(target, draft_token)
        else:
            correction, _ = residual_distribution(target, draft_probs[slot])
        correction_draw = seeded_uniform(seed, step, LANE_CORRECTION)
        corrected_token = categorical_index(correction, correction_draw)
        tokens.append(corrected_token)
        return BlockDecision(tuple(tokens), accepted, 1, True,
                              eos is not None and corrected_token == eos)
    terminal = eos is not None and bool(tokens) and tokens[-1] == eos
    return BlockDecision(tuple(tokens), accepted, 0, False, terminal)


def block_outcome_law(target_probs, draft_tokens, *, draft_probs=None):
    """Exact probability law of one block's published token tuple.

    This is the symbolic (draw-free) counterpart of :func:`sample_block`,
    used by exact distribution checks.  It returns a mapping from published
    token tuples to their total probability under the kernel formulas.

    For slot ``i`` reached with all earlier drafts accepted:

    * accepting ``d_i`` continues the block (or finishes it at the last
      slot);
    * rejecting at slot ``i`` publishes ``draft[:i] + (x,)`` with weight
      ``prod(alpha_j) * (1 - alpha_i) * r_i(x)``.

    The all-accepted block outcome is ``draft_tokens`` with weight
    ``prod(alpha_j)``.
    """
    law = {}

    def add(outcome, weight):
        if weight != 0.0:
            law[outcome] = law.get(outcome, 0.0) + weight

    prefix_weight = 1.0
    accepted_prefix = ()
    for slot, draft_token in enumerate(draft_tokens):
        target = target_probs[slot]
        draft = None if draft_probs is None else draft_probs[slot]
        alpha = target[draft_token] if draft is None else \
            acceptance_probability(target, draft, draft_token)
        reject_mass = 1.0 - alpha
        if reject_mass > 0.0:
            if draft is None:
                residual, _ = point_draft_residual(target, draft_token)
            else:
                residual, _ = residual_distribution(target, draft)
            for token, residual_probability in enumerate(residual):
                if residual_probability != 0.0:
                    outcome = accepted_prefix + (token,)
                    add(outcome, prefix_weight * reject_mass * residual_probability)
        prefix_weight *= alpha
        accepted_prefix = accepted_prefix + (draft_token,)
    add(accepted_prefix, prefix_weight)
    return law
