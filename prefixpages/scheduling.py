from collections import deque
from dataclasses import dataclass
from threading import RLock

from .decode_step import DecodeSpan, verify_sampled_span, verify_span
from .session import DecodeSession


@dataclass(frozen=True)
class DecodeEvent:
    request_id: str
    offset: int
    span: DecodeSpan
    state: str


@dataclass(frozen=True)
class SampleResult:
    """Final outcome of a single seeded sampled decoding request."""

    request_id: str
    tokens: tuple[int, ...]
    state: str
    stopped_by: str | None
    events: tuple[DecodeEvent, ...]


def sample_request(engine, scope, tokens, *, max_new_tokens, temperature=1.0, seed=0,
                   eos=None, draft=None, draft_temperature=None, max_span=4,
                   max_context=256, tick_budget=None):
    """Run one request to completion through a private :class:`DecodeScheduler`.

    Convenience entry point for callers that only need the deterministic
    seed/temperature sample.  The token stream obeys the same replay and budget
    guarantees as driving :class:`DecodeScheduler` directly; scripted
    interleaving, pause/resume and varying per-tick budgets remain available
    through the scheduler itself.
    """
    scheduler = DecodeScheduler(engine, max_context=max_context, max_requests=1,
                                max_span=max_span)
    request_id = 'sample-request'
    scheduler.submit(request_id, scope, tokens, max_new_tokens=max_new_tokens,
                     eos=eos, draft=draft, temperature=temperature, seed=seed,
                     draft_temperature=draft_temperature)
    budget = max_new_tokens if tick_budget is None else tick_budget
    events = []
    while scheduler.status(request_id).state == 'ready':
        events.extend(scheduler.tick(budget))
    status = scheduler.collect(request_id)
    return SampleResult(request_id, status.tokens, status.state, status.stopped_by,
                        tuple(events))


class DecodeScheduler:
    """Round-robin decode over scoped requests with explicit context and queue limits.

    Requests submitted without ``temperature`` use the original deterministic
    greedy speculative verification.  Requests submitted with a positive
    ``temperature`` use seeded target-temperature sampling with the exact
    speculative accept/reject kernel; ``seed`` makes every request's token
    stream reproducible independently of interleaving, pause/resume and the
    per-tick budget schedule.
    """

    def __init__(self, engine, *, max_context=256, max_requests=32, max_span=4):
        if any(type(value) is not int or value < 1 for value in (max_context, max_requests, max_span)):
            raise ValueError('decode scheduler limits must be positive integers')
        self._engine = engine
        self._max_context, self._max_requests, self._max_span = max_context, max_requests, max_span
        self._sessions = {}
        self._ready = deque()
        self._lock = RLock()

    def submit(self, request_id, scope, tokens, *, max_new_tokens, eos=None, draft=None,
               temperature=None, temp=None, seed=None, rng_seed=None,
               draft_temperature=None, sampling=None):
        if not isinstance(request_id, str) or not request_id or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('request ID and positive token quota are required')
        prompt, vocab = self._engine.check_request(scope, tokens)
        if len(prompt) + max_new_tokens > self._max_context:
            raise ValueError('request exceeds decode context limit')
        if eos is not None and (type(eos) is not int or not 0 <= eos < vocab):
            raise ValueError('end-of-sequence token is out of vocabulary')
        if draft is not None and self._engine.check_request(draft, prompt)[1] != vocab:
            raise ValueError('target and draft must have the same vocabulary size')

        def config_value(name, default=None):
            if sampling is None:
                return default
            if isinstance(sampling, dict):
                return sampling.get(name, default)
            return getattr(sampling, name, default)

        if temperature is None:
            temperature = config_value('temperature')
        if seed is None:
            seed = config_value('seed')
        if draft_temperature is None:
            draft_temperature = config_value('draft_temperature')
        if temperature is None:
            temperature = temp
        if seed is None:
            seed = rng_seed
        # temperature == 0 is the conventional greedy spelling; the legacy
        # deterministic verification path stays the default whenever no
        # positive sampling temperature is configured.
        if temperature is not None and float(temperature) == 0.0:
            temperature = None
        if temperature is None and seed is not None:
            # A request seed asks for reproducible sampling at the default
            # target temperature even when temperature was omitted.
            temperature = 1.0
        if temperature is not None:
            from .sampling import validate_temperature
            temperature = validate_temperature(temperature)
            if seed is None:
                seed = 0
            if type(seed) is not int:
                raise ValueError('sampling seed must be an integer')
        if draft_temperature is not None:
            from .sampling import validate_temperature
            draft_temperature = validate_temperature(draft_temperature)

        with self._lock:
            if request_id in self._sessions:
                raise ValueError('decode request ID is already in use')
            if len(self._sessions) >= self._max_requests:
                raise OverflowError('decode session capacity reached')
            session = DecodeSession(request_id, scope, prompt, max_new_tokens, eos, draft,
                                    temperature=temperature, seed=seed,
                                    draft_temperature=draft_temperature)
            self._sessions[request_id] = session
            self._ready.append(request_id)
            return session.snapshot()

    def status(self, request_id):
        with self._lock:
            return self._sessions[request_id].snapshot()

    def pause(self, request_id):
        with self._lock:
            session = self._sessions[request_id]
            if session.state != 'ready':
                raise ValueError('only queued requests can be paused')
            self._ready.remove(request_id)
            session.state = 'paused'
            return session.snapshot()

    def resume(self, request_id):
        with self._lock:
            session = self._sessions[request_id]
            if session.state != 'paused':
                raise ValueError('only paused requests can resume')
            session.state = 'ready'
            self._ready.append(request_id)
            return session.snapshot()

    def cancel(self, request_id):
        with self._lock:
            session = self._sessions[request_id]
            if session.state == 'ready':
                self._ready.remove(request_id)
            if session.state in {'paused', 'ready'}:
                session.state, session.stopped_by = 'cancelled', 'client'
            return session.snapshot()

    def collect(self, request_id):
        with self._lock:
            session = self._sessions[request_id]
            if session.state not in {'cancelled', 'finished'}:
                raise ValueError('request must be terminal before collection')
            del self._sessions[request_id]
            return session.snapshot()

    def tick(self, token_budget):
        """Return ordered spans, charging every emitted target position against the budget."""
        if type(token_budget) is not int or token_budget < 1:
            raise ValueError('tick budget must be a positive integer')
        events = []
        with self._lock:
            while self._ready and token_budget:
                request_id = self._ready[0]
                session = self._sessions[request_id]
                others = len(self._ready) - 1
                width = min(session.remaining, self._max_span, max(1, token_budget - others))
                offset = len(session.tokens)
                context = (*session.prompt, *session.tokens)
                if session.temperature is None:
                    span = verify_span(self._engine, session.target, session.draft,
                                        context, width, session.eos)
                else:
                    span = verify_sampled_span(
                        self._engine, session.target, session.draft, context, width,
                        session.eos, temperature=session.temperature, seed=session.seed,
                        step_offset=offset, draft_temperature=session.draft_temperature)
                self._ready.popleft()
                session.append(span.tokens)
                if session.state == 'ready':
                    self._ready.append(request_id)
                events.append(DecodeEvent(request_id, offset, span, session.state))
                token_budget -= len(span.tokens)
        return tuple(events)
