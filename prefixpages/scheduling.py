from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from threading import RLock

from .decode_step import DecodeSpan, verify_span
from .records import RecordChannel
from .session import DecodeSession


@dataclass(frozen=True)
class DecodeEvent:
    request_id: str
    offset: int
    span: DecodeSpan
    state: str


def _token_table(token_bytes, vocab):
    """Normalize a request's token-to-bytes mapping so every token ID has bytes."""
    if isinstance(token_bytes, Mapping):
        values = [token_bytes.get(token) for token in range(vocab)]
    elif isinstance(token_bytes, (str, bytes, bytearray)):
        values = ()
    else:
        values = list(token_bytes)
    if len(values) < vocab:
        raise ValueError('token byte mapping must cover the model vocabulary')
    table = []
    for value in values[:vocab]:
        if not isinstance(value, (bytes, bytearray)):
            raise ValueError('token byte mapping values must be bytes')
        table.append(bytes(value))
    return tuple(table)


class DecodeScheduler:
    """Round-robin decode over scoped requests with explicit context and queue limits."""

    def __init__(self, engine, *, max_context=256, max_requests=32, max_span=4):
        if any(type(value) is not int or value < 1 for value in (max_context, max_requests, max_span)):
            raise ValueError('decode scheduler limits must be positive integers')
        self._engine = engine
        self._max_context, self._max_requests, self._max_span = max_context, max_requests, max_span
        self._sessions = {}
        self._ready = deque()
        self._lock = RLock()

    def submit(self, request_id, scope, tokens, *, max_new_tokens, eos=None, draft=None,
               token_bytes=None, max_record_bytes=None, max_unclaimed=None):
        if not isinstance(request_id, str) or not request_id or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('request ID and positive token quota are required')
        prompt, vocab = self._engine.check_request(scope, tokens)
        if len(prompt) + max_new_tokens > self._max_context:
            raise ValueError('request exceeds decode context limit')
        if eos is not None and (type(eos) is not int or not 0 <= eos < vocab):
            raise ValueError('end-of-sequence token is out of vocabulary')
        if draft is not None and self._engine.check_request(draft, prompt)[1] != vocab:
            raise ValueError('target and draft must have the same vocabulary size')
        channel = self._channel(token_bytes, vocab, max_record_bytes, max_unclaimed)
        with self._lock:
            if request_id in self._sessions:
                raise ValueError('decode request ID is already in use')
            if len(self._sessions) >= self._max_requests:
                raise OverflowError('decode session capacity reached')
            session = DecodeSession(request_id, scope, prompt, max_new_tokens, eos, draft, channel=channel)
            self._sessions[request_id] = session
            self._ready.append(request_id)
            return session.snapshot()

    @staticmethod
    def _channel(token_bytes, vocab, max_record_bytes, max_unclaimed):
        if token_bytes is None:
            if max_record_bytes is not None or max_unclaimed is not None:
                raise ValueError('record limits require a token byte mapping')
            return None
        return RecordChannel(_token_table(token_bytes, vocab),
                             max_record_bytes=max_record_bytes, max_unclaimed=max_unclaimed)

    def status(self, request_id):
        with self._lock:
            return self._sessions[request_id].snapshot()

    def record_status(self, request_id):
        """Report the request's record stream: state, completed, claimed, and pending counts."""
        with self._lock:
            session = self._sessions[request_id]
            if session.channel is None:
                raise ValueError('request has no record stream')
            return session.channel.status(request_id)

    def claim(self, request_id, limit=None):
        """Take up to `limit` completed records, unblocking the request once below its cap."""
        with self._lock:
            session = self._sessions[request_id]
            if session.channel is None:
                raise ValueError('request has no record stream')
            records = session.channel.claim(limit)
            if session.state == 'blocked' and not session.channel.needs_claim:
                session.state = 'ready'
                self._ready.append(request_id)
            return records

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
            if session.state in {'paused', 'ready', 'blocked'}:
                session.state, session.stopped_by = 'cancelled', 'client'
                if session.channel is not None:
                    session.channel.finish()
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
                span = verify_span(self._engine, session.target, session.draft,
                                   (*session.prompt, *session.tokens), width, session.eos)
                self._ready.popleft()
                session.append(span.tokens)
                self._reconcile(session, span.tokens)
                if session.state == 'ready':
                    self._ready.append(request_id)
                events.append(DecodeEvent(request_id, offset, span, session.state))
                token_budget -= len(span.tokens)
        return tuple(events)

    @staticmethod
    def _reconcile(session, tokens):
        channel = session.channel
        if channel is None:
            return
        channel.feed_tokens(tokens)
        if channel.error:
            session.state, session.stopped_by = 'finished', channel.state
        elif session.state == 'finished':
            channel.finish()
        elif session.state == 'ready' and channel.needs_claim:
            session.state = 'blocked'
