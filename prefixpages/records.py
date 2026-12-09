from dataclasses import dataclass

from .json_array import ArrayExtractor


@dataclass(frozen=True)
class RecordStatus:
    request_id: str
    state: str
    completed: int
    claimed: int
    pending: int


class RecordChannel:
    """Bind one request's token-to-bytes mapping to an array extractor.

    Generated tokens are mapped to bytes and fed through the extractor, so
    completed records can be claimed while generation is still running. The
    stream state is 'open' while generating and resolves to 'ok', 'truncated',
    'overflow', or 'invalid' once the input ends or a limit is exceeded.
    """

    def __init__(self, token_bytes, *, max_record_bytes=None, max_unclaimed=None):
        table = tuple(token_bytes)
        if not table or any(not isinstance(value, bytes) for value in table):
            raise ValueError('token byte table must be a nonempty sequence of bytes')
        if max_unclaimed is not None and (type(max_unclaimed) is not int or max_unclaimed < 1):
            raise ValueError('unclaimed record limit must be a positive integer')
        self._token_bytes = table
        self._extractor = ArrayExtractor(max_record_bytes)
        self._max_unclaimed = max_unclaimed
        self._claimed = 0
        self._finished = False

    @property
    def state(self):
        parser = self._extractor.state
        if parser in ('overflow', 'invalid'):
            return parser
        if self._finished:
            return 'ok' if parser == 'end' else 'truncated'
        return 'open'

    @property
    def error(self):
        return self.state in ('overflow', 'invalid')

    @property
    def needs_claim(self):
        return self._max_unclaimed is not None and len(self._extractor.records) >= self._max_unclaimed

    def feed_tokens(self, tokens):
        if self._finished:
            return
        for token in tokens:
            self._extractor.feed(self._token_bytes[token])

    def claim(self, limit=None):
        if limit is None:
            limit = len(self._extractor.records)
        if type(limit) is not int or limit < 1:
            raise ValueError('claim limit must be a positive integer')
        records = self._extractor.records
        claimed = []
        while records and len(claimed) < limit:
            claimed.append(records.popleft())
        self._claimed += len(claimed)
        return tuple(claimed)

    def finish(self):
        self._finished = True

    def status(self, request_id):
        return RecordStatus(request_id, self.state, self._extractor.extracted,
                            self._claimed, len(self._extractor.records))
