from dataclasses import dataclass, field

from .scope import Scope


@dataclass(frozen=True)
class DecodeStatus:
    request_id: str
    state: str
    tokens: tuple[int, ...]
    remaining: int
    stopped_by: str | None


@dataclass
class DecodeSession:
    request_id: str
    target: Scope
    prompt: tuple[int, ...]
    quota: int
    eos: int | None
    draft: Scope | None
    state: str = 'ready'
    stopped_by: str | None = None
    tokens: list[int] = field(default_factory=list)
    temperature: float | None = None
    seed: int | None = None
    draft_temperature: float | None = None

    @property
    def remaining(self):
        return self.quota - len(self.tokens)

    @property
    def sampled(self):
        return self.temperature is not None

    def append(self, tokens):
        self.tokens.extend(tokens)
        if self.eos is not None and tokens[-1] == self.eos:
            self.state, self.stopped_by = 'finished', 'eos'
        elif self.remaining == 0:
            self.state, self.stopped_by = 'finished', 'limit'

    def snapshot(self):
        return DecodeStatus(self.request_id, self.state, tuple(self.tokens), self.remaining, self.stopped_by)
