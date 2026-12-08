from dataclasses import dataclass
from .kv import KV


@dataclass(frozen=True)
class Page:
    key: bytes
    parent: bytes
    tokens: tuple[int, ...]
    entries: tuple[KV, ...]
