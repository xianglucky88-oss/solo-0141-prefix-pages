from dataclasses import dataclass
from .kv import KV


@dataclass(frozen=True)
class Page:
    key: bytes
    parent: bytes
    tokens: tuple[int, ...]
    entries: tuple[KV, ...]
    # Absolute index of the first token in this page within its request.
    # Prefix pages are grid aligned from position zero; window pages are
    # content-addressed absolute blocks and carry their scope namespace.
    start: int = 0
    root: bytes = b''
    window: bool = False
