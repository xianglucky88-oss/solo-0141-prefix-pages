from dataclasses import dataclass


@dataclass(frozen=True)
class KV:
    key: tuple[float, ...]
    value: tuple[float, ...]
