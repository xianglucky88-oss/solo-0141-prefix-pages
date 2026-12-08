from dataclasses import dataclass
from .metrics import RunStats


@dataclass(frozen=True)
class Result:
    logits: tuple[float, ...]
    stats: RunStats
