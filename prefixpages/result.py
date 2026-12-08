from dataclasses import dataclass
from .metrics import RunStats


@dataclass(frozen=True)
class Result:
    logits: tuple[float, ...]
    stats: RunStats
    # Absolute request positions visible to the last query in a window run;
    # empty for the original full-context path.
    visible_positions: tuple[int, ...] = ()
