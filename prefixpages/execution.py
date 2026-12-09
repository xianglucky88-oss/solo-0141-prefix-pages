from .attention import attend
from .metrics import RunStats
from .output import logits
from .projection import query_token
from .result import Result
from .tail import extend


def execute(model, tokens, tail, pages, reused, evictions, prefix_history=()):
    ordinary_history = [entry for page in pages for entry in page.entries]
    last_query = extend(model, tail, ordinary_history) if tail else query_token(model, tokens[-1], len(tokens) - 1)
    # Continuous virtual slots are an explicit prefix in attention order.
    # Ordinary offsets were fixed while building pages and the tail, so adding
    # these entries never renumbers ordinary token positions.
    history = (*prefix_history, *ordinary_history)
    values = logits(model, attend(last_query, history))
    return Result(values, RunStats(reused, len(tokens) - reused, len(tail), evictions))
