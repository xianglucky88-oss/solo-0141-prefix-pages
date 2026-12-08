from .attention import attend
from .metrics import RunStats
from .output import logits
from .projection import query_token
from .result import Result
from .tail import extend


def execute(model, tokens, tail, pages, reused, evictions):
    history = [entry for page in pages for entry in page.entries]
    last_query = extend(model, tail, history) if tail else query_token(model, tokens[-1], len(tokens) - 1)
    values = logits(model, attend(last_query, history))
    return Result(values, RunStats(reused, len(tokens) - reused, len(tail), evictions))
