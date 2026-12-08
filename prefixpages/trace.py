from dataclasses import dataclass

from .attention import attend
from .output import logits
from .projection import query_token
from .tail import extend


@dataclass(frozen=True)
class GreedyTrace:
    choices: tuple[int, ...]
    reused_tokens: int
    cold: bool


def _choice(model, query, history):
    scores = logits(model, attend(query, history))
    return max(range(len(scores)), key=scores.__getitem__)


def greedy_trace(model, prompt, suffix, pages, reused, cold):
    history = [entry for page in pages for entry in page.entries]
    unprojected = prompt[len(history):]
    query = extend(model, unprojected, history) if unprojected else query_token(model, prompt[-1], len(prompt) - 1)
    choices = [_choice(model, query, history)]
    for token in suffix:
        query = extend(model, (token,), history)
        choices.append(_choice(model, query, history))
    return GreedyTrace(tuple(choices), reused, cold)
