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


def greedy_trace(model, prompt, suffix, pages, reused, cold, prefix_history=()):
    ordinary_history = [entry for page in pages for entry in page.entries]
    unprojected = prompt[len(ordinary_history):]
    query = extend(model, unprojected, ordinary_history) if unprojected else query_token(model, prompt[-1], len(prompt) - 1)

    def current_history():
        # Slot entries are an attention prefix only; ordinary token offsets are
        # tracked solely by ordinary_history and therefore remain unchanged.
        return (*prefix_history, *ordinary_history)

    choices = [_choice(model, query, current_history())]
    for token in suffix:
        query = extend(model, (token,), ordinary_history)
        choices.append(_choice(model, query, current_history()))
    return GreedyTrace(tuple(choices), reused, cold)
