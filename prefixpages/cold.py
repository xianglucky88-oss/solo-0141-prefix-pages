from .attention import attend
from .output import logits
from .tail import extend


def evaluate(model, tokens):
    history = []
    last_query = extend(model, tokens, history)
    return logits(model, attend(last_query, history))
