from .keys import child_key
from .page import Page
from .projection import cache_token


def build_page(model, parent, tokens, start):
    entries = tuple(cache_token(model, token, start + i) for i, token in enumerate(tokens))
    return Page(child_key(parent, tokens), parent, tokens, entries)
