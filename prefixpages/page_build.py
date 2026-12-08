from .keys import child_key, window_page_key
from .page import Page
from .projection import cache_token


def build_page(model, parent, tokens, start, root=b''):
    entries = tuple(cache_token(model, token, start + i) for i, token in enumerate(tokens))
    return Page(child_key(parent, tokens), parent, tokens, entries,
                start=start, root=root, window=False)


def build_window_page(model, root, block_index, block_size, tokens):
    """Build a fixed-size page for one absolute grid block of a window cache."""
    start = block_index * block_size
    entries = tuple(cache_token(model, token, start + i) for i, token in enumerate(tokens))
    return Page(window_page_key(root, block_index, tokens), root, tokens, entries,
                start=start, root=root, window=True)
