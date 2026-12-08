class CapacityError(RuntimeError):
    """Cached execution cannot allocate a page while the working set is pinned."""


def evict_leaf(recency, children, pins):
    for key in recency.order:
        if children.leaf(key) and not pins.pinned(key):
            return key
    raise CapacityError('no unpinned leaf page can be evicted')
