from .lease import PageLease
from .page_build import build_page
from .path import walk


def reserve(arena, lock, model, root, blocks, block_size):
    lease = PageLease(arena, lock)
    try:
        found, parent = walk(arena, root, blocks, lease)
        for index in range(len(found), len(blocks)):
            page = build_page(model, parent, blocks[index], index * block_size)
            arena.insert(page)
            lease._hold(page.key)
            parent = page.key
    except BaseException:
        lease.close()
        raise
    return lease, len(found) * block_size
