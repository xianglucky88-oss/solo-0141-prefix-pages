from .keys import child_key


def walk(arena, parent, blocks, lease):
    found = []
    for block in blocks:
        page = arena.fetch(child_key(parent, block))
        if page is None:
            break
        lease._hold(page.key)
        found.append(page)
        parent = page.key
    return found, parent
