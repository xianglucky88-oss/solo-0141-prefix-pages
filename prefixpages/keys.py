from dataclasses import astuple
from hashlib import sha256
from json import dumps


def root_key(scope, identity):
    return sha256(dumps((*astuple(scope), identity), separators=(',', ':')).encode()).digest()


def child_key(parent, tokens):
    return sha256(parent + dumps(tokens, separators=(',', ':')).encode()).digest()


def window_page_key(root, block_index, tokens):
    """Identity of an absolute-position window block.

    The key binds the scope namespace (model weights plus model/adapter
    names), the absolute block index and the exact tokens at those absolute
    positions.  A domain separator keeps window identities disjoint from the
    parent-chained prefix-tree keys.
    """
    payload = dumps(('window', block_index, tuple(tokens)), separators=(',', ':')).encode()
    return sha256(root + b'\x00window-page\x00' + payload).digest()
