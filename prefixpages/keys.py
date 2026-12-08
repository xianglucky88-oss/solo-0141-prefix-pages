from dataclasses import astuple
from hashlib import sha256
from json import dumps


def root_key(scope, identity):
    return sha256(dumps((*astuple(scope), identity), separators=(',', ':')).encode()).digest()


def child_key(parent, tokens):
    return sha256(parent + dumps(tokens, separators=(',', ':')).encode()).digest()
