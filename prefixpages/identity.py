from dataclasses import astuple
from hashlib import sha256
from json import dumps


def model_identity(model):
    return sha256(dumps(astuple(model), separators=(',', ':'), allow_nan=False).encode()).hexdigest()
