from .linear import project
from .positions import positioned
from .kv import KV


def cache_token(model, token, offset):
    vector = positioned(model.embeddings[token], offset)
    return KV(project(model.key, vector), project(model.value, vector))


def encode_token(model, token, offset):
    vector = positioned(model.embeddings[token], offset)
    query = project(model.query, vector)
    return query, KV(project(model.key, vector), project(model.value, vector))


def query_token(model, token, offset):
    return project(model.query, positioned(model.embeddings[token], offset))
