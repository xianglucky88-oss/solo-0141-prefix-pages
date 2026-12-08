from math import fsum, sqrt
from .linear import dot
from .softmax import weights


def attend(query, history):
    width = len(query)
    probabilities = weights([dot(query, kv.key) / sqrt(width) for kv in history])
    return tuple(fsum(weight * kv.value[i] for weight, kv in zip(probabilities, history, strict=True)) for i in range(width))
