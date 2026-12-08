from math import sin


def positioned(embedding, index):
    return tuple(value + 0.15 * sin((index + 1) / (channel + 1)) for channel, value in enumerate(embedding))
