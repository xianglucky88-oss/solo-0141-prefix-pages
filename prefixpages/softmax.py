from math import exp, fsum


def weights(scores):
    peak = max(scores)
    numerators = tuple(exp(score - peak) for score in scores)
    total = fsum(numerators)
    return tuple(number / total for number in numerators)
