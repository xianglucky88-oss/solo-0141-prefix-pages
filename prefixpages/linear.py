from math import fsum


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right, strict=True))


def project(matrix, vector):
    return tuple(dot(row, vector) for row in matrix)
