from .model import Model


def small_model(adapter_strength=0.0):
    table = ((1., 0., 0.5), (0., 1., 0.3), (0.2, -0.8, 1.), (-0.4, 0.5, -0.6), (0.3, 0.2, -0.9), (0.2, -0.4, 0.1))
    query = ((0.5, -0.2, 0.4), (0.0, 0.9, 0.1), (0.3, 0.2, 0.5))
    key = ((0.4, 0.3, 0.1), (-0.5, 0.6, 0.1), (0.1, 0.4, 0.7))
    value = ((0.8 + adapter_strength, 0.0, 0.5), (0.1, 0.9, 0.3), (0.2, 0.1, -0.6))
    return Model(table, query, key, value)
