from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Model:
    embeddings: tuple[tuple[float, ...], ...]
    query: tuple[tuple[float, ...], ...]
    key: tuple[tuple[float, ...], ...]
    value: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not self.embeddings or not self.width:
            raise ValueError('model must have an embedding table')
        for name in ('embeddings', 'query', 'key', 'value'):
            table = getattr(self, name)
            if name != 'embeddings' and len(table) != self.width:
                raise ValueError(f'{name} must be a square projection')
            if any(len(row) != self.width or not all(map(isfinite, row)) for row in table):
                raise ValueError(f'invalid matrix: {name}')
            object.__setattr__(self, name, tuple(tuple(row) for row in table))

    @property
    def width(self):
        return len(self.embeddings[0])
