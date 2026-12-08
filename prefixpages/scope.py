from dataclasses import dataclass


@dataclass(frozen=True)
class Scope:
    model: str
    adapter: str = 'base'

    def __post_init__(self):
        if not isinstance(self.model, str) or not isinstance(self.adapter, str) or not self.model or not self.adapter:
            raise ValueError('model and adapter names must be nonempty strings')
