from .identity import model_identity
from .model import Model
from .scope import Scope


class ModelRegistry:
    def __init__(self):
        self._entries = {}

    def register(self, scope, model):
        if not isinstance(scope, Scope) or not isinstance(model, Model):
            raise ValueError('register expects Scope and Model values')
        identity = model_identity(model)
        previous = self._entries.get(scope)
        if previous is not None and previous[0] != identity:
            raise ValueError('registered model or adapter identity would change')
        self._entries[scope] = (identity, model)
        return identity

    def lookup(self, scope):
        try:
            return self._entries[scope]
        except KeyError as exc:
            raise ValueError('unknown model or adapter scope') from exc
