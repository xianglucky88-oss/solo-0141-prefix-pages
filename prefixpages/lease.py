class PageLease:
    def __init__(self, arena, lock):
        self._arena = arena
        self._lock = lock
        self._keys = []
        self._closed = False

    def _hold(self, key):
        self._arena.pins.hold(key)
        self._keys.append(key)

    @property
    def pages(self):
        with self._lock:
            if self._closed:
                raise RuntimeError('page lease is closed')
            return tuple(self._arena.pages[key] for key in self._keys)

    def close(self):
        with self._lock:
            if not self._closed:
                for key in self._keys:
                    self._arena.pins.release(key)
                self._keys.clear()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
