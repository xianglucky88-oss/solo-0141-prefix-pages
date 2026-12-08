from collections import Counter


class PinSet:
    def __init__(self):
        self.counts = Counter()

    def hold(self, key):
        self.counts[key] += 1

    def release(self, key):
        self.counts[key] -= 1
        if not self.counts[key]:
            del self.counts[key]

    def pinned(self, key):
        return bool(self.counts[key])
