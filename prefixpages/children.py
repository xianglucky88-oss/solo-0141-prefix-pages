from collections import Counter


class Children:
    def __init__(self):
        self.count = Counter()

    def add(self, parent):
        self.count[parent] += 1

    def remove(self, parent):
        self.count[parent] -= 1
        if not self.count[parent]:
            del self.count[parent]

    def leaf(self, key):
        return not self.count[key]
