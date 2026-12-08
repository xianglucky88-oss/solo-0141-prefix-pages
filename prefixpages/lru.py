from collections import OrderedDict


class Recency:
    def __init__(self):
        self.order = OrderedDict()

    def touch(self, key):
        self.order[key] = None
        self.order.move_to_end(key)

    def remove(self, key):
        del self.order[key]
