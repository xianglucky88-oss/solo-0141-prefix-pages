from .children import Children
from .eviction import evict_leaf
from .lru import Recency
from .refs import PinSet


class PageArena:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('page capacity must be a positive integer')
        self.capacity = capacity
        self.pages = {}
        self.children = Children()
        self.recency = Recency()
        self.pins = PinSet()
        self.evictions = 0

    def fetch(self, key):
        page = self.pages.get(key)
        if page is not None:
            self.recency.touch(key)
        return page

    def insert(self, page):
        if len(self.pages) == self.capacity:
            key = evict_leaf(self.recency, self.children, self.pins)
            victim = self.pages.pop(key)
            self.children.remove(victim.parent)
            self.recency.remove(key)
            self.evictions += 1
        self.pages[page.key] = page
        self.children.add(page.parent)
        self.recency.touch(page.key)
