from dataclasses import dataclass


@dataclass(frozen=True)
class RunStats:
    reused_tokens: int
    projected_tokens: int
    transient_tokens: int
    evicted_pages: int


@dataclass(frozen=True)
class CacheStats:
    capacity_pages: int
    resident_pages: int
    pinned_pages: int
    references: int
    evicted_pages: int
