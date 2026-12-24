"""Offline oracle for complete target-only Nano prefix checkpoints.

Immutable synthetic payloads only. The reference tracks indexed bytes, not
the lifetime of buffers held by concurrent readers after eviction.
"""

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Namespace:
    tenant: str
    build: str

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.tenant, self.build)):
            raise ValueError("Prefix identity required")


@dataclass(frozen=True)
class Snapshot:
    # A single atomic entry contains complete packed pages in logical order
    # and every recurrent layer's convolution followed by memory.
    pages: tuple[bytes, ...] = field(repr=False)
    states: tuple[bytes, ...] = field(repr=False)

    @property
    def nbytes(self):
        return sum(map(len, self.pages)) + sum(map(len, self.states))


class Prefixes:
    def __init__(self, budget, *, block=1408, sparse_layers=8, recurrent_layers=32, state_bytes=887808):
        sizes = budget, block, sparse_layers, recurrent_layers, state_bytes
        if not all(type(n) is int and n > 0 for n in sizes) or block % 16:
            raise ValueError("Invalid checkpoint geometry")
        self.block = block
        self.sparse_layers = sparse_layers
        self.recurrent_layers = recurrent_layers
        self.state_bytes = state_bytes
        self.budget = budget
        self.used = 0
        self._entries = OrderedDict()
        self._retired = set()

    @staticmethod
    def _validate(namespace, tokens):
        if type(namespace) is not Namespace or not (
            type(tokens) is tuple and tokens and all(type(t) is int and 0 <= t < 262144 for t in tokens)
        ):
            raise ValueError("Expected scoped synthetic tokens")

    def publish(self, namespace, tokens, snapshot):
        self._validate(namespace, tokens)
        if namespace in self._retired:
            raise ValueError("Retired prefix generation")
        pages, tail = divmod(len(tokens), self.block)
        if (
            tail
            or type(snapshot) is not Snapshot
            or type(snapshot.pages) is not tuple
            or type(snapshot.states) is not tuple
            or len(snapshot.pages) != pages * self.sparse_layers
            or len(snapshot.states) != self.recurrent_layers
            or any(type(p) is not bytes or len(p) != self.block * 660 for p in snapshot.pages)
            or any(type(s) is not bytes or len(s) != self.state_bytes for s in snapshot.states)
        ):
            raise ValueError("Incomplete or mutable checkpoint")
        key = namespace, tokens
        if key in self._entries:
            if self._entries[key] != snapshot:
                self.invalidate(namespace)
                raise ValueError("Conflicting checkpoint")
            return True
        if snapshot.nbytes > self.budget:
            return False
        while self.used + snapshot.nbytes > self.budget:
            _, evicted = self._entries.popitem(last=False)
            self.used -= evicted.nbytes
        self._entries[key] = snapshot
        self.used += snapshot.nbytes
        return True

    def resume(self, namespace, tokens):
        self._validate(namespace, tokens)
        # Reserve at least one token to regenerate logits. Never round a
        # partial match up, interpolate GDP or restore the KV alone.
        limit = (len(tokens) - 1) // self.block * self.block
        for end in range(limit, 0, -self.block):
            key = namespace, tokens[:end]
            if key in self._entries:
                self._entries.move_to_end(key)
                return end, self._entries[key]
        return 0, None

    def invalidate(self, namespace):
        if type(namespace) is not Namespace:
            raise ValueError("Prefix identity required")
        # A completed producer may still hold a publication for this
        # generation even if no indexed entries were present at eviction.
        self._retired.add(namespace)
        for key in list(self._entries):
            if key[0] == namespace:
                self.used -= self._entries.pop(key).nbytes
