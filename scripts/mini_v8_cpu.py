"""Offline Mini page experiment. No plugin registration, worker or GPU imports."""
import argparse
import ast
import json
import math
import struct
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS

from cdna2.io import sha
from cdna2.small_cache import ROOT, SlidingWindowManager, cdiv, isolated
from scripts.dspark_cache_cpu import extract
from scripts.mini_kv_layout import Layer, Spec, prefix, specs


TOKENS, HEADS, DIM, VISITS = 32, 8, 128, 8
ROWS = TOKENS * HEADS
VALUE = ROWS * DIM * 2
SCALE = VALUE + ROWS * DIM
PAGE = SCALE + ROWS * 4
BF16 = ROWS * DIM * 4
GIB = 1 << 30


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def encode(vector):
    """Reference INT8 encoding of one little-endian BF16 value vector."""
    if len(vector) != DIM * 2:
        raise ValueError("Expected one BF16 head")
    values = [struct.unpack("<f", b"\0\0" + v)[0] for v, in struct.iter_unpack("2s", vector)]
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite value")
    step = f32(max(max(map(abs, values)) / 127, 1e-6))
    inv = f32(1 / step)
    packed = []
    for x in values:
        y = f32(x * inv)
        packed.append(max(-127, min(127, int(f32(y + math.copysign(0.5, y))))))
    return struct.pack("<128b", *packed), step


def offsets(order, visit, token, head):
    if not (0 <= visit < VISITS and 0 <= token < TOKENS and 0 <= head < HEADS):
        raise IndexError("Outside full block")
    if order == "LBHNC":
        row = head * TOKENS + token
    elif order == "LBNHC":
        row = token * HEADS + head
    else:
        raise ValueError(order)
    base = visit * PAGE
    return base + row * DIM * 2, base + VALUE + row * DIM, base + SCALE + row * 4


class Pool:
    """Pool-local IDs, zero reserved. Materialise bytes only for touched blocks."""

    def __init__(self, capacity, page):
        self.stride = VISITS * page
        self.free = list(range(capacity, 0, -1))
        self.refs = {}
        self.storage = {}
        self.valid = {}

    def take(self, count):
        if not 0 <= count <= len(self.free):
            raise MemoryError("Pool exhausted")
        ids = [self.free.pop() for _ in range(count)]
        self.refs.update(dict.fromkeys(ids, 1))
        return ids

    def release(self, ids):
        for i in ids:
            self.refs[i] -= 1
            if not self.refs[i]:
                del self.refs[i]
                self.valid.pop(i, None)
                self.free.append(i)

    def buffer(self, i):
        if i not in self.refs:
            raise KeyError(i)
        if i not in self.storage:
            self.storage[i] = bytearray(self.stride)
        return self.storage[i]


class History:
    """Full group only. A fork shares sealed pages, never a mutable tail."""

    def __init__(self, pool, order):
        if pool.stride != VISITS * PAGE:
            raise ValueError("Expected V8 pool")
        self.pool, self.order = pool, order
        self.ids = []
        self.length = 0

    def fork(self, length):
        if not 0 <= length <= self.length or length % TOKENS:
            raise ValueError("Need a whole committed prefix")
        branch = History(self.pool, self.order)
        branch.ids = self.ids[:length // TOKENS]
        branch.length = length
        for i in branch.ids:
            self.pool.refs[i] += 1
        return branch

    def append(self, count):
        if count < 0 or (self.length % TOKENS and self.pool.refs[self.ids[-1]] > 1):
            raise ValueError("Invalid or shared tail")
        self.ids.extend(self.pool.take(cdiv(self.length + count, TOKENS) - len(self.ids)))
        if count and self.length % TOKENS:
            i = self.ids[self.length // TOKENS]
            if i in self.pool.valid:
                self.pool.valid[i] &= (1 << (self.length % TOKENS * HEADS * VISITS)) - 1
        self.length += count

    def truncate(self, length):
        if not 0 <= length <= self.length:
            raise ValueError(length)
        keep = cdiv(length, TOKENS)
        self.pool.release(self.ids[keep:])
        del self.ids[keep:]
        self.length = length

    def locate(self, pos, visit, head):
        if not 0 <= pos < self.length:
            raise IndexError(pos)
        i = self.ids[pos // TOKENS]
        locations = offsets(self.order, visit, pos % TOKENS, head)
        bit = 1 << ((pos % TOKENS * VISITS + visit) * HEADS + head)
        return i, locations, bit

    def write(self, pos, visit, head, key, value):
        i, (k, v, s), bit = self.locate(pos, visit, head)
        if self.pool.refs[i] != 1 or len(key) != DIM * 2:
            raise ValueError("Shared page or invalid key")
        packed, step = encode(value)
        data = self.pool.buffer(i)
        data[k:k+2*DIM] = key
        data[v:v+DIM] = packed
        struct.pack_into("<f", data, s, step)
        self.pool.valid[i] = self.pool.valid.get(i, 0) | bit

    def read(self, pos, visit, head):
        i, (k, v, s), bit = self.locate(pos, visit, head)
        if not self.pool.valid.get(i, 0) & bit:
            raise ValueError("Unwritten or rejected row")
        data = self.pool.buffer(i)
        return bytes(data[k:k+2*DIM]), struct.unpack_from("<128b", data, v), struct.unpack_from("<f", data, s)[0]


@dataclass(frozen=True)
class Demand:
    full: int
    window: int

    def sizes(self):
        # Same active groups. One null block per physical pool.
        return dict(bf16=(self.full + self.window + 1) * BF16 * VISITS,
                    padded_v8_64=(cdiv(self.full, 2) + self.window + 1) * 2 * PAGE * VISITS,
                    split_v8=((self.full + 1) * PAGE + (self.window + 1) * BF16) * VISITS,
                    fused_k8_v8=(cdiv(self.full, 2) + self.window + 1) * 64 * HEADS * 264 * VISITS)

    def pools(self):
        return Pool(self.full, PAGE), Pool(self.window, BF16)


def demand(length, inflight, cap):
    def blocks(window, width):
        cfg = NS(params=SlidingWindowManager.Params(window))
        return cap(SlidingWindowManager, cfg, width, inflight, length)
    return Demand(cdiv(length, TOKENS), 5 * blocks(1024, 32) + 6 * blocks(4, 8))


def reserve(pools, need):
    """Check both pools before consuming any capacity. Single-threaded."""
    full, window = pools
    if not 0 <= need.full <= len(full.free) or not 0 <= need.window <= len(window.free):
        raise MemoryError("Split admission refused")
    return full.take(need.full), window.take(need.window)


def prefill(length, inflight, need):
    """Metadata only. Retire old window blocks before adding a new chunk."""
    full, window = need.pools()
    target = History(full, "LBHNC")
    groups = [(1024, 32, {}) for _ in range(5)] + [(4, 8, {}) for _ in range(6)]
    done = peak = allocations = 0
    while done < length:
        # Offset the following chunks from all page boundaries.
        end = min(length, done + (3 if done == 0 else inflight))
        target.append(end - done)
        for width, page, table in groups:
            first = max(0, done - (width - 1)) // page
            expired = [index for index in table if index < first]
            window.release(table.pop(index) for index in expired)
            missing = [i for i in range(first, cdiv(end, page)) if i not in table]
            table.update(zip(missing, window.take(len(missing)), strict=True))
            allocations += len(missing)
        assert sum(len(t) for _, _, t in groups) == len(window.refs)
        peak = max(peak, len(window.refs))
        done = end
    assert len(full.refs) == need.full and peak <= need.window
    target.truncate(0)
    for _, _, table in groups:
        window.release(table.values())
    assert not full.refs and not window.refs
    return dict(peak_window_blocks=peak, window_allocations=allocations)


def exercise(history, need):
    pools = need.pools()
    ids = reserve(pools, need)
    for pool, allocated in zip(pools, ids):
        if pool.free or len(pool.refs) != len(allocated):
            raise AssertionError("Exact fit")
        pool.release(allocated)
    # Artificial imbalance. Twelve free window blocks cannot grow the full pool.
    required = history // TOKENS + 4 * cdiv(32 + 256, TOKENS)
    try:
        reserve(pools, Demand(required, need.window - 12))
    except MemoryError:
        assert all(not p.refs for p in pools)
    else:
        raise AssertionError("Borrowed across pools")
    full = Pool(required, PAGE)
    parent = History(full, "LBHNC")
    parent.append(history)
    # Four independent 32-token branches with 256 outputs, shared history.
    branches = [parent.fork(history) for _ in range(4)]
    for child in branches:
        child.append(32 + 256)
    active = len(full.refs)
    for child in branches:
        child.truncate(0)
    parent.truncate(0)
    if active != required or full.refs:
        raise AssertionError("Prefix sharing or release")
    return dict(full_blocks=active, extra_blocks=active - need.full,
                extra_bytes=(active - need.full) * full.stride)


def check_padding(root):
    """Apply vLLM's actual unifier jointly, then independently per pool."""
    path = root / "vllm/v1/core/kv_cache_planning.py"
    name = "unify_kv_cache_spec_page_size"
    tree = ast.parse("from __future__ import annotations")
    fn, = (n for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    tree.body.append(fn)
    env = dict(AttentionSpec=Spec, MLAAttentionSpec=type(None), MambaSpec=type(None), replace=replace)
    exec(compile(tree, str(path), "exec"), env)
    unify = env[name]
    layers = specs("int8", "bf16", "int8")
    window = {k: v for k, v in layers.items() if v.manager_config != "full"}
    full = {f"full.{i}": Layer(Spec(32, 388, "int8"), "full") for i in range(VISITS)}
    joint = unify(full | window)
    split = unify(full) | unify(window)
    assert len(joint) == len(split) == 96
    assert all(layer.spec.page_size_bytes == BF16 for layer in joint.values())
    assert split == full | window
    assert all(layer.spec.page_size_bytes == PAGE for layer in full.values())
    assert all(layer.spec.page_size_bytes == BF16 for layer in window.values())
    wide = {k: replace(v, spec=replace(v.spec, block_size=64)) for k, v in full.items()}
    assert all(layer.spec.page_size_bytes == 2 * PAGE for layer in unify(wide | window).values())
    return dict(full_visits=len(full), window_visits=len(window), shared_page=BF16,
                shared_wide_page=2 * PAGE, split_full_page=PAGE, split_window_page=BF16)


def run(root):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    api = extract(root, mixed_pages=True)  # verifies pinned source before extraction
    pages = check_padding(root)
    cap = isolated(root, "v1/core/single_type_kv_cache_manager.py", "SlidingWindowManager",
                   "max_admission_blocks")
    depth = isolated(root, "config/vllm.py", "VllmConfig", "max_concurrent_batches")
    flight = isolated(root, "config/vllm.py", "VllmConfig", "max_in_flight_tokens")
    h = 262144
    hits = dict(branch=prefix(api, h, page=32), repeat=prefix(api, h+512, page=32),
                full_loss=prefix(api, h, page=32, evict=(0, 65568)),
                local_loss=prefix(api, h, page=32, evict=(5, h)),
                conv_loss=prefix(api, h, page=32, evict=(11, h)),
                reset=prefix(api, h, page=32, reset=True))
    assert hits == dict(branch=h, repeat=h+480, full_loss=65536,
                        local_loss=h-16384, conv_loss=h-16384, reset=0), hits
    rows = []
    for history in (h, 2*h):
        for budget, asynchronous in ((2048, False), (4096, False), (4096, True)):
            cfg = NS(parallel_config=NS(pipeline_parallel_size=1),
                     scheduler_config=NS(max_num_batched_tokens=budget, async_scheduling=asynchronous,
                                         async_scheduling_depth=2))
            cfg.max_concurrent_batches = depth(cfg)
            tokens = flight(cfg)
            need = demand(history+768, tokens, cap)
            sizes = need.sizes()
            rows.append(dict(history=history, budget=budget, inflight=tokens, blocks=asdict(need),
                             admission_bytes=sizes, saved_bytes=sizes["bf16"]-sizes["split_v8"],
                             prefill=prefill(history+768, tokens, need),
                             four_branches=exercise(history, need)))
    return dict(cpu_only=True, script=sha(__file__), pages=pages, prefix_hits=hits, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(ROOT)
    for row in report["rows"]:
        print(row["history"], row["inflight"], {k: round(v/GIB, 4) for k, v in row["admission_bytes"].items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
