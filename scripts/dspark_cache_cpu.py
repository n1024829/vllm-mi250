"""Exercise pinned hybrid hit selection using synthetic block hashes. No engine imports."""

import argparse
import ast
import itertools
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace as NS
from typing import overload

from cdna2.compat import check_release
from cdna2.io import save, sha

PAGE = 64


class Group(namedtuple("CacheGroup", "config size group_ids")):
    @property
    def manager_cls(self):
        return self.config.manager_cls


def extract(root, *, mixed_pages=False):
    """Run the checked hybrid lookup with synthetic hashes and a fake block pool."""
    check_release(root)
    core = root / "vllm/v1/core"
    managers = core / "single_type_kv_cache_manager.py"
    coordinator = core / "kv_cache_coordinator.py"

    def resolve(hashes, unit, block, **kwargs):
        if unit != block or block != PAGE:
            raise ValueError("Simulation requires 64-token pages and hashes")
        return hashes

    env = dict(cdiv=lambda x, n: (x+n-1)//n, resolve_block_hashes=resolve, itertools=itertools)
    if mixed_pages:
        env["overload"] = overload
        path = core / "kv_cache_utils.py"
        mod = ast.parse("from __future__ import annotations")
        mod.body.extend(n for n in ast.parse(path.read_bytes()).body
                        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                        and n.name in ("BlockHashListWithBlockSize", "resolve_block_hashes"))
        if len(mod.body) != 3:
            raise ValueError("Missing hybrid hash resolver")
        exec(compile(mod, str(path), "exec"), env)

    def take(path, owner, methods):
        tree = ast.parse(path.read_bytes())
        body, = [n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner]
        mod = ast.parse("from __future__ import annotations")
        mod.body.extend(n for n in body if isinstance(n, ast.FunctionDef) and n.name in methods)
        if len(mod.body) != len(methods) + 1:
            raise ValueError("Missing cache method")
        exec(compile(mod, str(path), "exec"), env)
        return {name: env.pop(name) for name in methods}

    full, local = "FullAttentionManager", "SlidingWindowManager"
    hit = "find_longest_cache_hit"
    env[full] = type(full, (), dict(**take(managers, full, [hit]), supports_fine_grained_hash_lookup=True))
    env[local] = type(local, (), dict(**take(managers, local, [hit, "reachable_block_mask"]),
                                      Params=NS, supports_fine_grained_hash_lookup=False))
    find = take(coordinator, "HybridKVCacheCoordinator", [hit])[hit]
    return env[full], env[local], find, {p.name: sha(p) for p in (managers, coordinator)}


def select(api, history, shared, retention, *, repeated=False, evicted=(), reset=False):
    full, local, find, _ = api
    length = history + 512
    pages = length // PAGE
    # Stand-in groups for full target/draft, local target/draft and convolution.
    # Membership is deliberately all-or-nothing across the two owners of each type.
    groups = [Group(NS(manager_cls=cls, params=NS(sliding_window=window)), PAGE, ids)
              for cls, window, ids in ((full, None, [0, 1]), (local, 1024, [2, 3]), (local, 4, [4]))]
    resident = set()
    for cfg, size, ids in groups:
        mask = None
        if cfg.manager_cls is local:
            mask = local.reachable_block_mask(0, pages, PAGE, size, cfg, retention, (length-1, length))
        for i in range(pages):
            if not reset and (mask is None or mask[i]):
                resident.update((g, i) for g in ids)
    resident.difference_update(evicted)

    def lookup(key, ids):
        keys = [(g, key) for g in ids]
        return keys if resident.issuperset(keys) else None

    pool = NS(hash_block_size=PAGE, null_block=None, get_cached_block=lookup)
    managers = [NS(block_pool=pool, block_size=PAGE, dcp_world_size=1, retains_longer_hit=False)
                for _ in range(5)]
    state = NS(kv_cache_config=NS(kv_cache_groups=managers), attention_groups=groups,
               single_type_managers=managers, _cache_hit_alignment_tokens=PAGE)
    # A changed suffix invalidates its entire hash chain.
    limit = length if repeated else shared
    hashes = [i if (i+1)*PAGE <= limit else ~i for i in range(pages)]
    tables, hit, _ = find(state, hashes, length-1, length)
    for gid, tail in enumerate((hit, hit, 1024, 1024, PAGE)):
        for page in range(max(0, hit-tail)//PAGE, hit//PAGE):
            if tables[gid][page] != (gid, page):
                raise ValueError("Missing or stale prefix page")
    return hit


def exercise(root):
    api = extract(root)
    h, interval = 262144, 16384
    tests = {
        "default": (select(api, h, h, 0), 0),
        "aligned": (select(api, h, h, interval), h),
        "repeated": (select(api, h, h, interval, repeated=True), h + 448),
        "between": (select(api, h, h-1, interval), h-interval),
        "unaligned": (select(api, h+17, h+17, interval), h),
        "partial": (select(api, h, 33000, interval), 32768),
        "draft_full_evicted": (select(api, h, h, interval, evicted=[(1, 600)]), 32768),
        "draft_local_evicted": (select(api, h, h, interval, evicted=[(3, h//PAGE-1)]), h-interval),
        "conv_evicted": (select(api, h, h, interval, evicted=[(4, h//PAGE-1)]), h-interval),
        "reset": (select(api, h, h, interval, reset=True), 0),
    }
    if errors := {name: pair for name, pair in tests.items() if pair[0] != pair[1]}:
        raise ValueError(errors)
    return dict(simulated=True, source=api[-1], page=PAGE, history=h, retention=interval,
                hits={name: pair[0] for name, pair in tests.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    save(args.output, exercise(args.source))
