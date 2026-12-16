"""Exercise Mini tail allocations against the pinned cache manager implementation."""
import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass, field, replace
import itertools
from math import ceil
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from cdna2.io import save
from cdna2.models import MINI, models
from scripts.dspark_cache_cpu import extract
from scripts.mini_kv_layout import Spec, prefix


def manager(root, hits):
    path = root / "vllm/v1/core/single_type_kv_cache_manager.py"
    module = ModuleType("vllm.v1.core.single_type_kv_cache_manager")
    env = vars(module)
    env.update(ABC=object, abstractmethod=lambda f: f, itertools=itertools, dataclass=dataclass,
               field=field, replace=replace,
               resolve_block_hashes=hits[1].find_longest_cache_hit.__func__.__globals__["resolve_block_hashes"],
               cdiv=lambda a, b: (a+b-1)//b, defaultdict=defaultdict, untracked_list=list,
               trim_null_head=lambda seq: list(itertools.dropwhile(lambda b: b.is_null, seq)))
    tree = ast.parse("from __future__ import annotations")
    interface = root / "vllm/v1/kv_cache_interface.py"
    tree.body.extend(x for x in ast.parse(interface.read_bytes()).body if isinstance(x, ast.ClassDef)
                     and x.name in ("ManagerConfig", "KVCacheLayerConfig"))
    tree.body.extend(x for x in ast.parse(path.read_bytes()).body if isinstance(x, ast.ClassDef)
                     and x.name in ("SingleTypeKVCacheManager", "SlidingWindowManager", "DFlashSlidingWindowManager"))
    with patch.dict(sys.modules, {module.__name__: module}):
        exec(compile(tree, str(path), "exec"), env)
        from cdna2.conv_tail import ConvTailManager, layer_config
        policy = admission(env["SlidingWindowManager"], layer_config, ConvTailManager)
    return ConvTailManager, policy


def admission(ordinary, adapt, tail):
    text = NS(**models()[MINI]["config"]["text_config"])
    text.loop_share_cache = False
    text.num_loop_passes = 3
    text.loop_core_layers = range(6, 18)
    model = NS(hf_config=NS(text_config=text, model_type="inkling2_loop"), dtype="bfloat16", max_model_len=262912)
    cfg = NS(model_config=model, cache_config=NS(cache_dtype="bfloat16", block_size=32),
             parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1),
             speculative_config=None, scheduler_config=NS(max_num_seqs=1))
    layer = ordinary.layer_config(Spec(4, 2048, "bf16"), sliding_window=4)
    rows = []
    with patch.dict(os.environ, CDNA2_CONV_TAIL="1"):
        for steps, prefix in itertools.product((1, 2), (False, True)):
            cfg.max_concurrent_batches = steps
            cfg.max_in_flight_tokens = steps*4096
            cfg.cache_config.enable_prefix_caching = prefix
            new = adapt(cfg, layer)
            assert new.spec == layer.spec and new.manager_cls is tail
            # BF16 unification doubles the original 4-token convolution page.
            def bound(lc):
                return replace(lc, spec=replace(lc.spec, block_size=8)).max_memory_usage_bytes(cfg) * 48
            dense, sparse = bound(layer), bound(new)
            assert 0 < sparse < dense
            rows.append(dict(inflight=cfg.max_in_flight_tokens, prefix=prefix, dense=dense, sparse=sparse))
        for obj, key, value in ((cfg, "speculative_config", True), (cfg.scheduler_config, "max_num_seqs", 2),
                                (cfg.cache_config, "block_size", 16), (cfg.cache_config, "cache_dtype", "fp8"),
                                (cfg.parallel_config, "tensor_parallel_size", 2)):
            with patch.object(obj, key, value):
                try:
                    adapt(cfg, layer)
                except ValueError:
                    continue
                raise AssertionError(key)
    return rows


class Pool:
    hash_block_size = 8

    def __init__(self):
        self.null_block = NS(block_id=0, is_null=True)
        self.live = set()
        self.next = 1
        self.reuse = []
        self.cache = {}

    def touch(self, blocks):
        for block in blocks:
            assert not block.is_null and block.ref_cnt == 0
            self.reuse.remove(block.block_id)
            self.live.add(block.block_id)
            block.ref_cnt += 1

    def get_cached_block(self, key, ids):
        assert ids == [7]
        return [self.cache[key]] if key in self.cache else None

    def cache_full_blocks(self, *, request, blocks, num_cached_blocks, num_full_blocks,
                          block_size, kv_cache_group_id, block_mask):
        assert block_size == 8 and kv_cache_group_id == 7
        for i in range(num_cached_blocks, num_full_blocks):
            if block_mask is None or block_mask[i-num_cached_blocks]:
                assert not blocks[i].is_null
                self.cache[request.block_hashes[i]] = blocks[i]

    def get_new_blocks(self, n):
        blocks = []
        for _ in range(n):
            if self.reuse:
                i = self.reuse.pop()
            else:
                i = self.next
                self.next += 1
            assert i not in self.live
            self.live.add(i)
            blocks.append(NS(block_id=i, is_null=False, ref_cnt=1))
        return blocks

    def free_blocks(self, blocks):
        for b in blocks:
            if not b.is_null:
                self.live.remove(b.block_id)
                b.ref_cnt = 0
                self.reuse.append(b.block_id)


def resume(cls, interval, junction, replay):
    pool = Pool()
    cfg = NS(params=cls.Params(sliding_window=4, max_in_flight_steps=2, keep_prefix=True))
    group = NS(manager_config=cfg, dcp_sharded=False, block_size=8)
    cap = cls.max_admission_blocks(cfg, 8, 8192, 262912)
    owner = cls(group, block_pool=pool, enable_caching=True, kv_cache_group_id=7,
                scheduler_block_size=32, max_admission_blocks_per_request=cap,
                needs_kv_cache_zeroing=True, retention_interval=interval)
    hashes = list(range(8, 4097, 8))
    req = NS(request_id="source", block_hashes=hashes, shared_prefix_boundary=junction)
    owner.allocate_new_blocks("source", 4096, 4096)
    owner.cache_blocks(req, 4096, interval, replay_boundaries=[4095])
    owner.free("source")
    assert not pool.live and 4064 in pool.cache
    expected = max((p for p in pool.cache if p <= replay), default=0)
    (pages,), hit = cls.find_longest_cache_hit(hashes, replay, [7], pool, 8, cfg, 32,
                                               num_request_tokens=4097)
    assert hit == expected and hit % 32 == 0
    if hit:
        assert pages[-1] is pool.cache[hit] and all(b.is_null for b in pages[:-1])
    end = hit + 513
    count = owner.get_num_blocks_to_allocate("sibling", end, pages, hit, hit, end)
    owner.add_local_computed_blocks("sibling", pages, hit, 0)
    owner.allocate_new_blocks("sibling", end, end)
    assert len(pool.live) == count <= cap
    if hit:
        assert owner.req_to_blocks["sibling"][hit//8-1] is pool.cache[hit]
    owner.free("sibling")
    assert not pool.live
    return hit


def exercise(cls, chunks, budget, steps, caching):
    pool = Pool()
    cfg = NS(params=cls.Params(sliding_window=4, max_in_flight_steps=steps, keep_prefix=caching))
    cap = cls.max_admission_blocks(cfg, 8, steps*budget, 262912)
    group = NS(manager_config=cfg, dcp_sharded=False, block_size=8)
    owner = cls(group, block_pool=pool, enable_caching=caching, kv_cache_group_id=7,
                scheduler_block_size=32, max_admission_blocks_per_request=cap,
                needs_kv_cache_zeroing=True, retention_interval=16384 if caching else None)
    written, ends, peak, checkpoints = {}, [0], 0, 0
    for size in chunks:
        lo, hi = ends[-1], ends[-1]+size
        assert 0 < size <= budget
        owner.remove_skipped_blocks("r", ends[max(0, len(ends)-steps)])
        predicted = owner.get_num_blocks_to_allocate("r", hi, [], lo, lo, hi)
        before = len(pool.live)
        extra = owner.allocate_new_blocks("r", hi, hi)
        owner.num_cached_block["r"] = 0
        blocks = owner.req_to_blocks["r"]
        assert len(blocks) == ceil(hi/8) and len(extra) == ceil(hi/8)-ceil(lo/8)
        assert predicted == len(pool.live)-before == sum(not b.is_null for b in extra)
        assert sorted(owner.take_new_block_ids()) == sorted(b.block_id for b in extra if not b.is_null)
        peak = max(peak, len(pool.live))
        assert peak <= cap and owner.get_num_blocks_to_reserve("r", 262912) == cap-len(pool.live)
        def location(pos):
            return blocks[pos//8].block_id, pos%8
        for pos in range(max(0, lo-3), lo):
            assert written[location(pos)] == pos
        for pos in range(lo, hi):
            loc = location(pos)
            if loc[0]:
                written[loc] = pos
            if caching and pos%32 == 31:
                assert all(written[location(v)] == v for v in range(pos-2, pos+1))
                checkpoints += 1
        ends.append(hi)
    owner.free("r")
    assert not pool.live
    return dict(steps=steps, budget=budget, prefix=caching, cap=cap, peak=peak,
                tokens=ends[-1], chunks=len(chunks), checkpoints=checkpoints)


def run(root):
    if not __debug__:
        raise ValueError("Enable assertions")
    hits = extract(root, mixed_pages=True)
    cls, policy = manager(root, hits)
    h = 262144
    lookup = dict(branch=prefix(hits, h, page=32), repeat=prefix(hits, h+512, page=32),
                  evicted=prefix(hits, h, page=32, evict=(11, h)), reset=prefix(hits, h, page=32, reset=True))
    assert lookup == dict(branch=h, repeat=h+480, evicted=h-16384, reset=0)
    cases = []
    for steps, caching in itertools.product((1, 2), (False, True)):
        for size in (512, 2048, 4096, 8192):
            cases.append(exercise(cls, [size]*(h//size)+[512]+[1]*256, size, steps, caching))
        for start in range(32):
            cases.append(exercise(cls, [start+1, 511, 1, 512, 513, 17, 8, 3, 7, 65], 513, steps, caching))
    resumes = []
    for interval in (None, 0, 1024, 16384):
        for junction in (None, 1983, 2048):
            for replay in (31, 32, 1024, 2047, 2048, 4063, 4095):
                hit = resume(cls, interval, junction, replay)
                if junction and replay >= junction:
                    assert hit >= junction//32*32
                resumes.append(dict(interval=interval, junction=junction, replay=replay, hit=hit))
    return dict(cases=cases, hits=lookup, policy=policy, resumes=resumes, device_execution=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("upstream", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = run(args.upstream)
    save(args.output, report)
    print(len(report["cases"]), "cases", report["hits"])
