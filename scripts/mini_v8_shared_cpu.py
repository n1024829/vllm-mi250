"""Standalone CPU rehearsal of Mini values-only INT8 in vLLM's shared block pool."""
import argparse
import ast
import json
import math
import weakref
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS

from cdna2.io import sha
from cdna2.small_cache import ROOT, SlidingWindowManager, cdiv, isolated
from scripts.dspark_cache_cpu import extract
from scripts.mini_dspark_layout import lookup
from scripts.mini_kv_layout import Layer, Spec, specs
from scripts.mini_v8_cpu import BF16, GIB, PAGE, VISITS, demand, encode


class StrEnum(str, Enum):
    """String-valued group roles in the Python 3.10 controller."""


def load(root, torch):
    """Run selected definitions only after extract() verifies the pinned Python tree."""
    hits = extract(root, mixed_pages=True)
    path = "v1/core/single_type_kv_cache_manager.py"

    def manager_method(name, owner="SingleTypeKVCacheManager"):
        return classmethod(isolated(root, path, owner, name))

    class Full:
        can_share_block_table = manager_method("can_share_block_table")
        prefix_cacheable = manager_method("prefix_cacheable")
        max_allocated_blocks_per_request = manager_method("max_allocated_blocks_per_request")
        max_admission_blocks = manager_method("max_admission_blocks")

    class Sliding(Full):
        max_admission_blocks = manager_method("max_admission_blocks", "SlidingWindowManager")

    # Only ordinary full/sliding policies, TP1, no transfer or state-space layers.
    env = dict(__name__=__name__, torch=torch, math=math, prod=math.prod, cdiv=cdiv,
               StrEnum=StrEnum, dataclass=dataclass, field=field, weakref=weakref,
               round_up=lambda n, unit: cdiv(n, unit) * unit,
               defaultdict=defaultdict, logger=NS(info_once=lambda *a: None),
               Full=Full, SlidingWindowManager=Sliding, MambaManager=type(None),
               CircularBufferManager=type(None), HiddenStateCacheSpec=type(None),
               get_hisparse_kv_cache_groups=lambda *_: None, is_mamba_group=lambda _: False,
               is_mamba_prefix_caching_group=lambda _: False, KVCacheConfig=NS,
               MEDIUM_GPU="cpu-simulation", BlockHashWithGroupId=bytes, gc_untrack=lambda x: x)
    selected = {
        "kv_cache_interface": """KVCacheGroupRole KVCacheLayerConfig KVCacheGroup KVCacheTensor
            compute_layer_kv_cache_shape_bytes compute_layout_strides create_kv_cache_views""",
        "core/kv_cache_utils": """KVCacheBlock FreeKVCacheBlockQueue make_block_hash_with_group_id
            resolve_dcp_kv_block_size resolve_kv_cache_block_sizes resolve_cache_hit_alignment_tokens
            partial_hash_hits_enabled""",
        "core/kv_cache_planning": """can_share_block_table _bucket_layers _get_packed_kv_cache_groups
            get_kv_cache_groups _check_exact_partition _get_kv_cache_bytes_per_block _group_layers_by_spec
            validate_kv_cache_layout get_kv_cache_config_from_groups _pool_bytes_per_block_from_builder
            _get_layer_block_stride _overlaid_layers_match
            _max_memory_usage_bytes_from_groups""",
        "core/block_pool": "BlockPool BlockHashToBlockMap",
    }
    base = root / "vllm/v1"
    layout = base / "kv_cache_layout.py"
    exec(compile(layout.read_bytes(), str(layout), "exec"), env)
    for module, names in selected.items():
        src = base / (module + ".py")
        tree = ast.parse("from __future__ import annotations")
        tree.body.extend(node for node in ast.parse(src.read_bytes()).body
                         if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names.split())
        if len(tree.body) != 1 + len(names.split()):
            raise ValueError(f"Recheck pinned definitions in {module}")
        exec(compile(tree, str(src), "exec"), env)
    return hits, NS(**env)


def plan(api, order, draft=False):
    """Synthetic owners, ordinary vLLM grouping. No custom grouping or allocator."""
    torch = api.torch
    owners = specs("int8", torch.bfloat16, torch.int8)
    for i in range(8):
        owners[f"full.{i}"] = Layer(Spec(32, 388, torch.int8), "full")
    if draft:
        for i in range(3):
            owners[f"draft.{i}"] = Layer(Spec(32, 512, torch.bfloat16), "full" if i == 1 else "local")
    managers = {"full": NS(manager_cls=api.Full, params=None)}
    for kind, width in (("local", 1024), ("conv", 4)):
        managers[kind] = NS(manager_cls=api.SlidingWindowManager, params=SlidingWindowManager.Params(width))
    layers = {name: api.KVCacheLayerConfig(managers[owner.manager_config], owner.spec,
                                          is_draft=name.startswith("draft."))
              for name, owner in owners.items()}
    layout = api.KVCacheLayout[order]
    config = NS(cache_config=NS(get_resolved_kv_cache_layout=lambda: layout, prefix_cache_retention_interval=16384,
                                prefix_match_unit=None, enable_prefix_caching=True),
                scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
                parallel_config=NS(decode_context_parallel_size=1), kv_transfer_config=None,
                attention_config=NS(hisparse_config=None))
    groups = api.get_kv_cache_groups(config, layers)
    api._check_exact_partition(groups, layers)
    stride = api._get_kv_cache_bytes_per_block(groups, layout)
    assert stride == VISITS * PAGE + draft * BF16
    groups_per_size = 7 if draft else 8
    assert [g.block_size for g in groups] == [32] * groups_per_size + [8] * groups_per_size
    cache = api.get_kv_cache_config_from_groups(config, groups, len(groups)+1)
    scheduler, unit = api.resolve_kv_cache_block_sizes(cache, config)
    assert (scheduler, unit) == (32, 8)
    assert api.resolve_cache_hit_alignment_tokens(cache, config, scheduler, unit) == 32
    return NS(config=config, groups=groups, layout=layout, owners=owners, stride=stride, cache=cache)


def admission(api, p, length, flight):
    config = NS(**vars(p.config), model_config=NS(max_model_len=length), max_in_flight_tokens=flight)
    builder = NS(_get_pool_bytes_per_block=lambda *_: None,
                 get_kv_cache_config_from_groups=api.get_kv_cache_config_from_groups)
    active = api._max_memory_usage_bytes_from_groups(builder, config, p.groups)
    blocks = [g.max_allocated_blocks_per_request(config) for g in p.groups]
    assert active == sum(blocks) * p.stride
    return blocks, active + p.stride  # include the common null block


def replay(api, capacity, demands):
    """Resize live group tables using only stock free/take. Keep all surviving IDs."""
    if capacity < 1 or not demands or not demands[0]:
        raise ValueError("Missing pool or demand")
    pool = api.BlockPool(capacity + 1, True, 8)
    live = [[] for _ in demands[0]]
    previous = {}
    transfers = [0, 0]
    results = []
    for counts in demands:
        if len(counts) != len(live) or min(counts) < 0:
            raise ValueError("Invalid block demand")
        if sum(counts) > capacity:
            # Refuse the change before touching existing tables.
            results.append(False)
            continue
        for table, count in zip(live, counts):
            pool.free_blocks(table[count:])
            del table[count:]
        for gid, (table, count) in enumerate(zip(live, counts)):
            for block in pool.get_new_blocks(count-len(table)):
                is_full = gid == 0
                if previous.get(block.block_id, is_full) != is_full:
                    transfers[int(is_full)] += 1
                previous[block.block_id] = is_full
                table.append(block)
        ids = {b.block_id for table in live for b in table}
        assert len(ids) == sum(counts) and 0 not in ids
        assert all(b.ref_cnt == 1 for table in live for b in table)
        assert pool.get_num_free_blocks() == capacity - len(ids)
        results.append(True)
    for table in live:
        pool.free_blocks(table)
    assert pool.get_num_free_blocks() == capacity
    return dict(admitted=results, to_window=transfers[0], to_full=transfers[1])


def pressure(api, p):
    """Controlled demand shifts, not a scheduler or multi-client throughput test."""
    length = 262144 + 768
    cap = api.SlidingWindowManager.max_admission_blocks.__func__
    base = demand(length, 4096, cap)
    fixed_budget = base.sizes()["split_v8"]
    normal, shared_budget = admission(api, p, length, 4096)
    # Recreate the earlier +12 full, -12 window imbalance. Two fewer pages
    # from each convolution group correspond to 16 fewer tokens in flight.
    shifts = [(length, 4096), (length+384, 4080), (length+384, 2048),
              (65536+768, 8192), (length+384, 2048), (length, 4096)]
    fixed = [demand(n, f, cap) for n, f in shifts]
    assert (fixed[1].full-base.full, fixed[1].window-base.window) == (12, -12)
    requests = [admission(api, p, n, f)[0] for n, f in shifts]
    assert sum(requests[1]) == sum(normal)-4
    fixed_ok = [d.full <= base.full and d.window <= base.window for d in fixed]
    assert fixed_ok == [True, False, False, False, False, True]
    capacity = shared_budget // p.stride - 1
    smaller = fixed_budget // p.stride - 1
    # A one-block overcommit must fail, then the original exact fit must work.
    excess = [normal[0]+1, *normal[1:]]
    exact = replay(api, capacity, requests)
    overflow = replay(api, capacity, [normal, excess, normal])
    tight = replay(api, smaller, requests)
    assert exact["admitted"] == [True]*6
    assert overflow["admitted"] == [True, False, True]
    assert tight["admitted"] == [False, False, True, True, True, False]
    assert min(tight["to_full"], tight["to_window"]) > 0
    return dict(shifts=shifts, fixed_admitted=fixed_ok, shared_at_fixed_budget=tight,
                shared_at_own_budget=exact, overflow=overflow,
                fixed_budget=fixed_budget, shared_budget=shared_budget,
                fixed_bytes_to_cover_all=(max(d.full for d in fixed)+1)*PAGE*VISITS
                                         + (max(d.window for d in fixed)+1)*BF16*VISITS)


def roundtrip(api, p):
    """Write every owner, reuse a cached full block for BF16, and change it back."""
    torch = api.torch
    count = p.cache.num_blocks
    pool = api.BlockPool(count, True, 8)
    blocks = pool.get_new_blocks(count-1)
    raw = torch.zeros(count*p.stride, dtype=torch.int8, device="cpu")
    views = {}
    for tensor in p.cache.kv_cache_tensors:
        assert tensor.size == raw.numel() and tensor.block_stride == p.stride
        spec = p.owners[tensor.layers[0]].spec
        subset = api.create_kv_cache_views(raw, spec, count, p.layout, tensor)
        views.update(zip(tensor.layers, subset, strict=True))
    assert views.keys() == p.owners.keys()
    written = []
    for group, block in zip(p.groups, blocks, strict=True):
        for name in group.layer_names:
            page = views[name][block.block_id]
            page.fill_(len(written)+1)
            written.append(page)
    assert all(page.eq(i).all() for i, page in enumerate(written, 1))
    # The plugin would reinterpret the packed byte page as three aligned planes.
    # Check the physical addresses through the view's actual storage offset.
    block = blocks[0]
    i = block.block_id
    guard = raw.view(count, -1).clone()
    for visit in range(8):
        page = views[f"full.{visit}"][i]
        offset = page.storage_offset()
        assert offset == i * p.stride + visit * PAGE and page.numel() == PAGE
        data = raw[offset:offset+PAGE]
        dims = (8, 32) if p.layout.name == "BLHNC" else (32, 8)
        k, v, s = data.split((65536, 32768, 1024))
        keys = k.view(torch.bfloat16).view(*dims, 128)
        values = v.view(*dims, 128)
        scales = s.view(torch.float32).view(*dims, 1)
        source = (torch.arange(32768, dtype=torch.float32).reshape_as(values) % 213 - 106 + visit).bfloat16()
        keys.copy_(source)
        scales.copy_((source.float().abs().amax(-1, keepdim=True)/127).clamp_min(1e-6))
        y = source.float() * scales.reciprocal()
        values.copy_((y + y.sign() * 0.5).clamp(-127, 127).to(torch.int8))
        assert torch.equal(keys.view(torch.int16), source.view(torch.int16))
        assert ((values.float()*scales-source.float()).abs() <= .50002*scales).all()
        for row in (0, 127, 255):
            ref, scale = encode(bytes(source.reshape(-1, 128)[row].view(torch.uint8).tolist()))
            assert bytes(values.reshape(-1, 128)[row].view(torch.uint8).tolist()) == ref
            assert scales.flatten()[row].item() == scale
    original = raw.view(count, -1)[i].clone()
    if "draft.1" in views:
        assert views["draft.1"][i].eq(9).all()
    pool._insert_block_hash(api.make_block_hash_with_group_id(b"parent", 0), block, 32)
    assert pool.get_cached_block(b"parent", [0]) == [block]
    assert pool.get_cached_block(b"parent", [1]) is None
    pool.touch([block])
    pool.free_blocks([block])
    assert pool.get_num_free_blocks() == 0 and block.ref_cnt == 1
    pool.free_blocks([block])
    for gid in (1, len(p.groups)-1):
        group = p.groups[gid]
        reused, = pool.get_new_blocks(1)
        assert reused is block and pool.is_block_writable(block)
        assert pool.get_cached_block(b"parent", [0]) is None
        for name in group.layer_names:
            views[name][i].fill_(-2)
        assert not torch.equal(raw.view(count, -1)[i], original)
        pool._insert_block_hash(api.make_block_hash_with_group_id(b"window", gid), block, 32)
        pool.free_blocks([block])
        returned, = pool.get_new_blocks(1)
        assert returned is block and pool.get_cached_block(b"window", [gid]) is None
        raw.view(count, -1)[i].copy_(original)
        assert torch.equal(raw.view(count, -1)[i], original)
        pool.free_blocks([block])
    pool.free_blocks(blocks[1:])
    assert pool.get_num_free_blocks() == count-1
    assert raw[:p.stride].eq(0).all() and torch.equal(raw.view(count, -1)[2:], guard[2:])
    return len(views)


def run(root):
    import torch
    if not __debug__:
        raise ValueError("Enable assertions")
    torch.set_num_threads(1)
    hits, api = load(root, torch)
    layouts = []
    for draft in (False, True):
        for order in ("BLHNC", "BLNHC"):
            p = plan(api, order, draft)
            views = roundtrip(api, p)
            h = 262144
            branch = lookup(hits, p.groups, p.owners, 32, h)
            evicted = lookup(hits, p.groups, p.owners, 32, h, (len(p.groups)-1, h))
            assert (branch, evicted) == (h, h-16384)
            layouts.append(dict(order=order, draft=draft, views=views, stride=p.stride,
                                groups=[len(g.layer_names) for g in p.groups], branch=branch, evicted=evicted))
    p = plan(api, "BLHNC")
    rows = []
    for history in (262144, 524288):
        for flight in (2048, 4096, 8192):
            blocks, shared = admission(api, p, history+768, flight)
            cap = api.SlidingWindowManager.max_admission_blocks.__func__
            fixed = demand(history+768, flight, cap).sizes()
            rows.append(dict(history=history, inflight=flight, shared=shared, fixed=fixed["split_v8"],
                             bf16=fixed["bf16"], blocks=blocks))
    return dict(script=sha(__file__), torch=torch.__version__, layouts=layouts, rows=rows,
                pressure=pressure(api, p))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(ROOT)
    for row in result["rows"]:
        print(row["history"], row["inflight"], {k: round(row[k]/GIB, 4) for k in ("bf16", "fixed", "shared")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2)
