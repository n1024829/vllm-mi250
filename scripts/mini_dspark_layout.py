"""Exercise pinned hybrid allocation, bound caches and hits with all 99 Mini + DSpark owners."""
import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

from cdna2.io import save
from cdna2.mini_kv_dspark import check_caches
from cdna2.runtime import source_dir
from scripts.dspark_cache_cpu import Group
from scripts.mini_dspark_stage import prepare
from scripts.mini_kv_layout import Layer, Spec, planner, specs


class DraftLayer(Layer):
    is_draft = True


def lookup(api, groups, owners, alignment, shared, evict=None):
    full, local, find, _ = api
    pool = NS(hash_block_size=8, null_block=None)
    buckets, masks, managers = defaultdict(list), {}, []
    length = 262144 + 32
    for gid, group in enumerate(groups):
        name = next(iter(group.kv_cache_specs))
        window = dict(full=None, local=1024, conv=4)[owners[name].manager_config]
        buckets[window, group.block_size].append(gid)
        managers.append(NS(block_pool=pool, dcp_world_size=1, retains_longer_hit=False,
                           block_size=group.block_size))
    policy = []
    for (window, size), ids in buckets.items():
        cfg = NS(manager_cls=full if window is None else local, params=NS(sliding_window=window))
        policy.append(Group(cfg, size, ids))
        mask = None if window is None else local.reachable_block_mask(
            0, (length+size-1)//size, alignment, size, cfg, 16384, (length-1, length))
        for gid in ids:
            masks[gid] = mask
    policy.sort(key=lambda item: item.manager_cls is not full)

    def resident(key, ids):
        if key < 0:
            return None
        for gid in ids:
            mask = masks[gid]
            if evict == (gid, key) or (mask is not None and not mask[key//groups[gid].block_size-1]):
                return None
        return [(gid, key) for gid in ids]

    pool.get_cached_block = resident
    state = NS(kv_cache_config=NS(kv_cache_groups=groups), attention_groups=policy,
               single_type_managers=managers, _cache_hit_alignment_tokens=alignment)
    hashes = [i if i <= shared else -i for i in range(8, length+1, 8)]
    tables, hit, _ = find(state, hashes, length-1, length)
    for cfg, size, ids in policy:
        for gid in ids:
            for pos in range(max(0, hit-(cfg.params.sliding_window or hit)), hit, size):
                assert tables[gid][pos//size] == (gid, pos//size*size+size)
    return hit


def run_one(torch, hits, api, arm, order):
    layers = specs(arm, torch.bfloat16, torch.int8)
    for i in range(3):
        layers[f"draft.{i}"] = DraftLayer(Spec(32, 512, torch.bfloat16), "full" if i == 1 else "local")
    layers = api.unify_kv_cache_spec_page_size(layers)
    group_fn = api._get_kv_cache_groups_uniform_page_size
    # These dependencies are unused in the target-only probe. A lone draft
    # full-attention bucket participates in sizing, unlike a windowed bucket.
    group_fn.__globals__["SlidingWindowManager"] = hits[1]
    api.logger.warning = lambda *args: None
    groups = group_fn(layers)
    layout = NS(name=order, stride_order=tuple("LBHNC".index(c) for c in order), is_block_outermost=False)
    config = NS(cache_config=NS(get_resolved_kv_cache_layout=lambda: layout, prefix_cache_retention_interval=16384,
                                prefix_match_unit=None, enable_prefix_caching=True),
                attention_config=NS(hisparse_config=None), parallel_config=NS(decode_context_parallel_size=1),
                kv_transfer_config=None)
    ids = {}
    for gid, group in enumerate(groups):
        group.dcp_sharded = group.prefix_cacheable = True
        group.manager_cls = Layer.manager_cls
        group.block_size = next(iter(group.kv_cache_specs.values())).block_size
        ids.update(dict.fromkeys(group.kv_cache_specs, gid))
    count = len(groups)+1
    cache = api.get_kv_cache_config_from_groups(config, groups, count)
    block = api._get_kv_cache_bytes_per_block(groups, layout)
    raw = torch.zeros(block*count, dtype=torch.int8)
    views = {}
    for tensor in cache.kv_cache_tensors:
        spec = layers[tensor.layers[0]].spec
        subset = api.create_kv_cache_views(raw, spec, count, layout, tensor)
        views.update(zip(tensor.layers, subset, strict=True))
    # Write one live page per group, then check all 99 owners together.
    for i, (name, view) in enumerate(views.items(), 1):
        view[ids[name]+1].fill_(i)
    for i, (name, view) in enumerate(views.items(), 1):
        assert (view[ids[name]+1] == i).all()
    target = []
    for i in range(48):
        name = f"full.{i}" if i < 8 else f"local.{i-8}"
        target.append(NS(attn=NS(is_local=i >= 8, pass_caches=[], kv_cache=views[name]),
                         conv_states=[NS(kv_cache=views[f"conv.{i}"])]))
    draft = NS(model=NS(layers=[NS(self_attn=NS(attn=NS(kv_cache=views[f"draft.{i}"]))) for i in range(3)]))
    bound = check_caches(target, draft, arm)
    scheduler, unit = api.resolve_kv_cache_block_sizes(cache, config)
    alignment = api.resolve_cache_hit_alignment_tokens(cache, config, scheduler, unit)
    assert unit == 8 and scheduler == alignment == (64 if arm == "int8" else 32)
    h = 262144
    checks = {}
    for key, shared, evict in (
        ("shared", h, None), ("reset", 0, None), ("partial", h-1, None),
        ("target_full", h, (ids["full.0"], 65536+alignment)),
        ("draft_full", h, (ids["draft.1"], 65536+32)),
        ("draft_local", h, (ids["draft.2"], h)),
        ("target_local", h, (ids["local.0"], h)), ("conv", h, (ids["conv.0"], h)),
    ):
        checks[key] = lookup(hits, groups, layers, alignment, shared, evict)
    assert checks == dict(shared=h, reset=0, partial=h-16384, draft_full=65536, target_full=65536,
                          draft_local=h-16384, target_local=h-16384, conv=h-16384), checks
    full_ids = {ids[k] for k, v in layers.items() if v.manager_config == "full"}
    history = sum(block*(h//groups[i].block_size) for i in full_ids)
    return dict(arm=arm, order=order, groups=len(groups), full_groups=len(full_ids), bound=bound,
                page_bytes=block, history_bytes=history, alignment=alignment, checks=checks)


def rejections(root):
    """Replay the actual draft input kernel with shrinking batches on shared 32-token pages."""
    import numpy as np
    from scripts.dspark_slots import Address, kernel
    tl, prepare_inputs, _ = kernel(root)
    h, span = 262144, 262912//32
    buffers = [np.full(4096, -888, dtype=np.int64) for _ in range(13)]
    buffers[11] = np.zeros(4, dtype=np.float32)
    seeds = np.array([31, 47, 59, 73])
    # All history pages are shared. New rows use private physical pages
    # indexed by persistent request state, even after a slot changes lanes.
    table = np.tile(np.arange(1, span+1, dtype=np.int32), (4, 1))
    for i in range(4):
        table[i, h//32:] += span*i
    cases = 0
    for rejected in range(8):
        for n in (4, 3, 2, 1):
            slots = np.array([2, 0, 3, 1])[-n:]
            start = h+np.array([29, 30, 60, 63])[slots]
            pos = start[:, None]+np.arange(8)
            reject = (rejected+slots) % 8
            ends = start+8-reject
            query = ends[:, None]+np.arange(8)
            inputs = [pos.ravel(), np.arange(n+1)*8, slots, seeds+1, seeds+2,
                      8-reject, reject, np.ones(4), seeds, table[slots].ravel()]
            args = [Address(np.asarray(x)) for x in buffers+inputs]
            for row in range(n+1):
                for block in range(32 if row == n else 1):
                    tl.program_id = (row, block).__getitem__
                    prepare_inputs(*args, span, 0, 32, 32, 8, 7, 4, 4096, 262912, 0, n,
                                   SAMPLE_FROM_ANCHOR=False, PAD_SLOT_ID=-1, CP_SIZE=1, CP_INTERLEAVE=1,
                                   BLOCK_SIZE=128, NUM_PAD_PROGRAMS=1)
            def physical(indices):
                return table[slots[:, None], indices//32]*32+indices%32
            eq = np.testing.assert_array_equal
            eq(buffers[0][:8*n:8], seeds[slots]+1)
            eq(buffers[1][:8*n], query.ravel())
            eq(buffers[4][:n], ends+8)
            eq(buffers[5][:8*n], physical(query).ravel())
            eq(buffers[7][:8*n], np.where(pos < ends[:, None], physical(pos), -1).ravel())
            eq(buffers[9][:7*n], query[:, 1:].ravel())
            eq(buffers[10][:28], np.r_[np.repeat(slots, 7), np.full((4-n)*7, -1)])
            eq(buffers[11][slots], np.ones(n))
            eq(buffers[12][slots], seeds[slots])
            cases += 1
    return cases


def run(root, builds):
    import torch
    torch.set_num_threads(1)
    sites = prepare(builds)
    hits, api = planner(root, builds, torch)
    result = [run_one(torch, hits, api, arm, order)
              for order in ("LBHNC", "LBNHC") for arm in ("bf16", "int8")]
    assert [r["history_bytes"] for r in result] == [9*2**30, 5280*2**20]*2
    return dict(device_execution=False, synthetic=True, sites=sites, layouts=result,
                rejection_slot_cases=rejections(root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, default=source_dir())
    args = cli.parse_args()
    if not __debug__ or args.output.exists():
        raise ValueError("Use assertions and a fresh output")
    save(args.output, run(args.root, args.builds))
