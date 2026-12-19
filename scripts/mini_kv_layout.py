"""CPU rehearsal of pinned vLLM page planning, views and hybrid hit lookup."""
import argparse
import ast
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS

from cdna2.io import save, sha
from cdna2.small_cache import SlidingWindowManager, cdiv, isolated
from cdna2.runtime import source_dir
from scripts.dspark_cache_cpu import Group, extract
from scripts.mini_kv_stage import prepare


@dataclass(frozen=True)
class Spec:
    """Only the attention-spec fields used by the isolated planner functions."""
    block_size: int
    state_content_size_bytes: int
    dtype: object
    page_size_padded: int | None = None
    num_heads = 8
    dcp_sharded = True
    tokens_per_state = 1

    @property
    def page_size_bytes(self):
        return self.page_size_padded or self.block_size * self.num_heads * self.state_content_size_bytes

    def get_num_kernel_states(self, size):
        return size

    def get_block_stride_alignment(self):
        return 1


@dataclass(frozen=True)
class Layer:
    spec: Spec
    manager_config: str
    is_draft = False

    class manager_cls:
        @staticmethod
        def can_share_block_table(specs):
            return len(set(specs)) == 1


def planner(root, builds, torch):
    # extract() validates the entire source tree before any code is selected.
    hits = extract(root, mixed_pages=True)
    from math import prod
    env = dict(torch=torch, prod=prod, cdiv=cdiv, replace=replace, math=math,
               logger=NS(info_once=lambda *args: None), is_mamba_group=lambda group: False,
               partial_hash_hits_enabled=lambda *args: False,
               defaultdict=defaultdict, AttentionSpec=Spec, MambaSpec=type(None),
               MLAAttentionSpec=type(None), _DIM_B=1, _DIM_L=0, KVCacheConfig=NS, KVCacheTensor=NS,
               KVCacheGroup=NS(from_layers=lambda group: NS(kv_cache_specs={k: v.spec for k, v in group.items()})),
               round_up=lambda x, n: cdiv(x, n)*n)
    files = {
        "core/kv_cache_utils": {"resolve_dcp_kv_block_size", "resolve_kv_cache_block_sizes",
                                "resolve_cache_hit_alignment_tokens"},
        "kv_cache_interface": {"compute_layer_kv_cache_shape_bytes", "compute_layout_strides",
                               "create_kv_cache_views"},
        "core/kv_cache_planning": {"unify_kv_cache_spec_page_size", "_bucket_layers", "can_share_block_table",
                                   "_get_kv_cache_groups_uniform_page_size", "_get_layer_block_stride",
                                   "_get_kv_cache_bytes_per_block", "_group_layers_by_spec",
                                   "validate_kv_cache_layout", "get_kv_cache_config_from_groups"},
    }
    for name, funcs in files.items():
        path = root / f"vllm/v1/{name}.py"
        tree = ast.parse("from __future__ import annotations")
        tree.body.extend(n for n in ast.parse(path.read_bytes()).body
                         if isinstance(n, ast.FunctionDef) and n.name in funcs)
        if len(tree.body) != 1 + len(funcs):
            raise ValueError("Review vLLM layout functions")
        exec(compile(tree, str(path), "exec"), env)
    # Run the staged view splitter itself on the planner's CPU tensors.
    path = builds / "int8/site/cdna2_inkling/attention.py"
    split, = [n for n in ast.walk(ast.parse(path.read_bytes()))
              if isinstance(n, ast.FunctionDef) and n.name == "_split_kv_cache"]
    tree = ast.parse("from __future__ import annotations")
    tree.body.append(split)
    exec(compile(tree, str(path), "exec"), env)
    return hits, NS(**env)


def specs(kind, bf16, int8):
    if kind not in ("bf16", "naive", "int8"):
        raise ValueError(kind)
    full = Spec(32, 512, bf16) if kind == "bf16" else Spec(64 if kind == "int8" else 32, 264, int8)
    sizes = dict(full=full, local=Spec(32, 512, bf16), conv=Spec(8 if kind == "int8" else 4, 2048, bf16))
    return {f"{key}.{i}": Layer(sizes[key], key)
            for key, count in (("full", 8), ("local", 40), ("conv", 48)) for i in range(count)}


def plan(api, kind, order):
    import torch
    layers = api.unify_kv_cache_spec_page_size(specs(kind, torch.bfloat16, torch.int8))
    groups = api._get_kv_cache_groups_uniform_page_size(layers)
    assert len(groups) == 12 and all(len(g.kv_cache_specs) == 8 for g in groups)
    layout = NS(name=order, stride_order=tuple("LBHNC".index(c) for c in order), is_block_outermost=False)
    config = NS(cache_config=NS(get_resolved_kv_cache_layout=lambda: layout, prefix_cache_retention_interval=16384),
                attention_config=NS(hisparse_config=None))
    config.parallel_config = NS(decode_context_parallel_size=1)
    config.kv_transfer_config = config.cache_config.prefix_match_unit = None
    config.cache_config.enable_prefix_caching = True
    for g in groups:
        g.block_size = next(iter(g.kv_cache_specs.values())).block_size
        g.dcp_sharded = g.prefix_cacheable = True
        g.manager_cls = Layer.manager_cls
    count = 15
    cache = api.get_kv_cache_config_from_groups(config, groups, count)
    tensors = cache.kv_cache_tensors
    block = tensors[0].size // count
    assert len(tensors) == 12 and all(t.size == block*count for t in tensors)
    raw = torch.full((block*count,), 37, dtype=torch.int8)
    views = {}
    for tensor in tensors:
        spec = layers[tensor.layers[0]].spec
        subset = api.create_kv_cache_views(raw, spec, count, layout, tensor)
        views.update(zip(tensor.layers, subset, strict=True))
    assert len(views) == 96
    widths = [layers[name + ".0"].spec.block_size for name in ("full", "local", "conv")]
    scheduler, unit = api.resolve_kv_cache_block_sizes(cache, config)
    alignment = api.resolve_cache_hit_alignment_tokens(cache, config, scheduler, unit)
    assert scheduler == alignment == widths[0] and unit == 8
    if kind == "int8":
        assert widths == [64, 32, 8] and block == 8 * 135168
        owner = NS(is_local=False)
        for invalid in (views["local.0"], torch.empty((1, 8, 64, 265), dtype=torch.int8)[..., 1:]):
            try:
                api._split_kv_cache(owner, invalid)
            except ValueError:
                continue
            raise AssertionError("Full attention accepted invalid storage")
        # One shared pool. Use different block IDs for each live group.
        for b, tensor in enumerate(tensors[1:], 2):
            for name in tensor.layers:
                view = views[name]
                assert view.dtype == torch.bfloat16
                view[b].fill_(b)
        before = raw.clone()
        prefix = []
        for i in range(8):
            cell = views[f"full.{i}"].transpose(1, 2)
            assert cell.shape == (count, 64, 8, 264) and cell.dtype == torch.int8
            k, v = api._split_kv_cache(owner, views[f"full.{i}"])
            assert k.shape == v.shape == (count, 64, 8, 128)
            assert k.stride() == v.stride() == cell.stride()
            assert k.data_ptr() == cell.data_ptr() == v.data_ptr() - 128
            # Change each token, head, pass and side independently.
            tag = torch.arange(512, dtype=torch.int32).reshape(64, 8) + 512*i
            for side in range(2):
                (k, v)[side][1] = ((tag + side) % 127).to(torch.int8)[..., None]
                cell[1, ..., 256+4*side:260+4*side].view(torch.float32)[..., 0] = tag + side*8192 + 1
            prefix.append(cell[1].clone())
            cell[13].copy_(cell[1])
        # Evict page 1 to a BF16 group and reassign it to a changed suffix.
        for name in tensors[1].layers:
            views[name][1].fill_(-1)
        for i in range(8):
            cell = views[f"full.{i}"].transpose(1, 2)
            assert torch.equal(prefix[i], cell[13]) and not torch.equal(prefix[i], cell[1])
            cell[1].fill_(-7)
            cell[1, ..., 256:].view(torch.float32).fill_(0.25)
            for side in range(2):
                expected = torch.arange(512).reshape(64, 8) + 512*i
                assert torch.equal(cell[13, ..., 256:].view(torch.float32)[..., side], expected + side*8192 + 1)
                assert torch.all(cell[13, ..., 128*side:128*(side+1)] == ((expected+side) % 127)[..., None])
        for b in set(range(count)) - {1, 13}:
            assert torch.equal(before.view(8, count, -1)[:, b], raw.view(8, count, -1)[:, b])
    return dict(layout=order, kind=kind, widths=widths, bytes_per_block=block, hash_unit=unit, alignment=alignment,
                history_bytes_256k=block*cdiv(262144, widths[0]), layers=len(views))


def prefix(api, shared, *, page=64, evict=None, reset=False):
    full, local, find, _ = api
    specs = [(full, page, None, [0]), (local, 32, 1024, list(range(1, 6))),
             (local, 8, 4, list(range(6, 12)))]
    length = 262144 + 512
    pool = NS(hash_block_size=8, null_block=None)
    masks, managers, groups = {}, [], []
    for cls, size, window, ids in specs:
        cfg = NS(manager_cls=cls, params=NS(sliding_window=window))
        groups.append(Group(cfg, size, ids))
        mask = None if cls is full else local.reachable_block_mask(
            0, length//size, page, size, cfg, 16384, (length-1, length))
        for gid in ids:
            masks[gid] = size, mask
            managers.append(NS(block_pool=pool, block_size=size, dcp_world_size=1, retains_longer_hit=False))

    def lookup(key, ids):
        if reset or key < 0:
            return None
        for gid in ids:
            size, mask = masks[gid]
            assert key % size == 0
            if (gid, key) == evict or (mask is not None and not mask[key//size-1]):
                return None
        return [(gid, key) for gid in ids]

    pool.get_cached_block = lookup
    state = NS(kv_cache_config=NS(kv_cache_groups=managers), attention_groups=groups,
               single_type_managers=managers, _cache_hit_alignment_tokens=page)
    hashes = [i if i <= shared else -i for i in range(8, length+1, 8)]
    tables, hit, _ = find(state, hashes, length-1, length)
    for _, size, window, ids in specs:
        for gid in ids:
            for pos in range(max(0, hit-(window or hit)), hit, size):
                assert tables[gid][pos//size] == (gid, pos//size*size+size)
    return hit


def run(root, builds):
    import torch
    torch.set_num_threads(1)
    identity = prepare(builds)
    hits, api = planner(root, builds, torch)
    layouts = [plan(api, kind, order) for order in ("LBHNC", "LBNHC") for kind in ("bf16", "naive", "int8")]
    assert layouts[0]["history_bytes_256k"] == layouts[1]["history_bytes_256k"] == 8 * 2**30
    cap = isolated(root, "v1/core/single_type_kv_cache_manager.py", "SlidingWindowManager", "max_admission_blocks")
    budgets = []
    for layout in layouts[:3]:
        full, sliding, conv = layout["widths"]
        for length, inflight in ((4096, 512), (262912, 2048), (262912, 4096), (262912, 8192)):
            def window(size, width):
                cfg = NS(params=SlidingWindowManager.Params(size))
                return cap(SlidingWindowManager, cfg, width, inflight, length)
            blocks = cdiv(length, full) + 5*window(1024, sliding) + 6*window(4, conv) + 1
            budgets.append(dict(kind=layout["kind"], length=length, in_flight=inflight,
                                blocks=blocks, bytes=blocks*layout["bytes_per_block"]))
    h = 262144
    checks = dict(branch=prefix(hits, h), repeat=prefix(hits, h+512), reset=prefix(hits, h, reset=True),
                  partial=prefix(hits, h-1), full=prefix(hits, h, evict=(0, 65536+64)),
                  sliding=prefix(hits, h, evict=(5, h)), convolution=prefix(hits, h, evict=(11, h)))
    assert checks == dict(branch=h, repeat=h+448, reset=0, partial=h-16384, full=65536,
                          sliding=h-16384, convolution=h-16384), checks
    control = dict(branch=prefix(hits, h, page=32), repeat=prefix(hits, h+512, page=32))
    assert control == dict(branch=h, repeat=h+480)
    return dict(device_execution=False, synthetic=True, builds=identity, script_sha256=sha(__file__),
                layouts=layouts, budgets=budgets, hits=checks, control_hits=control)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, default=source_dir())
    args = cli.parse_args()
    if not __debug__ or args.output.exists():
        raise ValueError("Use assertions and a fresh output")
    save(args.output, run(args.root, args.builds))
