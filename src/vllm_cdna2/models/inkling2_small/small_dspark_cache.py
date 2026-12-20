"""Small TP8 draft-aware cache sizing and synthetic 256K rollback replay."""

from __future__ import annotations

import argparse
import ast
import logging
import math
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2.dspark import SMALL, profile, shapes
from vllm_cdna2.models.inkling2_small.small_cache import (
    GIB,
    INPUT,
    OUTPUT,
    ROOT,
    TP,
    cdiv,
    estimate,
    isolated,
)
from vllm_cdna2.models.inkling2_small.small_weights import inspect_headers


def grouped(root):
    """Execute the pinned layer grouping code over explicit mock manager policies."""
    path = root / "vllm/v1/core/kv_cache_planning.py"
    tree = ast.parse(path.read_bytes())
    names = {"can_share_block_table", "_bucket_layers", "_get_kv_cache_groups_uniform_page_size"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]

    class Full:
        @staticmethod
        def can_share_block_table(specs):
            return True

    class Window(Full):
        pass

    env = dict(
        logger=logging.getLogger(__name__),
        SlidingWindowManager=Window,
        cdiv=cdiv,
        KVCacheGroup=NS(from_layers=lambda x: list(x)),
    )
    exec(compile(tree, str(path), "exec"), env)
    layers = {}
    c = profile(SMALL)
    if c["local_layer_ids"] != [0, 1, 3, 4] or c["num_key_value_heads"] != TP:
        raise ValueError("Unexpected draft cache topology")
    for kind, count, window, block in [
        ("full", 8, None, 256),
        ("local", 40, 1024, 256),
        ("conv", 48, 4, 4),
        ("dfull", 1, None, 256),
        ("dlocal", 4, 1024, 256),
    ]:
        cls = Full if window is None else Window
        for i in range(count):
            layers[f"{kind}.{i}"] = NS(
                spec=NS(block_size=block, dcp_sharded=False),
                manager_config=(cls, window),
                manager_cls=cls,
                is_draft=kind.startswith("d"),
            )
    groups = env["_get_kv_cache_groups_uniform_page_size"](layers)
    policies = [(layers[g[0]].spec.block_size, layers[g[0]].manager_config[1]) for g in groups]
    if policies != [(256, None)] + [(256, 1024)] * 5 + [(4, 4)] * 6 or max(map(len, groups)) != 9:
        raise ValueError("Review Small's hybrid cache layout")
    return groups


def draft_bytes():
    """Count tensor placement for the replicated head and sharded dense layers."""
    c = profile(SMALL)
    total = 0
    for name, shape in shapes(c).items():
        split = name.startswith("layers.") and "_proj" in name
        if split and math.prod(shape) % TP:
            raise ValueError("Nonuniform projection")
        total += 2 * math.prod(shape) // (TP if split else 1)
    # The embedding and readout are shared. Include folded readout map and bias,
    # FP32 recurrent bias and the duplicate BF16 mixing coefficients.
    folded = 2 * (c["padded_vocab_size"] // TP) * (c["markov_rank"] + 1)
    return total + folded + 4 * 3 * c["markov_rank"] + 2 * math.prod(shapes(c)["fuse_weight"])


def allowance(inflight, lookahead=8):
    return (
        cdiv(INPUT + OUTPUT, 256)
        + 5 * (cdiv(1023 + inflight + lookahead, 256) + 1)
        + (6 * (cdiv(3 + inflight + lookahead, 4) + 1))
    )


def simulate(users, chunk, asynchronous, *, prompt=INPUT, output=OUTPUT, available=None):
    """Replay one replica. Synthetic round-robin prefill then mixed speculative decode.

    Each group owns its own physical blocks in the common pool. Token tags model
    target and draft contents separately. A rejected suffix never counts as a
    committed row, even when the corresponding page stays allocated.
    """
    if (
        users not in (2, 3, 4)
        or chunk not in (256, 512)
        or type(asynchronous) is not bool
        or not 0 < prompt <= INPUT
        or not 0 < output <= OUTPUT
    ):
        raise ValueError("Unexpected pressure case")
    required = users * allowance(chunk * (1 + asynchronous))
    if available is None:
        available = required
    if available < required:
        return dict(admitted=False, required=required)
    free = list(range(1, available + 1))
    owners, recycled = {}, set()
    used, peak, reuse = set(), 0, 0
    specs = [(256, None)] + [(256, 1024)] * 5 + [(4, 4)] * 6
    pages = [[deque() for _ in specs] for _ in range(users)]
    pos, previous = [0] * users, [0] * users
    end = prompt + output
    hist = [0] * 8
    rejects = rewrites = steps = 0

    def reserve(u, extent):
        nonlocal peak, reuse
        settled = previous[u] if asynchronous else pos[u]
        for g, (width, window) in enumerate(specs):
            row = pages[u][g]
            lo = 0 if window is None else max(0, settled - window + 1) // width
            hi = (extent - 1) // width
            while row and row[0][0] < lo:
                logical, slot = row.popleft()
                if owners.pop(slot) != (u, g, logical):
                    raise ValueError("Stale page")
                free.append(slot)
            for logical in range(row[-1][0] + 1 if row else lo, hi + 1):
                if not free:
                    raise ValueError("Preemption")
                slot = free.pop()
                if slot in owners or not slot:
                    raise ValueError("Aliased or null block")
                if slot in used:
                    recycled.add(slot)
                    reuse += 1
                used.add(slot)
                owners[slot] = (u, g, logical)
                row.append((logical, slot))
            if row[0][0] != lo or row[-1][0] < hi or len(row) != row[-1][0] - lo + 1:
                raise ValueError("Gap in live window")
        peak = max(peak, len(owners))

    # Rotate full prompt chunks through every client in this replica.
    while min(pos) < prompt:
        u = steps % users
        new = min(prompt, pos[u] + chunk)
        reserve(u, min(end, new + 8))
        previous[u], pos[u] = pos[u], new
        steps += 1
    # Use a compact tagged representation of each layer group's written rows.
    # g=0 holds both full owners. Draft-local layers occupy groups 1..4.
    tags = {}
    rounds = 0
    while min(pos) < end:
        for u in range(users):
            start = pos[u]
            if start == end:
                continue
            count = min(8, end - start)
            reserve(u, min(end, start + count + 8))
            accept = min(count - 1, (rounds + u) % 8)
            hist[accept] += 1
            finish = start + 1 + accept
            rejects += count - 1 - accept
            for g, (width, window) in enumerate(specs):
                row = pages[u][g]
                for token in range(max(prompt, start - (window or 2) + 1, start - 8), start + count):
                    block, col = divmod(token, width)
                    logical, slot = row[block - row[0][0]]
                    if logical != block or owners[slot] != (u, g, block):
                        raise ValueError("Wrong cache owner")
                    for branch in ("target", "draft") if g <= 4 else ("target",):
                        key = slot, col, branch
                        value = (u, g, token)
                        if token < start:
                            if tags.get(key) != value:
                                raise ValueError("Rejected or stale row became visible")
                            continue
                        if tags.get(key) == ("reject", *value):
                            rewrites += 1
                        tags[key] = value if token < finish else ("reject", *value)
            previous[u], pos[u] = start, finish
        steps += 1
        rounds += 1
    if len(owners) + len(free) != available or pos != [end] * users or rewrites != rejects * (len(specs) + 5):
        raise ValueError("Incomplete rollback or cache accounting")
    return dict(
        admitted=True,
        required=required,
        peak_blocks=peak,
        reused_blocks=reuse,
        distinct_recycled=len(recycled),
        finished=pos,
        accepted_histogram=hist,
        rejected_tokens=rejects,
        rewritten_group_rows=rewrites,
        steps=steps,
    )


def exercise(root, headers):
    ordinary = estimate(root)  # verifies the source release before isolating planner methods
    groups = grouped(root)
    look = "v1/worker/gpu/spec_decode/dflash/config.py"
    queries, ahead = [
        isolated(root, look, "DFlashSpeculatorConfig", k)
        for k in ("num_query_tokens", "num_lookahead_tokens")
    ]
    cfg = NS(num_speculative_tokens=7, sample_from_anchor=False, num_scheduled_spec_tokens=7)
    cfg.num_query_tokens = queries(cfg)
    margin = ahead(cfg)
    if margin != 8:
        raise ValueError("Review lookahead")
    block = ordinary["pool_block_bytes"] // 8 * max(map(len, groups))
    primary = inspect_headers(headers)["text_weight_bytes_per_die"]
    extra = draft_bytes()
    rows = []
    for row in ordinary["rows"]:
        users = row["per_replica"]
        args = (users, row["chunk"], row["async_scheduling"])
        count = users * allowance(row["in_flight"], margin)
        base = row["required_usable_blocks"]
        if base != users * allowance(row["in_flight"], 0):
            raise ValueError("Admission rules changed")
        replay = simulate(*args)
        if replay["required"] != count or simulate(*args, available=count - 1)["admitted"]:
            raise ValueError("Bad synthetic admission")
        cache = (count + 1) * block
        taps = row["chunk"] * 8 * 4608 * 2
        total = primary + extra + cache + taps
        rows.append(
            dict(
                users=row["users"],
                chunk=row["chunk"],
                asynchronous=row["async_scheduling"],
                ordinary_cache_bytes=row["including_one_null_block_bytes"],
                cache_bytes=cache,
                draft_capture_buffer=taps,
                weights_cache_capture_gib=total / GIB,
                headroom_at_92_percent_gib=64 * 0.92 - total / GIB,
                stock_cap_without_lookahead=base,
                conservative_extra_blocks=count - base,
                simulation=replay,
            )
        )
    return dict(
        measured=False,
        qualified=False,
        layout="hybrid layer-major, BF16, no prefix sharing",
        block_bytes=block,
        groups=groups,
        target_bytes_per_rank=primary,
        draft_bytes_per_rank=extra,
        lookahead=margin,
        vllm_commit=ordinary["vllm_commit"],
        prompt=INPUT,
        output=OUTPUT,
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("headers", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new report")
    save(args.output, exercise(args.source, args.headers))
