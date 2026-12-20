"""Offline estimate for two TP8 replicas, with one attention head group per die.

Reads only pinned local source and metadata. No hardware or checkpoint load.
The model below assumes layer-major uniform pages and enabled hybrid caching.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from vllm_cdna2.catalog import models
from vllm_cdna2.cli.compat import check_release
from vllm_cdna2.layouts import SMALL
from vllm_cdna2.runtime import runtime, source_dir

ROOT = source_dir()
GIB = 1 << 30
INPUT = 262144
OUTPUT = 8192
TP = 8
REPLICAS = 2


def isolated(root, path, cls, method):
    tree = ast.parse((root / "vllm" / path).read_text(encoding="utf8"))
    (owner,) = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    (node,) = (n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method)
    node.decorator_list = []
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), globals(), scope)
    return scope[method]


def cdiv(n, d):
    return (n + d - 1) // d


class SlidingWindowManager:
    @dataclass
    class Params:
        sliding_window: int
        extra_retained_tokens: int = 0


def estimate(root=ROOT):
    check_release(root)
    manager = "v1/core/single_type_kv_cache_manager.py"
    cap = isolated(root, manager, "SlidingWindowManager", "max_admission_blocks")
    batches = isolated(root, "config/vllm.py", "VllmConfig", "max_concurrent_batches")
    inflight = isolated(root, "config/vllm.py", "VllmConfig", "max_in_flight_tokens")
    locked = models()[SMALL]
    c = SimpleNamespace(**locked["config"]["text_config"])
    target = INPUT + OUTPUT
    if (
        target > c.model_max_length
        or c.num_key_value_heads != TP
        or c.swa_num_key_value_heads != TP
        or c.head_dim != c.swa_head_dim
    ):
        raise ValueError("Expected Small's native TP8 geometry")
    local = len(set(c.local_layer_ids))
    full = c.num_hidden_layers - local
    if (local, full) != (40, 8):
        raise ValueError("Cache groups changed")
    # Each group of eight layers shares one block ID. Attention has a single
    # BF16 K/V pair per rank. Convolution packs K, V and two full hidden streams.
    raw_width = 2 * (c.head_dim + c.hidden_size)
    padded_width = 1 << (raw_width - 1).bit_length()
    page = padded_width * 2 * c.sconv_kernel_size
    attention_block = page // (2 * 2 * c.head_dim)
    block = full * page
    if (attention_block, block) != (256, 1 << 20):
        raise ValueError("Recheck layer-major uniform-page assumptions")
    rows = []
    for chunk, asynchronous in [(256, False), (256, True), (512, False), (512, True)]:
        cfg = SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=chunk, async_scheduling=asynchronous, async_scheduling_depth=2
            ),
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        )
        cfg.max_concurrent_batches = batches(cfg)
        tokens = inflight(cfg)

        def window_blocks(window, size):
            params = SlidingWindowManager.Params(window)
            return cap(SlidingWindowManager, SimpleNamespace(params=params), size, tokens, target)

        parts = dict(
            full=cdiv(target, attention_block),
            sliding=local // full * window_blocks(c.sliding_window_size, attention_block),
            convolution=c.num_hidden_layers // full * window_blocks(c.sconv_kernel_size, c.sconv_kernel_size),
        )
        per_request = sum(parts.values())
        for users in (4, 6, 8):
            active = users // REPLICAS
            usable = per_request * active
            rows.append(
                dict(
                    users=users,
                    per_replica=active,
                    chunk=chunk,
                    async_scheduling=asynchronous,
                    in_flight=tokens,
                    blocks_per_request=parts,
                    required_usable_blocks=usable,
                    cache_gib_per_die=usable * block / GIB,
                    including_one_null_block_bytes=(usable + 1) * block,
                )
            )
    return dict(
        measured=False,
        model=SMALL,
        revision=locked["revision"],
        vllm_commit=runtime()["vllm_commit"],
        tp=TP,
        replicas=REPLICAS,
        max_model_len=target,
        input_tokens=INPUT,
        output_budget=OUTPUT,
        layout="BF16, hybrid, layer-major, no draft, independent prompts",
        pool_block_bytes=block,
        rows=rows,
    )


def blocks_per_request(inflight):
    """Independent conservative layer-major calculation, checked against the pin."""
    if inflight not in (256, 512, 1024):
        raise ValueError("Unsupported in-flight token budget")
    return cdiv(INPUT + OUTPUT, 256) + 5 * (cdiv(1023 + inflight, 256) + 1) + 6 * (cdiv(3 + inflight, 4) + 1)


def check_capacity(capacity, users, chunk, asynchronous):
    """Check the initial shared block pool captured by vllm_cdna2.models.inkling2_mini.traffic.instrument."""
    if users not in (1, 2, 3, 4) or chunk not in (256, 512) or type(asynchronous) is not bool:
        raise ValueError("Invalid per-replica serving configuration")
    groups = Counter((g["kind"], g["block"], g["layers"], g["bytes_per_block"]) for g in capacity["groups"])
    expected = Counter(
        {
            ("FullAttentionManager", 256, 8, 1 << 20): 1,
            ("SlidingWindowManager", 256, 8, 1 << 20): 5,
            ("SlidingWindowManager", 4, 8, 1 << 20): 6,
        }
    )
    required = users * blocks_per_request(chunk * (2 if asynchronous else 1))
    if (
        groups != expected
        or capacity["limit"] != INPUT + OUTPUT
        or capacity["sequences"] < users
        or capacity["tokens"] != chunk
        or not required <= capacity["free"] < capacity["blocks"]
    ):
        raise ValueError("Unexpected cache layout, scheduler limits or insufficient free blocks")
    return dict(required=required, free=capacity["free"], spare=capacity["free"] - required)


def replay(users, chunk, asynchronous, usable=None, *, prompt=INPUT, output=OUTPUT):
    """Synthetic interleaved prefill and decode. Exercise reuse and admission.

    Uses one shared pool per replica. IDs are freed only once the previously
    scheduled tokens leave the window. A block has one owner and generation.
    The fair rotation here is a test schedule, not a vLLM performance model.
    """
    if (
        users not in (1, 2, 3, 4)
        or chunk not in (256, 512)
        or type(asynchronous) is not bool
        or not 0 < prompt <= INPUT
        or not 0 < output <= OUTPUT
    ):
        raise ValueError("Unsupported Small pressure case")
    depth = 2 if asynchronous else 1
    required = blocks_per_request(chunk * depth) * users
    usable = required if usable is None else usable
    if usable < required:
        return dict(admitted=False, required=required, available=usable)
    # Block zero is reserved by vLLM. Scramble logical positions by reusing
    # the most recently freed IDs and by rotating the request that runs first.
    free = list(range(1, usable + 1))
    owner = {}
    recycled = seen = high = steps = mixed = 0
    ever_used = set()
    specs = [(256, None)] + [(256, 1023)] * 5 + [(4, 3)] * 6
    pages = [[deque() for _ in specs] for _ in range(users)]
    progress = [0] * users
    previous = [0] * users
    end = prompt + output
    while min(progress) < end:
        pending = progress.copy()
        budget = chunk
        decoding = [u for u in range(users) if prompt <= progress[u] < end]
        for u in decoding:
            pending[u] += 1
            budget -= 1
        for offset in range(users):
            u = (steps + offset) % users
            if progress[u] < prompt and budget:
                size = min(prompt - progress[u], budget)
                pending[u] += size
                budget -= size
        if pending == progress or sum(pending) - sum(progress) > chunk:
            raise ValueError("Scheduler stalled or exceeded the token budget")
        mixed += bool(decoding and chunk - budget > len(decoding))
        for u, target in enumerate(pending):
            if target == progress[u]:
                continue
            settled = previous[u] if asynchronous else progress[u]
            for g, (width, reach) in enumerate(specs):
                row = pages[u][g]
                lo = 0 if reach is None else max(0, settled - reach) // width
                hi = (target - 1) // width
                while row and row[0][0] < lo:
                    logical, slot = row.popleft()
                    if owner.pop(slot) != (u, g, logical):
                        raise ValueError("A live block was overwritten")
                    free.append(slot)
                for logical in range(row[-1][0] + 1 if row else lo, hi + 1):
                    if not free:
                        raise ValueError("Simulated preemption inside the admitted budget")
                    slot = free.pop()
                    if slot == 0 or slot in owner:
                        raise ValueError("Aliased cache block")
                    recycled += slot in ever_used
                    ever_used.add(slot)
                    owner[slot] = (u, g, logical)
                    row.append((logical, slot))
                if row[0][0] != lo or len(row) != hi - lo + 1 or owner[row[-1][1]] != (u, g, hi):
                    raise ValueError("Invalid live block table")
                seen += 1
        high = max(high, len(owner))
        previous, progress = progress, pending
        steps += 1
    if progress != [end] * users or len(owner) + len(free) != usable:
        raise ValueError("Incomplete requests or lost cache blocks")
    return dict(
        admitted=True,
        required=required,
        peak_blocks=high,
        recycled=recycled,
        finished=progress,
        checked_tables=seen,
        steps=steps,
        mixed_steps=mixed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path, default=ROOT)
    args = cli.parse_args()
    report = estimate(args.source)
    for row in report["rows"]:
        inputs = row["per_replica"], row["chunk"], row["async_scheduling"]
        row["simulation"] = replay(*inputs)
        if (
            row["required_usable_blocks"] != row["simulation"]["required"]
            or replay(*inputs, usable=row["required_usable_blocks"] - 1)["admitted"]
        ):
            raise ValueError("Source and simulated admission disagree")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    for row in report["rows"]:
        print(
            row["users"],
            row["chunk"],
            row["async_scheduling"],
            row["in_flight"],
            row["blocks_per_request"],
            row["cache_gib_per_die"],
        )
