"""Estimate the two-chat cache budget per MI250 die with the pinned managers on CPU."""
import argparse
import ast
from contextlib import nullcontext
import json
from math import ceil
from pathlib import Path
from types import SimpleNamespace as NS

from cdna2 import dspark
from cdna2.backend import MINI_PARITY
from cdna2.io import digest, read
from cdna2.mini_kv_dspark import CHAT_BATCH, CHAT_CONTENDED, CHAT_SLOTS, SHARED_WINDOW
from cdna2.models import DATA, MINI, models
from cdna2.numerics import visits
from cdna2.runtime import source_dir
from cdna2.small_cache import cdiv, isolated
from scripts.dspark_cache_cpu import Group, extract
from scripts.mi210 import rehearse_cohort
from scripts.mini_final import HISTORY, validate


def managers(root, lookup):
    """Keep the real cap and mask methods, including DSpark's call to super()."""
    path = root / "vllm/v1/core/single_type_kv_cache_manager.py"
    module = ast.parse("from __future__ import annotations")
    names = ("SlidingWindowManager", "DFlashSlidingWindowManager")
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            node.body = [n for n in node.body if isinstance(n, ast.FunctionDef)
                         and n.name in ("max_admission_blocks", "reachable_block_mask", "sliding_window_reach",
                                        "find_longest_cache_hit")]
            module.body.append(node)
    env = dict(cdiv=cdiv, SingleTypeKVCacheManager=object,
               resolve_block_hashes=lookup.__globals__["resolve_block_hashes"])
    exec(compile(module, str(path), "exec"), env)
    for name in names:
        env[name].Params = NS
        env[name].supports_fine_grained_hash_lookup = False
    return tuple(env[name] for name in names)


def budget(root, api, batch):
    local, draft = api
    cfg = NS(scheduler_config=NS(max_num_batched_tokens=batch, async_scheduling=True, async_scheduling_depth=2),
             parallel_config=NS(pipeline_parallel_size=1))
    cfg.max_concurrent_batches = isolated(root, "config/vllm.py", "VllmConfig", "max_concurrent_batches")(cfg)
    inflight = isolated(root, "config/vllm.py", "VllmConfig", "max_in_flight_tokens")(cfg)
    # Nine full KV layers per uniform block. The 40 target windows form five
    # groups, 48 conv states form six, and the tail-only draft gets one.
    parts = dict(full=cdiv(SHARED_WINDOW, 32))
    for name, manager, count, size, window in (
            ("sliding", local, 5, 32, 1024), ("conv", local, 6, 8, 4), ("draft", draft, 1, 32, 1024)):
        policy = NS(params=NS(sliding_window=window, extra_retained_tokens=0, num_lookahead_tokens=7,
                              tail_tokens=window + 7 * cfg.max_concurrent_batches,
                              max_in_flight_steps=cfg.max_concurrent_batches))
        parts[name] = count * manager.max_admission_blocks(policy, size, inflight, SHARED_WINDOW)
    return parts


def replay(cases, full, local, draft, lookup):
    """Synthetic resident pages. Use each actual eight-token prefix as part of its hash chain."""
    validate(cases)
    groups, managers, resident = [], [], {}
    pool = NS(hash_block_size=8, null_block=None)
    for cls, size, window, count in ((full, 32, None, 1), (local, 32, 1024, 5),
                                     (local, 8, 4, 6), (draft, 32, 1024, 1)):
        cfg = NS(manager_cls=cls, params=NS(sliding_window=window, extra_retained_tokens=0))
        ids = list(range(len(managers), len(managers) + count))
        groups.append(Group(cfg, size, ids))
        for _ in ids:
            managers.append(NS(block_pool=pool, block_size=size, dcp_world_size=1, retains_longer_hit=False))
    state = NS(kv_cache_config=NS(kv_cache_groups=managers), attention_groups=groups,
               single_type_managers=managers, _cache_hit_alignment_tokens=32)

    def get(key, ids):
        if all((gid, key) in resident for gid in ids):
            return [resident[gid, key] for gid in ids]

    pool.get_cached_block = get
    hits = []
    for lane, case in enumerate(cases):
        chain = []
        for pos in range(0, HISTORY, 8):
            chain.append(digest([chain[-1] if chain else None, case["prompt"][pos:pos+8]]))
        for cfg, size, ids in groups:
            mask = None if cfg.manager_cls is full else cfg.manager_cls.reachable_block_mask(
                0, HISTORY//size, 32, size, cfg, 0, (HISTORY-1, HISTORY))
            for i in range(HISTORY//size):
                if mask is None or mask[i]:
                    for gid in ids:
                        resident[gid, chain[(i+1)*size//8-1]] = lane
        for phase in ("solo", "burst"):
            if phase in case:
                hits.append((lane, chain, len(case[phase])))
    result = []
    for lane, chain, suffix in hits:
        # No suffix has previously been cached.
        tables, hit, _ = lookup(state, chain + [None]*(suffix//8), HISTORY+suffix-1, HISTORY+suffix)
        if hit != HISTORY or any(owner != lane for group in tables for owner in group if owner is not None):
            raise ValueError("Missing or cross-chat cache hit")
        result.append(hit)
    return result


def scheduling(root):
    """Run pinned async admission with live request stand-ins and unconstrained KV."""
    _, scope, _ = rehearse_cohort.scheduler(root)
    scope["record_function_or_nullcontext"] = nullcontext

    def engine():
        s = rehearse_cohort.empty(scope["AsyncScheduler"], scope)
        s.max_num_running_reqs = s.max_num_active_reqs = CHAT_SLOTS
        s.max_model_len = SHARED_WINDOW
        s.max_num_scheduled_tokens = s.scheduler_config.max_num_batched_tokens = CHAT_BATCH
        s.scheduler_config.long_prefill_token_threshold = CHAT_CONTENDED
        s.adaptive_long_prefill_threshold = False
        s._needs_no_more_steps = lambda req: False
        return s

    def add(s, lane):
        req = rehearse_cohort.Request(lane, range(HISTORY), scope["RequestStatus"].WAITING)
        req.num_tokens = req.num_prompt_tokens = req.num_tokens_with_spec = HISTORY
        req.next_decode_eligible_step = req.num_output_placeholders = 0
        req.is_prefill_chunk = True
        req.spec_token_ids = []
        s.add_request(req)
        return req

    s = engine()
    req = add(s, 0)
    steps = 0
    while req.num_computed_tokens < HISTORY:
        batch = s.schedule()
        if batch != {"0": CHAT_BATCH}:
            raise ValueError(f"Unexpected solo fill step {batch}")
        req.num_computed_tokens += batch["0"]
        steps += 1
    req.is_prefill_chunk = False
    req.num_tokens += 1
    req.num_tokens_with_spec = req.num_tokens + 7
    req.spec_token_ids = [1]*7
    add(s, 1)
    mixed = s.schedule()
    s = engine()
    first, second = add(s, 0), add(s, 1)
    concurrent = s.schedule()
    first.num_computed_tokens = second.num_computed_tokens = CHAT_CONTENDED
    running = s.schedule()
    if (mixed != {"0": 8, "1": CHAT_CONTENDED}
            or concurrent != running or concurrent != {"0": CHAT_CONTENDED, "1": CHAT_CONTENDED}):
        raise ValueError(f"Unexpected mixed admission {mixed}, {concurrent}, {running}")
    return dict(solo_steps_per_history=steps, mixed=mixed, concurrent_prefills=concurrent)


def plan(root, cases=None):
    full, _, lookup, _ = extract(root, mixed_pages=True)  # Verifies the pinned tree before extracting code.
    api = managers(root, lookup)
    c = models()[MINI]["config"]["text_config"]
    d = dspark.profile()
    layers = [layer for layer, _ in visits(c)]
    if ((sum(i in c["local_layer_ids"] for i in layers), len(layers), c["num_key_value_heads"], c["head_dim"],
         c["hidden_size"], c["sconv_kernel_size"], c["sliding_window_size"]) != (40, 48, 8, 128, 2304, 4, 1024)
            or (d["num_hidden_layers"], len(d["local_layer_ids"]), d["block_size"]) != (3, 2, 8)):
        raise ValueError("Review Mini block geometry")
    source = (MINI_PARITY / "ops/attention.py").read_text(encoding="utf8")
    if digest(source) != read(DATA / "backend.lock.json")["mini-parity"]["ops/attention.py"]:
        raise ValueError("Review attention scratch calculation")
    row_bytes = 4 * cdiv(SHARED_WINDOW, 64) * (c["num_attention_heads"] // 8) * (c["head_dim"] + 1)
    if CHAT_SLOTS * CHAT_CONTENDED * row_bytes > 2**30:
        raise ValueError("Mixed prefill exceeds one head's scratch limit")
    old = budget(root, api, 4096)
    # Admission uses the configured ceiling even on steps that schedule fewer rows.
    new = budget(root, api, CHAT_BATCH)
    # Invert the published int(max_model_len * pool_blocks / blocks_per_request).
    pool = ceil(550447 * sum(old.values()) / SHARED_WINDOW)
    if int(pool / sum(old.values()) * SHARED_WINDOW) != 550447:
        raise ValueError("Geometry no longer reproduces the recorded MI210 capacity")
    gib = 9 * 32 * 8 * 128 * 2 * 2 / 2**30
    tails = {}
    for interval in (16384, 0):
        pages = 0
        for manager, count, size, window in ((api[0], 5, 32, 1024), (api[0], 6, 8, 4), (api[1], 1, 32, 1024)):
            params = NS(sliding_window=window, extra_retained_tokens=0)
            mask = manager.reachable_block_mask(0, 262144 // size, 32, size, NS(params=params),
                                                interval, (262143, 262144))
            pages += count * sum(mask)
        tails[interval] = CHAT_SLOTS * pages * gib
    histories = CHAT_SLOTS * (HISTORY // 32) * gib
    return dict(estimated=True, chats_per_replica=CHAT_SLOTS, mixed_row_limit=2**30 // row_bytes, batch=CHAT_BATCH,
                mixed_batch_cap=CHAT_CONTENDED*CHAT_SLOTS, scheduling=scheduling(root),
                simulated_resident_hits=replay(cases, full, *api, lookup) if cases is not None else None,
                original_blocks=old, chat_blocks=new, inferred_old_pool_gib=pool*gib,
                active_budget_gib=(CHAT_SLOTS*sum(new.values())+1)*gib, full_histories_gib=histories,
                local_checkpoint_gib=tails, idle_chats_gib=histories + tails[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", type=Path)
    args = cli.parse_args()
    print(json.dumps(plan(source_dir(), read(args.cases) if args.cases else None), indent=2))
