"""Bounded, unqualified load experiments. Run separately from the accuracy queue."""

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

from vllm_cdna2 import serve, telemetry
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.io import append, digest, read, rows, save


def instrument():
    """Only in the disposable diagnostic server. Observe the actual shared block pool."""
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    out = Path(os.environ["VLLM_CDNA2_EVIDENCE_DIR"])
    init, schedule = Scheduler.__init__, Scheduler.schedule
    evict = BlockPool._maybe_evict_cached_block
    allocate = GPUModelRunner.initialize_kv_cache
    evictions = 0

    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        cfg = self.kv_cache_config
        save(
            out / "capacity.json",
            dict(
                blocks=cfg.num_blocks,
                limit=self.max_model_len,
                free=self.kv_cache_manager.block_pool.get_num_free_blocks(),
                sequences=self.max_num_running_reqs,
                tokens=self.max_num_scheduled_tokens,
                groups=[
                    dict(
                        block=g.block_size,
                        layers=len(g.layer_names),
                        bytes_per_block=g.page_size_bytes,
                        kind=g.manager_cls.__name__,
                        usable_single_group=min(self.max_model_len, cfg.num_blocks * g.block_size),
                    )
                    for g in cfg.kv_cache_groups
                ],
            ),
        )

    def memory(self, *args, **kwargs):
        import torch

        result = allocate(self, *args, **kwargs)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        save(
            out / f"reserved-{rank}.json",
            dict(
                rank=rank,
                reserved=torch.cuda.memory_reserved(),
                device=torch.cuda.get_device_name(),
                free=torch.cuda.mem_get_info()[0],
            ),
        )
        return result

    def track(self, *args, **kwargs):
        nonlocal evictions
        changed = evict(self, *args, **kwargs)
        evictions += int(changed)
        return changed

    def step(self, *args, **kwargs):
        result = schedule(self, *args, **kwargs)
        if result.num_scheduled_tokens or result.preempted_req_ids:
            cached = result.scheduled_cached_reqs
            starts = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
            starts.update({r.req_id: r.num_computed_tokens for r in result.scheduled_new_reqs})
            record = dict(
                tokens=result.num_scheduled_tokens,
                starts=starts,
                evictions=evictions,
                # vLLM 0.35 stores prompt IDs in an array-backed TokenBuffer.
                new={r.req_id: digest(list(r.prompt_token_ids)) for r in result.scheduled_new_reqs},
                free=self.kv_cache_manager.block_pool.get_num_free_blocks(),
                preempted=sorted(result.preempted_req_ids or ()),
            )
            # Avoid an fsync per decode step in this diagnostic.
            from vllm_cdna2.io import canonical

            with (out / "schedule.jsonl").open("a", encoding="utf8") as f:
                f.write(canonical(record) + "\n")
        return result

    Scheduler.__init__, Scheduler.schedule = setup, step
    BlockPool._maybe_evict_cached_block = track
    GPUModelRunner.initialize_kv_cache = memory


def fits(capacity, lengths):
    if not capacity.get("groups") or len(lengths) > capacity["sequences"] or max(lengths) > capacity["limit"]:
        return False
    # Conservative upper bound ignoring sliding-window reuse. Groups share one pool.
    return sum(math.ceil(n / g["block"]) for n in lengths for g in capacity["groups"]) <= capacity["free"]


def prompt(length, slot):
    seed = serve.prompt_tokens(f" Station {slot} measured the temperature near the river.")
    return [151 + slot] + (seed * math.ceil(length / len(seed)))[: length - 1]


def replay(control, mixed, steps, memory):
    if len(control) != 2 or len(mixed) != 4 or not steps or not memory:
        raise ValueError("Missing traffic, scheduling or memory telemetry")
    if (
        any(
            not isinstance(m, dict) or m.get("samples", 0) < 1 or not m.get("sampled_peak_bytes")
            for m in memory
        )
        or len({r["prompt_id"] for r in mixed}) != 4
    ):
        raise ValueError("Duplicate or restarted stream")
    for r in control + mixed:
        times = r["event_times"]
        if (
            not r["start"] < r["first"] < r["last"] <= r["end"]
            or not all(math.isfinite(t) for t in times)
            or r["input_tokens"] != len(r["prompt_token_ids"])
            or r["output_tokens"] != len(r["output_token_ids"])
            or not r["output_tokens"]
            or r.get("error")
            or r.get("restarted")
            or r["status"] != "pass"
            or not r["done"]
            or r["finish_reason"] != "length"
            or len(times) < 2
            or times != sorted(times)
            or times[0] != r["first"]
            or times[-1] != r["last"]
            or r["end"] - r["start"] > 120
            or max(b - a for a, b in zip(times, times[1:])) > 15
        ):
            raise ValueError("Interrupted, timed out or starved request")
    for a, b in zip(control, mixed[:2], strict=True):
        if any(a[k] != b[k] for k in ("prompt_id", "prompt_token_ids", "output_token_ids")):
            raise ValueError("Decode control parity failed")
    if not (
        max(r["first"] for r in mixed[:2])
        < mixed[2]["start"]
        < mixed[3]["start"]
        < min(r["last"] for r in mixed[:2])
    ):
        raise ValueError("No streaming overlap")
    identities, ends = {}, {}
    overlap = set()
    for s in steps:
        if s["preempted"] or s["evictions"]:
            raise ValueError("Preemption or eviction")
        for name, key in s["new"].items():
            if name in identities or key in identities.values():
                raise ValueError("Restarted or duplicate request")
            identities[name] = key
        active = set()
        for name, count in s["tokens"].items():
            if s["starts"][name] != ends.get(name, 0):
                raise ValueError("Scheduling gap or recomputation")
            ends[name] = s["starts"][name] + count
            active.add(identities[name])
        if all(digest(r["prompt_token_ids"]) in active for r in mixed[:2]):
            overlap.update(active)
    for r in mixed:
        key = digest(r["prompt_token_ids"])
        if key not in overlap or ends.get(next((n for n, k in identities.items() if k == key), None)) != (
            len(r["prompt_token_ids"]) + len(r["output_token_ids"]) - 1
        ):
            raise ValueError("Missing scheduler overlap or incomplete coverage")
    return dict(
        uninterrupted=True,
        preemptions=0,
        evictions=0,
        recomputed=0,
        min_free_blocks=min(s["free"] for s in steps),
        peak=memory,
    )


def mixed_load(out, capacity):
    specs = [
        (prompt(n, i), size, str(i))
        for i, (n, size) in enumerate([(1024, 256), (1024, 256), (128, 16), (3072, 16)])
    ]
    if not fits(capacity, [len(p) + n for p, n, _ in specs]):
        return {"status": "skipped", "reason": "insufficient calculated capacity"}
    deadline = time.monotonic() + 120

    def batch(mixed):
        events = [Event(), Event()]

        def stream(i):
            def progress(count):
                if i < 2 and count >= 4:
                    events[i].set()

            row = serve.stream_request(*specs[i], progress=progress, deadline=deadline)
            if row["output_tokens"] != specs[i][1] or row["prompt_token_ids"] != specs[i][0]:
                raise ValueError("Changed prompt or truncated output")
            row["gaps"] = [b - a for a, b in zip(row["event_times"], row["event_times"][1:])]
            append(out / ("mixed.jsonl" if mixed else "control.jsonl"), row)
            return row

        with ThreadPoolExecutor(4) as pool:
            pending = [pool.submit(stream, i) for i in range(2)]
            if mixed:
                if not all(e.wait(15) for e in events):
                    raise TimeoutError("No observed decode progress")
                for i in (2, 3):
                    time.sleep(0.1)
                    pending.append(pool.submit(stream, i))
            return [f.result() for f in pending]

    control = batch(False)
    log = out / "schedule.jsonl"
    start = len(rows(log))
    mixed = batch(True)
    return replay(control, mixed, rows(log)[start:], telemetry.summarize(rows(out / "hbm.jsonl")))


def curve(out, capacity, trials):
    from vllm_cdna2.cli.report import request_metrics

    result = []
    for length, size in [(1024, n) for n in serve.CURVE_CONCURRENCY] + [
        (n, c) for n in (128, 3840) for c in (1, 4)
    ]:
        if not fits(capacity, [length + 128] * size):
            result.append(dict(input_tokens=length, concurrency=size, status="skipped"))
            continue
        seeds = [prompt(length, i) for i in range(size)]
        batch = []
        log = out / "logs/server.log"
        start = log.stat().st_size
        for block in range(-1, trials):
            barrier = Barrier(size, timeout=10)

            def run(i):
                barrier.wait()
                row = serve.stream_request(seeds[i], 128, f"{length}-{block}-{i}")
                return dict(row, block=block, concurrency=size, engine=0)

            with ThreadPoolExecutor(size) as pool:
                for row in pool.map(run, range(size)):
                    append(out / ("first-use.jsonl" if block < 0 else "requests.jsonl"), row)
                    if block >= 0:
                        batch.append(row)
        counts = serve.graph_counts(log.read_bytes()[start:].decode(errors="replace"))
        info = request_metrics(batch)[0]
        if info["incomplete_cohorts"] == 0:
            info.update(
                user_tps=[1 / r["tpot_s"] for r in batch],
                user_tpot_s=[r["tpot_s"] for r in batch],
                user_ttft_s=[r["ttft_s"] for r in batch],
            )
        result.append(dict(info, graph_counts=counts))
        save(out / "curve.json", result)
    return result


def experiment(args):
    from vllm_cdna2.models.inkling2_mini.spec_bench import memory
    from vllm_cdna2.runtime import build_identity

    if checkpoint_check(args.checkpoint, hash_weights=True):
        raise ValueError("Require verified local Mini")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    trial = dict(
        runtime="plugin",
        tp=args.tp,
        mode="decode-graph",
        prefix_cache=False,
        traffic=True,
        concurrent_users=[n for n in serve.CURVE_CONCURRENCY if n > 2],
        checkpoint=str(args.checkpoint),
        shape=model_shape(models()[MINI]),
        **build_identity(),
    )
    save(out / "config.json", trial)
    save(out / "result.json", dict(diagnostic=True, status="interrupted"))
    with serve.serving(trial, out), memory(out):
        capacity = read(out / "capacity.json")
        reserved = [read(out / f"reserved-{rank}.json") for rank in range(args.tp)]
        if len({r["device"] for r in reserved}) != 1:
            raise ValueError("Refusing to combine different accelerator products")
        data = mixed_load(out, capacity) if args.action == "mixed" else curve(out, capacity, args.trials)
    save(
        out / "result.json",
        dict(
            diagnostic=True, data=data, reserved=reserved, memory=telemetry.summarize(rows(out / "hbm.jsonl"))
        ),
    )
