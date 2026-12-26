"""Eager four-request checks before enabling graph or speculation experiments."""

from hashlib import sha256

from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require

NAMES = ("english", "code", "french", "maths")


def drain_refill(engine, expected, names):
    """Cancel live peers, let the survivor decode, then admit three distinct requests."""
    live = {}
    finished = set()

    def add(name, tag):
        rid = f"{tag}-{name}"
        live[rid] = name
        engine.add_request(
            rid, {"prompt_token_ids": CASES[name][1].copy()}, worker.sampling(len(expected[name]["tokens"]))
        )

    def step():
        seen = {}
        for row in engine.step():
            require(row.request_id in live, "Unexpected or cancelled output")
            name = live[row.request_id]
            (out,) = row.outputs
            tokens = list(out.token_ids)
            require(
                list(row.prompt_token_ids) == CASES[name][1]
                and tokens == expected[name]["tokens"][: len(tokens)],
                "Refill isolation",
            )
            seen[row.request_id] = len(tokens)
            if row.finished:
                scores = [float(out.logprobs[i][v].logprob) for i, v in enumerate(tokens)]
                q.check_pair(dict(tokens=tokens, scores=scores, finish=out.finish_reason), expected[name])
                finished.add(live.pop(row.request_id))
        return seen

    for name in names:
        add(name, "start")
    for _ in range(32):
        seen = step()
        if len(live) == len(seen) == 4 and min(seen.values()) >= 4:
            break
    else:
        raise ValueError("Missing four live requests")
    keep = "start-english"
    cancelled = [k for k in live if k != keep]
    engine.abort_request(cancelled)
    for k in cancelled:
        del live[k]
    last = seen[keep]
    for _ in range(4):
        now = step()
        require(now.get(keep, 0) > last and keep in live, "Drain failed")
        last = now[keep]
    for name in reversed(names):
        if name != "english":
            add(name, "refill")
    overlap = False
    for _ in range(256):
        if not engine.has_unfinished_requests():
            break
        now = step()
        overlap |= len(now) == 4 and min(now.values()) > 0
    require(
        overlap and not live and not engine.has_unfinished_requests() and finished == set(names),
        "Refill failed",
    )
    return dict(cancelled=len(cancelled), completed=sorted(finished), overlap=overlap)


def accounting(target, torch, *, engine):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    cache = 0
    for layer in target.cache_layers.values():
        pool = layer.pool()
        cache += sum(
            t.numel() * t.element_size() for t in ((pool.cache,) if hasattr(pool, "cache") else pool)
        )
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    # Layer tensors can span an extensible virtual reservation. Their summed
    # logical bytes do not measure committed physical memory.
    runner = engine.model_executor.driver_worker.worker.model_runner
    mapped = runner.extensible_kv_cache
    require(
        0 < cache and 0 < peak <= reserved <= total and free > 0 and mapped is not None,
        "Invalid memory accounting",
    )
    physical = mapped.physical_bytes
    require(0 < physical <= total - free and mapped.num_committed_blocks > 0, "Invalid committed cache")
    return dict(
        logical_view_bytes=cache,
        mapped_cache_bytes=physical,
        committed_blocks=mapped.num_committed_blocks,
        peak_bytes=peak,
        peak_reserved=reserved,
        free_bytes=free,
        total_bytes=total,
        allocator_slack=torch.cuda.memory_reserved() - torch.cuda.memory_allocated(),
        transient_high_water=max(0, peak - torch.cuda.memory_allocated()),
    )


def state_observer(records, users):
    """Fingerprint final live rows of an unpadded eager decode step by layer."""
    import torch

    def observe(prefix, kind, streams, routes, pool, meta):
        if kind == "-" or len(streams) != users:
            return
        if kind == "M":
            require(meta.spec_state_indices_tensor is None and not meta.num_prefills, "Expected decode state")
            slots = meta.non_spec_state_indices_tensor.tolist()
            require(all(0 < i < len(pool[0]) for i in slots), "Invalid recurrent slot")
        else:
            slots = meta.slots.tolist()
            require(all(0 <= i < len(pool.cache) * pool.p for i in slots), "Invalid KV slot")
        require(len(slots) == len(set(slots)) == users, "Aliased cache slots")
        hashes = []
        for j, slot in enumerate(slots):
            if kind == "M":
                values = (pool[0][slot], pool[1][slot])
            else:
                page, offset = divmod(slot, pool.p)
                values = (pool.keys[page, offset], pool.scales[page, offset], pool.kv[page, offset])
            h = sha256()
            for v in (streams[j], *values):
                h.update(v.reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())
            if routes is not None:
                h.update(routes[j].contiguous().view(torch.uint8).cpu().numpy().tobytes())
            hashes.append(h.hexdigest())
        records.setdefault(prefix, []).append(hashes)

    return observe


def compare_states(serial, batch, steps=7):
    require(
        len(serial) == 4 and len(batch) == 40 and all(set(one) == set(batch) for one in serial),
        "Missing layers",
    )
    for layer, frames in batch.items():
        require(
            len(frames) == steps and all(len(one[layer]) == steps for one in serial), "Missing decode step"
        )
        require(
            all(len(frame) == 4 for frame in frames)
            and all(len(frame) == 1 for one in serial for frame in one[layer]),
            "Invalid state row count",
        )
    # A scheduler may reorder users between steps. Within a step the same
    # row must match one solo request across *all* layers, even if individual
    # layers happen to have identical fingerprints for multiple requests.
    for i in range(steps):
        actual = [tuple(batch[layer][i][row] for layer in batch) for row in range(4)]
        expected = [tuple(one[layer][i][0] for layer in batch) for one in serial]
        require(sorted(actual) == sorted(expected), f"State drift at step {i}")


def capacity_prompts():
    """Distinct real token histories with 128 decode positions left at 4K."""
    cycle = q.boundaries()[1:]
    prompts = {}
    for name in NAMES:
        # Keep the first history identical to the M2.43 sustained control.
        prefix = [] if name == NAMES[0] else CASES[name][1][1:]
        prompts[name] = [1] + prefix + cycle[: 3967 - len(prefix)]
    require(len({tuple(ids) for ids in prompts.values()}) == 4, "Duplicate capacity histories")
    return prompts


def timed_overlap(engine, prompts, expected, tag, *, clock, capacity=False):
    """Measure a scored burst from submission to host delivery, including queueing."""
    require(len(prompts) in (1, 2, 4) and not engine.has_unfinished_requests(), "Invalid burst")
    if capacity:
        require(
            prompts == capacity_prompts()
            and set(expected) == set(prompts)
            and all(len(row["tokens"]) == 128 and row["finish"] == "length" for row in expected.values()),
            "Expected four complete 3968 + 128 controls",
        )
    names = {f"{tag}-{name}": name for name in prompts}
    stamps = {name: [] for name in prompts}
    rows = {}
    overlap = False
    start = clock()
    for rid, name in names.items():
        params = (
            worker.sampling(128, ignore_eos=True)
            if capacity
            else worker.sampling(len(expected[name]["tokens"]))
        )
        engine.add_request(rid, {"prompt_token_ids": prompts[name].copy()}, params)
    while engine.has_unfinished_requests():
        batch = engine.step()
        now = clock()
        overlap |= len({r.request_id for r in batch if r.outputs[0].token_ids}) == len(names)
        for reply in batch:
            name = names[reply.request_id]
            (out,) = reply.outputs
            if not out.token_ids:
                require(not reply.finished, "Unexpected empty completion")
                continue
            require(
                name not in rows and len(out.token_ids) == len(stamps[name]) + 1, "Expected one new token"
            )
            stamps[name].append(now)
            if reply.finished:
                rows[name] = reply
    require(overlap and rows.keys() == prompts.keys(), "Missing joint progress")
    metrics = {}
    for name, reply in rows.items():
        require(list(reply.prompt_token_ids) == prompts[name], "Wrong input")
        (out,) = reply.outputs
        ids = list(out.token_ids)
        q.check_pair(
            dict(
                tokens=ids,
                finish=out.finish_reason,
                scores=[float(d[t].logprob) for d, t in zip(out.logprobs, ids, strict=True)],
            ),
            expected[name],
        )
        times = stamps[name]
        require(len(times) > 1 and times[-1] > times[0] >= start, "Missing decode interval")
        metrics[name] = dict(
            ttft=times[0] - start, decode_tps=(len(times) - 1) / (times[-1] - times[0]), tokens=len(times)
        )
    elapsed = max(t[-1] for t in stamps.values()) - start
    return dict(users=metrics, elapsed=elapsed, output_tps=sum(map(len, stamps.values())) / elapsed)
