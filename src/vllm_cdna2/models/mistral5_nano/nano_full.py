"""Single-MI210 Nano target and optional MTP validation. No network or rental operations."""

import math
import time
from contextlib import nullcontext

from vllm_cdna2.io import sha

# BOS followed by raw Tekken tokens. Do not apply a chat template.
CASES = {
    "english": ("The capital of France is", [1, 2599, 9056, 1398, 10188, 1460]),
    "french": ("La capitale de la France est", [1, 3969, 49938, 1291, 1440, 10188, 1739]),
    "code": ("def add(a, b):", [1, 2884, 2867, 6644, 1044, 1308, 4441]),
    "maths": ("2 + 2 =", [1, 1050, 1677, 1032, 1050, 1354]),
    "json": ('{"name":', [1, 3745, 2061, 1557]),
}
CAP = 8
ATOL = 0.10  # natural log probability of each committed token
LIMIT = (1800, 900, 900, 900)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inventory(model, plan, *, verify):
    names = plan["files"]
    require({p.name for p in model.iterdir()} == {*names, "config.json"}, "Wrong model folder")
    stamps = {}
    for name, info in names.items():
        p = model / name
        st = p.stat()
        require(p.is_file() and not p.is_symlink() and st.st_size == info["size"], "Wrong shard size")
        if verify:
            require(sha(p) == info["sha256"], "Checkpoint digest mismatch")
        stamps[name] = [st.st_size, st.st_mtime_ns, st.st_ino]
    return stamps


def compare(observed, expected, *, cap=CAP):
    require(set(observed) == set(expected) == set(CASES), "Missing case")
    return {name: compare_case(name, observed[name], ref, cap=cap) for name, ref in expected.items()}


def compare_case(name, row, ref, *, cap=CAP):
    ids = ref["tokens"]
    require(
        ids
        and len(ids) <= cap
        and all(type(i) is int and 0 <= i < 262144 for i in ids)
        and 2 not in ids[:-1]
        and (ids[-1] == 2 or len(ids) == cap)
        and row["tokens"] == ids
        and row["finish"] == ref["finish"] == ("stop" if ids[-1] == 2 else "length"),
        "Greedy mismatch: " + name,
    )
    require(len(row["scores"]) == len(ref["scores"]) == len(ids), "Missing log probabilities")
    gaps = [abs(x - y) for x, y in zip(row["scores"], ref["scores"], strict=True)]
    require(all(math.isfinite(x) and x <= ATOL for x in gaps), "Score mismatch: " + name)
    return max(gaps)


def layer_observer(records, *, decisions=CAP):
    """Bounded, opt-in diagnostic for one real, unpadded TP1 target request."""
    from hashlib import sha256

    import torch

    def fingerprint(tensor):
        return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def observe(prefix, kind, streams, routes, cache, meta):
        require(
            1 <= decisions <= 64 and len(records) < 44 * decisions and len(streams) <= 16,
            "Unexpected trace geometry",
        )
        row = dict(
            layer=int(prefix.split(".")[1]),
            residual=[fingerprint(t) for t in streams],
            routes=routes.tolist() if routes is not None else [],
        )
        if kind == "M":
            slots = meta.non_spec_state_indices_tensor
            require(slots is not None and slots.numel() == 1, "Expected a single recurrent slot")
            slot = int(slots.item())
            require(0 < slot < len(cache[0]), "Invalid recurrent slot")
            row.update(conv=fingerprint(cache[0][slot, :3]), memory=fingerprint(cache[1][slot]))
        elif kind == "*":
            slots = meta.slots
            require(len(slots) == len(streams) and bool((slots >= 0).all()), "Invalid KV slots")
            block, offset = slots // cache.p, slots % cache.p
            row["kv"] = fingerprint(cache.kv[block, offset])
            row["keys"] = fingerprint(cache.keys[block, offset])
            row["scales"] = fingerprint(cache.scales[block, offset])
        records.append(row)

    return observe


def generate(engine, prompt, request_id, params, *, profile_out=None, cap=CAP):
    start = time.perf_counter()
    engine.add_request(request_id, {"prompt_token_ids": list(prompt)}, params)
    tokens, scores, times, candidates = [], [], [], []
    finish = None
    profiled = False
    while engine.has_unfinished_requests():
        measure = profile_out is not None and len(tokens) == 1 and not profiled
        if measure:
            from vllm_cdna2.models.mistral5_nano.nano_profile import record_step

            profiled = True
        with record_step(profile_out) if measure else nullcontext():
            rows = engine.step()
        for row in rows:
            require(row.request_id == request_id and list(row.prompt_token_ids) == prompt, "Wrong request")
            (out,) = row.outputs
            require(list(out.token_ids[: len(tokens)]) == tokens, "Changed committed prefix")
            now = time.perf_counter()
            for i in range(len(tokens), len(out.token_ids)):
                token = int(out.token_ids[i])
                tokens.append(token)
                scores.append(float(out.logprobs[i][token].logprob))
                candidates.append(
                    sorted(
                        ((int(k), float(v.logprob)) for k, v in out.logprobs[i].items()),
                        key=lambda pair: (-pair[1], pair[0]),
                    )[:2]
                )
                times.append(now - start)
            if row.finished:
                finish = out.finish_reason
    require(
        finish and tokens and len(tokens) <= cap and (profile_out is None or profiled), "Incomplete request"
    )
    return dict(
        tokens=tokens,
        scores=scores,
        top_two=candidates,
        finish=finish,
        ttft=times[0],
        elapsed=times[-1],
        decode_tps=(len(tokens) - 1) / (times[-1] - times[0]) if times[-1] > times[0] else None,
    )


class NumericalMismatch(ValueError):
    """Only well-formed, complete predictions may take the diagnostic branch."""


def cache_is_zero(tensors):
    """Check every logical entry, including strided views, without a cache-sized temporary."""
    import torch

    # Limit each contiguous copy to 16 MiB (4M FP32 values or fewer).
    # Never flatten or clone the underlying shared storage.
    flags = []
    for tensor in tensors:
        require(
            tensor.dtype in (torch.uint8, torch.bfloat16, torch.float32)
            and tensor.ndim >= 1
            and len(tensor) > 0,
            "Invalid cache tensor",
        )
        per_block = tensor[0].numel()
        require(0 < per_block <= 2**22, "Oversized cache block")
        blocks = (2**22) // per_block
        for chunk in tensor.split(blocks, dim=0):
            # A fresh dense allocation also removes storage offsets and padding.
            flat = chunk.clone(memory_format=torch.contiguous_format)
            flags.append(flat.count_nonzero())
            del flat
    return not torch.stack(flags).any().item()


def clear_state(engine, target, *, draft=None, depth=None):
    import torch

    from vllm_cdna2.models.mistral5_nano.layout import layers

    require(
        not engine.has_unfinished_requests()
        and not target.draft
        and target.tp == 1
        and target.model.observer is None,
        "Cannot reset an active or draft model",
    )
    if depth is None:
        depth = int(draft is not None)
    require(
        type(depth) is int and depth in (0, 1, 2, 3) and bool(depth) == (draft is not None),
        "Invalid draft cache depth",
    )
    expected = {str(i): kind for i, kind, _ in layers() if kind != "-"}
    require(len(expected) == 40 and set(target.cache_layers) == set(expected), "Missing cache layers")
    tensors = []
    for index, kind in expected.items():
        pool = target.cache_layers[index].pool()
        if kind == "M":
            conv, memory = pool
            require(
                conv.shape[1:] == (3 + depth, 16896)
                and memory.shape[1:] == (24, 64, 128)
                and conv.dtype == torch.bfloat16
                and memory.dtype == torch.float32,
                "Invalid recurrent cache",
            )
            tensors.extend(pool)
        else:
            require(
                not pool.draft and pool.cache.dtype == torch.uint8 and pool.cache.shape[-1] == 660,
                "Invalid sparse cache",
            )
            tensors.append(pool.cache)
    require(len(tensors) == 72 and all(t.is_cuda and len(t) for t in tensors), "Missing device cache")
    if draft is not None:
        require(draft.is_draft_layer, "Missing MTP cache")
        pool = draft.pool()
        require(pool.draft and pool.cache.is_cuda and pool.cache.shape[-1] == 1156, "Invalid draft cache")
        tensors.append(pool.cache)
    with torch.inference_mode():
        torch.cuda.synchronize()
        for t in tensors:
            t.zero_()
        require(cache_is_zero(tensors), "Dirty target cache")
    return len(tensors)
