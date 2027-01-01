"""Private TP1 experiment only. Installed via mini_q8_quality in a disposable archive."""

import hashlib

import torch

from scripts.mini_reader_lab import delta, metadata
from vllm_cdna2.io import canonical, read, save


def require(condition, message):
    if not condition:
        raise ValueError(message)


def staged(q, k, v, bias, gate, sinks, out, kw, decode, check):
    """Run both four-KV-head slices with the real request's causal history."""
    n = kw["num_actual_tokens"]
    lengths = kw["cache_seqlens"].tolist()
    require(len(lengths) == 1 and kw["cu_seqlens_q"].tolist() == [0, n], "Expected single request")
    seq = lengths[0]
    past = seq - n
    # In a prefill the shear origin is rounded up to the end of each
    # 128-query tile. Slicing into eights keeps it only with aligned past.
    require(0 < n <= len(q) and 0 <= past and seq <= 4096 and (n == 1 or past % 128 == 0), "Shear")
    require(q.shape[1:] == (24, 128) and k.shape == v.shape and k.shape[2:] == (8, 128), "Heads")
    width = k.size(1)
    count = (seq + width - 1) // width
    ids = kw["block_table"][0, :count].tolist()
    require(len(set(ids)) == count and min(ids) >= 0 and max(ids) < len(k), "Invalid page map")
    index = kw["block_table"][0, :count].long()
    live = torch.cat([x.index_select(0, index) for x in (k, v)], dim=-1).view(-1, 8, 256)
    pages = (seq + 31) // 32
    cache = k.new_zeros((pages, 32, 8, 256))
    cache.view(-1, 8, 256)[:seq].copy_(live[:seq])
    table = index.new_full((1, 128), -1, dtype=torch.int32)
    table[0, :pages] = torch.arange(pages, device=q.device)
    result = out.new_empty((n, 3072))
    receipts = []
    for kv in (0, 4):
        rank = cache[:, :, kv : kv + 4].transpose(1, 2).contiguous()
        keys, values = rank.transpose(1, 2).split(128, dim=-1)
        heads = slice(3 * kv, 3 * kv + 12)
        cols = slice(384 * kv, 384 * kv + 1536)
        for start in range(0, n, 8):
            end = min(start + 8, n)
            size = end - start
            # A singleton view may be contiguous with a TP1 row stride.
            query = q.new_empty((size, 12, 128)).copy_(q[start:end, heads])
            dest = out.new_empty((size, 1536))
            compiled = decode(
                query,
                keys,
                values,
                bias[start : end + 128, heads].contiguous(),
                gate[start:end, cols],
                sinks[start:end, heads],
                dest,
                q8=True,
                block_table=table,
                cache_seqlens=table.new_tensor([past + end]),
                cu_seqlens_q=table.new_tensor([0, size]),
                max_query_len=size,
                num_actual_tokens=size,
                softmax_scale=kw["softmax_scale"],
                is_local=False,
                num_splits=52,
            )
            require(compiled is not None, "Missing Q8v launch")
            receipts.append(check(compiled))
            result[start:end, cols] = dest
    return result, receipts


def replace(out, result, failure):
    native = out[: len(result)]
    require(torch.isfinite(result).all() and torch.isfinite(native).all(), "Nonfinite attention")
    if not torch.equal(native.view(torch.int16), result.view(torch.int16)):
        save(failure, delta(native.float().cpu().numpy(), result.float().cpu().numpy()))
        raise ValueError("Attention differs from Q16")
    native.copy_(result)


def install(model, config, root, *, direct=None):
    from scripts.mini_reader_device import identity
    from vllm_cdna2.models.inkling2.backend import attention
    from vllm_cdna2.models.inkling2_mini import q8_reader

    require(
        config.model_config.enforce_eager
        and config.parallel_config.tensor_parallel_size == 1
        and not config.cache_config.enable_prefix_caching
        and config.speculative_config is None,
        "Expected eager, cache-off, target-only TP1",
    )
    scheduler = config.scheduler_config
    require(
        scheduler.async_scheduling and scheduler.async_scheduling_depth == 2 and scheduler.max_num_seqs == 1,
        "Expected one active request and one step of lookahead",
    )
    save(
        root / "scheduler.json",
        {"depth": scheduler.async_scheduling_depth, "max_seqs": scheduler.max_num_seqs},
    )
    identity()
    control = root / "active.json"
    binaries = {}

    def check(obj):
        if obj not in binaries:
            code = metadata(obj)
            require(
                code["name"] == "_reader_q8v"
                and code["ops"]["v_mfma_f32_16x16x16bf16_1k"] == 48
                and code["vgpr_spill_count"] == code["sgpr_spill_count"] == 0,
                "Q8v binary",
            )
            binaries[obj] = code["sha256"]
            save(root / f"code-{code['sha256']}.json", code)
        return binaries[obj]

    def record(active, **fields):
        with (root / active["run"] / "events.jsonl").open("a") as log:
            log.write(canonical(fields) + "\n")

    def wrap(original, split):
        def reader(q, k, v, bias, gate, sinks, out, **kw):
            original(q, k, v, bias, gate, sinks, out, **kw)
            local = kw["is_local"] if split else kw["window"] != -1
            if local or not control.exists():
                return
            active = read(control)
            n = kw["num_actual_tokens"]
            if not active["teacher"] and not (split and n == 1):
                if active["chat"]:
                    record(active, prefill=n, seq=kw["cache_seqlens"].item())
                return
            hashes = []
            if active["arm"] == "q8":
                failure = root / active["run"] / "difference.json"
                if direct is not None:
                    hashes = direct(q, k, v, bias, gate, sinks, out, kw, failure)
                else:
                    result, hashes = staged(q, k, v, bias, gate, sinks, out, kw, q8_reader.decode, check)
                    replace(out, result, failure)
            require(torch.isfinite(out[:n]).all(), "Nonfinite native attention")
            record(
                active,
                n=n,
                seq=kw["cache_seqlens"].item(),
                launches=len(hashes),
                binaries=hashes if direct else sorted(set(hashes)),
                direct=direct is not None,
                peak=torch.cuda.max_memory_allocated(),
            )

        return reader

    original_logits = model.compute_logits

    def logits(*args, **kwargs):
        y = original_logits(*args, **kwargs)
        if control.exists():
            active = read(control)
            if active["teacher"] and len(y) > 1:
                require(y.ndim == 2 and y.size(1) == model.text_config.unpadded_vocab_size, "Vocabulary")
                for part in y.detach().split(32):
                    require(torch.isfinite(part).all(), "Nonfinite logits")
                    data = part.float().contiguous().cpu().numpy()
                    record(active, rows=len(part), vocab=y.size(1), sha256=hashlib.sha256(data).hexdigest())
        return y

    attention.rel_decode_attention = wrap(attention.rel_decode_attention, True)
    attention.gated_rel_attention = wrap(attention.gated_rel_attention, False)
    model.compute_logits = logits
