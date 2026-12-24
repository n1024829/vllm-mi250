"""Worker-only hooks for the fixed 128 + 16 comparison. No persistent backend edits."""

import os


def teacher_tile_enabled():
    if os.getenv("VLLM_CDNA2_TEACHER_TILE_DIAGNOSTIC") != "1":
        return False
    if (
        os.getenv("VLLM_CDNA2_PROFILE") != "untuned"
        or os.getenv("VLLM_CDNA2_UNSPLIT_DIAGNOSTIC") != "1"
        or os.getenv("VLLM_CDNA2_LAYER_DIAGNOSTIC") != "1"
    ):
        raise ValueError("Expected an unsplit untuned Mini trace")
    return True


def teacher_geometry(kwargs):
    # Only change the grid and BLOCK_M. The actual query count, offsets,
    # cache lengths, relative bias and request history must remain intact.
    if kwargs.get("max_seqlen_q") != 1 or kwargs.get("num_actual_tokens") != 1:
        raise ValueError("Expected one unsplit Mini query")
    return dict(kwargs, max_seqlen_q=144)


def verify_teacher_tile(details):
    visits = [(i, 0) for i in range(6)] + [(i, p) for p in range(3) for i in range(6, 18)]
    visits += [(i, 0) for i in range(18, 24)]
    records = [d for d in details if d["stage"] == "query_bound"]
    if [(d["layer"], d["loop_pass"]) for d in records] != visits or any(
        [(r["position"], r["incremental"], r["prefill"]) for r in d["rows"]]
        != [(p, 144, 144) for p in range(2, 17)]
        for d in records
    ):
        raise ValueError("Incomplete teacher tile evidence")


def install(current, observe, directory, *, unsplit=False):
    import torch

    from vllm_cdna2.kernels.common.attention import attention as ops
    from vllm_cdna2.models.inkling2.backend import attention, sconv

    teacher_tile = teacher_tile_enabled()
    if unsplit:
        # Only the target in this diagnostic worker. DSpark retains its own planner.
        attention.plan_target_decode_attention = lambda *args, **kwargs: 0

    by_layer = {}
    decode_splits = {}
    launch = ops._launch

    def trace_launch(*args, **kwargs):
        out, lse = launch(*args, **kwargs)
        layer = current.get("layer")
        if teacher_tile and layer is not None and current["positions"].numel() in (1, 144):
            positions = current["positions"]
            if args[4] is None or args[5] is None or args[9] != 144:
                raise ValueError("Unexpected split or query bound")
            observe(
                "query_bound",
                positions.new_full((positions.numel(), 1), args[9], dtype=torch.int32),
                detail=True,
            )
        if layer in (0, 5) and current["positions"].numel() in (1, 144):
            key = layer, current.get("pass", 0)
            partials = by_layer.setdefault(key, {})
            n = len(current["positions"])
            count = len(out) // n
            o = out.reshape(count, n, *out.shape[1:]).transpose(0, 1)
            masses = lse.T.reshape(count, n, -1).transpose(0, 1)
            if n == 1:
                # The parity reader emits logical tiles even with one physical split.
                # The stock prefill entry point supplies output buffers directly.
                splits = kwargs.get("num_splits", 0)
                if decode_splits.setdefault(key, splits) != splits:
                    raise ValueError("Mini decode split count changed during capture")
                # Copy before the fused combine. Save the raw partials, including empty splits.
                for name, tensor in (("partial", o), ("log2_lse", masses)):
                    if name not in partials:
                        partials[name] = tensor.new_empty((16, *tensor.shape[1:]))
                    partials[name].index_copy_(0, current["positions"].long() % 16, tensor)
            elif (directory / "compare.ready").exists():
                prefix = "split" if layer == 0 else "split5"
                captured = {k: v[:15].cpu() for k, v in partials.items()}
                torch.save(dict(captured, decode_splits=decode_splits[key]), directory / f"{prefix}.pt")
                if getattr(ops, "MINI_PARITY", False):
                    from vllm_cdna2.io import save

                    differences = {}
                    for name, tensor in (("partial", o), ("log2_lse", masses)):
                        a = captured[name].contiguous()
                        b = tensor[128:143].contiguous().cpu()
                        if a.shape != b.shape or torch.isnan(a).any() or torch.isnan(b).any():
                            raise ValueError("Invalid logical attention comparison")
                        changed = a.view(torch.int32) != b.view(torch.int32)
                        differences[name] = changed.flatten(1).sum(1).tolist()
                    save(directory / f"{prefix}-differences.json", differences)
            # Independent reconstruction for attribution. The actual fused result is observed below.
            natural = masses if args[5] is not None else masses * 0.6931471805599453
            weights = torch.softmax(natural, 1)
            reduced = (torch.where(weights[..., None] == 0, 0.0, o) * weights[..., None]).sum(1)
            observe("reconstructed_attention", reduced.flatten(1), detail=True)
            observe("reconstructed_lse", torch.logsumexp(natural, 1), detail=True)
        return out, lse

    ops._launch = trace_launch

    def trace_kernel(function):
        def run(q, k, v, rel, gate, sinks, output, **kwargs):
            if current.get("layer") in (0, 5) and len(q) in (1, 144):
                positions = current["positions"]
                for label, x in (("q", q), ("gate", gate), ("sinks", sinks)):
                    observe(label, x.flatten(1), detail=True)
                # Materialise only visible logical history. Never read outside the request.
                keys = torch.arange(144, device=q.device)[None, :]
                valid = keys <= positions[:, None]
                safe = torch.where(valid, keys, 0)
                end = (positions // 128 + 1) * 128
                cols = safe - end[:, None] + rel.size(2)
                aligned = rel[: len(q)].gather(2, cols[:, None, :].long().expand(-1, q.size(1), -1))
                observe("relative_bias", torch.where(valid[:, None, :], aligned, 0).flatten(1), detail=True)
                blocks = kwargs["block_table"][0, safe // k.shape[1]]
                for name, cache in (("key", k), ("value", v)):
                    history = cache[blocks.long(), safe % k.shape[1]].flatten(2)
                    observe(name, torch.where(valid[..., None], history, 0).flatten(1), detail=True)
            if teacher_tile and len(q) == 1:
                kwargs = teacher_geometry(kwargs)
            result = function(q, k, v, rel, gate, sinks, output, **kwargs)
            if current.get("layer") in (0, 5):
                observe("gated_output", output, detail=True)
            return result

        return run

    attention.rel_decode_attention = trace_kernel(attention.rel_decode_attention)
    attention.gated_rel_attention = trace_kernel(attention.gated_rel_attention)
    conv = sconv.short_conv

    def short(x, w, cache, positions, table, seq, slots, starts, offset, width, *rest):
        if current.get("layer") == 5 and rest[0] is None and len(x) in (1, 144):
            n = len(x)
            observe("conv_x", x, detail=True)
            observe("slot", slots[:n, None].int(), detail=True)
            observe("conv_start", starts[:n, None].int(), detail=True)
            taps = w.to(cache.dtype).float()
            observe("taps", taps.flatten().expand(n, -1), detail=True)
            acc = torch.zeros_like(x, dtype=torch.float32)
            for i in range(w.shape[1]):
                lag = w.shape[1] - 1 - i
                src = (positions - lag).clamp_min(0)
                page = table[seq[:n].long().clamp_min(0), src // cache.size(2)]
                stored = cache[page.long(), :, src % cache.size(2), offset : offset + width].flatten(1)
                index = torch.arange(n, device=x.device) - lag
                history = torch.where(
                    (index >= starts[:n])[:, None], x[index.clamp_min(0)].to(cache.dtype), stored
                )
                history = torch.where((positions >= lag)[:, None], history, 0)
                observe(f"history_{lag}", history, detail=True)
                acc = torch.addcmul(acc, history.float(), taps[:, i])
                observe(f"tap_sum_{i}", acc, detail=True)
            y = (acc + x.to(cache.dtype).float()) * ((w.shape[1] + 1) ** -0.5)
            observe("reconstructed_fp32", y, detail=True)
            observe("rounded", y.to(cache.dtype), detail=True)
        return conv(x, w, cache, positions, table, seq, slots, starts, offset, width, *rest)

    sconv.short_conv = short
