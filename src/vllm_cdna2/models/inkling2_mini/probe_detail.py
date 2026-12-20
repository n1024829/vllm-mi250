"""Worker-only hooks for the fixed 128 + 16 comparison. No persistent backend edits."""


def install(current, observe, directory):
    import torch

    from vllm_cdna2.kernels.common.attention import attention as ops
    from vllm_cdna2.models.inkling2.backend import attention, sconv

    by_layer = {}
    launch = ops._launch

    def trace_launch(*args, **kwargs):
        out, lse = launch(*args, **kwargs)
        layer = current.get("layer")
        if layer in (0, 5) and current["positions"].numel() in (1, 144):
            partials = by_layer.setdefault((layer, current.get("pass", 0)), {})
            n = len(current["positions"])
            count = len(out) // n
            o = out.reshape(count, n, *out.shape[1:]).transpose(0, 1)
            masses = lse.T.reshape(count, n, -1).transpose(0, 1)
            if n == 1:
                # Copy before the fused combine. Save the raw partials, including empty splits.
                for name, tensor in (("partial", o), ("log2_lse", masses)):
                    if name not in partials:
                        partials[name] = tensor.new_empty((16, *tensor.shape[1:]))
                    partials[name].index_copy_(0, current["positions"].long() % 16, tensor)
            elif (directory / "compare.ready").exists():
                prefix = "split" if layer == 0 else "split5"
                captured = {k: v[:15].cpu() for k, v in partials.items()}
                torch.save(captured, directory / f"{prefix}.pt")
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
