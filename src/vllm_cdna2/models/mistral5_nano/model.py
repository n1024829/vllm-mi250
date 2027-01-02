"""Eager Nano text model shared by the isolated plugin and CPU replays."""

import torch
import torch.nn.functional as F

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import stable
from vllm_cdna2.models.mistral5_nano.layout import config, layers


def route(x, bias):
    # Selection bias is never part of the normalized gains.
    score = x.float().sigmoid()
    ids = (score + bias.float()).argsort(dim=-1, descending=True, stable=True)[:, :10].contiguous()
    weights = score.gather(-1, ids)
    return weights / weights.sum(-1, keepdim=True) * 3.16, ids.int()


def _ordered_route(w, p, shortcut):
    ordered = w.ordered
    short = getattr(ordered, "short_graph", None)
    if short is not None and short.active and short.fold:
        return short.route(w, p, shortcut)

    from vllm_cdna2.models.mistral5_nano.ordered_panel import router_logits

    bias = w[p + "router_biases"]
    score = router_logits(shortcut, w[p + "gate.weight"])
    experiment = getattr(ordered, "experiments", None)
    if (
        experiment is not None
        and experiment.active
        and experiment.router
        and len(shortcut) == 1
        and score.is_cuda
        and score.shape == (1, 512)
        and bias.shape == (512,)
    ):
        from vllm_cdna2.models.mistral5_nano.ordered_router_fused import launch as fused_route

        gains, ids = fused_route(score, bias)
        experiment.note("router")
    else:
        from vllm_cdna2.models.mistral5_nano.ordered_router import ordered_route

        gains, ids = ordered_route(score, bias, vector_exp=True)
    return gains, ids


def routed(w, p, shortcut, reduce):
    if (
        getattr(w, "serial_projections", False)
        and len(shortcut) > 1
        and not (getattr(w, "ordered", None) and len(shortcut) > 16)
    ):
        # Route and mix with the same shape as a single decode step. Splitting
        # only W1 leaves both the router and the packed W2 on a different path.
        results = [routed(w, p, row, reduce) for row in shortcut.split(1)]
        return tuple(torch.cat(part) for part in zip(*results))
    audit = getattr(w, "stable_cpu", False)
    ordered = getattr(w, "ordered", None)
    if ordered:
        gains, ids = _ordered_route(w, p, shortcut)
        evidence = getattr(ordered, "evidence", None)
        if evidence is not None:
            evidence.record_route(p, ids)
    elif audit:
        gains, ids = stable.route(shortcut, w[p + "gate.weight"], w[p + "router_biases"])
    else:
        logits = F.linear(shortcut.float(), w[p + "gate.weight"].float())
        gains, ids = route(logits, w[p + "router_biases"])
    latent = w.linear(shortcut, p + "routed_expert_down_proj")
    mixed = reduce(w.partial(latent, ids, gains, p)).to(cpu.BF)
    if w.tp == 2 and ordered and mixed.is_cuda:
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        # Match TP1 gain accumulation after the FP32 sharded reduction
        # and its single BF16 rounding. Retain the full ten-slot tensor.
        slots = mixed.contiguous()
        mixed = torch.empty_like(latent)
        width = latent.shape[1]
        launch.ops.combine[(len(latent), (width + 255) // 256)](
            slots, gains.contiguous(), mixed, H=width, B=256, **launch.OPTIONS
        )
    elif w.tp == 2:
        mixed = (mixed.float() * gains[..., None]).sum(1).to(cpu.BF)
    normed = (ordered or (stable if audit else cpu)).rms(mixed, w[p + "routed_expert_norm.weight"])
    return w.linear(normed, p + "routed_expert_up_proj"), ids


def ffn(w, name, x):
    return w.linear(w.linear(x, name + ".w1"), name + ".w2", activate=True)


def attention(w, p, x, pages, batch, *, four=None):
    a = p + "attention."
    idx = a + "indexer."

    def norm(t, name):
        if getattr(w, "stable_cpu", False):
            return (
                F.layer_norm(
                    t.double(),
                    (t.size(-1),),
                    w[idx + name + ".weight"].double(),
                    w[idx + name + ".bias"].double(),
                    1.0e-6,
                )
                .float()
                .to(cpu.BF)
            )
        return F.layer_norm(
            t.float(),
            (t.size(-1),),
            w[idx + name + ".weight"].float(),
            w[idx + name + ".bias"].float(),
            1.0e-6,
        ).to(cpu.BF)

    q = w.linear(x, a + "wq").view(-1, 16, 256)
    kv = torch.cat([w.linear(x, a + k) for k in ("wk", "wv")], -1)
    iq = w.linear(norm(x, "q_input_norm"), idx + "wq_b").view(-1, 4, 128)
    index = w.linear if four is None else four.project
    key = norm(index(x, idx + "wk"), "k_norm")
    weights = index(x, idx + "weights_proj")
    if batch is None or not len(batch.slots):  # profiling or empty batch
        y = torch.zeros_like(q)
    else:
        n = len(batch.slots)
        opts = {"stable_cpu": True} if getattr(w, "stable_cpu", False) else {}
        if getattr(w, "ordered", None):
            y = w.ordered.attend(pages, batch, q[:n], kv[:n], iq[:n], key[:n], weights[:n])
        else:
            y, _ = pages.forward(batch, q[:n], kv[:n], iq[:n], key[:n], weights[:n], **opts)
        if len(q) > n:
            y = F.pad(y, (0, 0, 0, 0, 0, len(q) - n))
    return w.linear(y.flatten(1), a + "wo")


def draft_step(w, embeddings, hidden, pages, batch, reduce):
    # Resolve the target embedding on every rank before running the projection.
    e = cpu.rms(embeddings, w["mtp_norm_e.weight"])
    h = cpu.rms(hidden, w["mtp_norm_h.weight"])
    x = w.linear(torch.cat((e, h), -1), "mtp_linear")
    p = "mtp_layers.0."
    shortcut = cpu.rms(x, w[p + "shortcut_moe_pre_norm.weight"])
    update = attention(w, p, cpu.rms(x, w[p + "attention_norm.weight"]), pages, batch)
    residual = (x.float() + update.float()).to(cpu.BF)
    shared = ffn(w, p + "shared_experts", cpu.rms(residual, w[p + "ffn_norm.weight"]))
    expert, ids = routed(w, p, shortcut, reduce)
    return cpu.rms(residual + (expert + shared), w["mtp_norm.weight"]), ids


def gdp_window(w, a, x, conv, state):
    """Short windows with ordered convolution and all recurrent snapshots."""
    if getattr(w, "ordered", None):
        return w.ordered.window(w, a, x, conv, state)
    if not 1 <= len(x) <= 4:
        raise ValueError("GDP window must contain 1–4 tokens")
    raw = torch.cat([w.linear(x, a + "w" + part) for part in "qkv"], -1)
    history = torch.cat((conv, raw))
    kernel = torch.cat([w[a + part + "_conv1d.weight"] for part in "qkv"])
    audit = getattr(w, "stable_cpu", False)
    if audit:
        mixed = F.silu((history.unfold(0, 4, 1).double() * kernel.double()).sum(-1)).float().to(cpu.BF)
    else:
        mixed = F.silu((history.unfold(0, 4, 1).float() * kernel.float()).sum(-1)).to(cpu.BF)
    q, k, v = mixed.split((3072, 9216, 4608), -1)
    q = q.reshape(-1, 24, 128).contiguous()
    k = k.reshape(-1, 24, 3, 128).contiguous()
    v = v.reshape(-1, 24, 3, 64).contiguous()
    beta = w.linear(x, a + "w_beta").view(-1, 24, 3).float()
    decay = w.linear(x, a + "w_decay")

    def log_decay(logits):
        return cpu.decay_logits(w[a + "decay.A_log"], logits, w[a + "decay.dt_bias"], None)

    states = state.new_empty((len(x), *state.shape))
    out = x.new_empty((len(x), 24, 64))
    if audit or getattr(w, "precise_gdp", False):
        for i in range(len(x)):
            y, state = stable.recurrent(
                state, q[i], k[i], v[i], beta[i], decay[i], w[a + "decay.A_log"], w[a + "decay.dt_bias"]
            )
            states[i], out[i] = state, y
    elif x.is_cuda:
        from vllm_cdna2.models.mistral5.mistral5_launch import recurrent

        beta, decay = beta.sigmoid(), log_decay(decay)
        for start, end in [(0, 2), (2, 3)] if len(x) == 3 else [(0, len(x))]:
            recurrent(
                q[start:end],
                k[start:end],
                v[start:end],
                beta[start:end],
                decay[start:end],
                state,
                states[start:end],
                out[start:end],
            )
            state = states[end - 1]
    else:
        for i in range(len(x)):
            y, state = cpu.gdp_step(state, q[i], k[i], v[i], beta[i].sigmoid(), log_decay(decay[i]))
            states[i], out[i] = state, y
    gate = w.linear(x, a + "wo_gate").float().view(-1, 24, 64)
    gated = out.float() * (F.silu(gate.double()).float() if audit else F.silu(gate))
    y = (stable if audit else cpu).rms(gated, w[a + "o_norm.weight"].view(24, 64))
    return w.linear(y.flatten(1), a + "wo"), history[1:], states


def gdp(w, p, x, pool, meta):
    """Consume stock GDN metadata. Eager dispatch reads only request lengths and slots."""
    y = torch.zeros_like(x)
    if meta is None:
        return y
    conv, memory = pool
    for speculative in (False, True):
        prefix = "spec" if speculative else "non_spec"
        slots = getattr(meta, prefix + "_state_indices_tensor")
        if slots is None:
            continue
        offsets = getattr(meta, prefix + "_query_start_loc").tolist()
        token_idx = getattr(meta, prefix + "_token_indx")
        rows = slots.tolist()
        accepted = meta.num_accepted_tokens.tolist() if speculative else None
        initial = meta.has_initial_state if not speculative else None
        for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
            if lo == hi:
                continue
            ids = rows[i] if speculative else [rows[i]]
            offset = accepted[i] - 1 if speculative else 0
            width = hi - lo
            if width < 0 or not 0 <= offset < len(ids) or (speculative and width > min(4, len(ids))):
                raise ValueError("Invalid GDP window")
            if ids[0] <= 0:
                continue  # null or padding, never write into it
            if any(not 0 < j < len(conv) for j in ids[:width] + [ids[offset]]):
                raise ValueError("Bad GDP snapshot slot")
            if initial is not None and not initial[i]:
                conv[ids[0]].zero_()
                memory[ids[0]].zero_()
            past = conv[ids[0], offset : offset + 3]
            state = memory[ids[offset]]
            window = 1 if not speculative and getattr(w, "serial_projections", False) else 4
            if not speculative and getattr(w, "ordered", None) and width > 16:
                window = width
            for start in range(lo, hi, window):
                sl = slice(start, min(start + window, hi))
                dst = sl if token_idx is None else token_idx[sl].long()
                output, history, states = gdp_window(w, p + "attention.", x[dst], past, state)
                y[dst] = output
                past, state = history[-3:], states[-1]
            if speculative:
                conv[ids[0], : len(history)].copy_(history)
                for slot, snapshot in zip(ids, states):
                    memory[slot].copy_(snapshot)
            else:
                conv[ids[0], :3].copy_(past)
                memory[ids[0]].copy_(state)
    return y


def block(w, p, kind, moe, streams, cache, meta, reduce, *, residual=None, four=None):
    routes = None
    math = residual or getattr(w, "ordered", None) or (stable if getattr(w, "stable_cpu", False) else cpu)

    def read(reader, norm):
        return math.wide_read(streams, w[p + reader + ".read_logit"], w[p + norm + ".weight"], 1.0e-5)

    def write(update, connection):
        return math.wide_write(streams, update, w, p + connection, 0.1)

    if moe:
        shortcut = read("shortcut_moe_reader", "shortcut_moe_pre_norm")
    if kind != "-":
        x = read("attention_connection.reader", "attention_norm")
        if four is not None:
            if kind == "M":
                update = four.recurrent(p, x, cache, meta)
            else:
                update = attention(w, p, x, cache, meta, four=four)
        elif kind == "M" and isinstance(meta, torch.Tensor):
            from vllm_cdna2.models.mistral5_nano.ordered_graph import recurrent_one

            update = recurrent_one(w, p, x, cache, meta)
        else:
            update = gdp(w, p, x, cache, meta) if kind == "M" else attention(w, p, x, cache, meta)
        streams = write(update, "attention_connection")
    if moe or kind == "-":
        x = read("ffn_connection.reader", "ffn_norm")
        update = ffn(w, p + ("shared_experts" if moe else "ffn.ffn"), x)
        if moe:
            if four is None:
                expert, routes = routed(w, p, shortcut, reduce)
            else:
                expert, routes = four.routed(p, shortcut, reduce)
            update = update.float() + expert.float()
        streams = write(update, "ffn_connection")
    if getattr(w, "observer", None) is not None:
        w.observer(p, kind, streams, routes, cache, meta)
    return streams


def target(w, embeddings, lookup, reduce, *, four=None):
    math = getattr(w, "ordered", None) or (stable if getattr(w, "stable_cpu", False) else cpu)
    short = getattr(math, "short_graph", None)
    residual = None
    if short is not None and short.active and short.residual:
        from vllm_cdna2.models.mistral5_nano.short_residual import ResidualChain

        # A failed or invalidated capture cannot leave a tensor on the next pass.
        math = residual = ResidualChain(w)
    streams = embeddings[:, None, :].expand(-1, 3, -1)
    for i, kind, moe in layers():
        pool, meta = lookup(i) if kind != "-" else (None, None)
        streams = block(
            w, f"layers.{i}.", kind, moe, streams, pool, meta, reduce, residual=residual, four=four
        )
    output = math.wide_read(
        streams, w["wide_residual_readout.read_logit"], w["norm.weight"], config()["norm_eps"]
    )
    if residual is not None:
        short.residual_counts = residual.finish()
    return output
