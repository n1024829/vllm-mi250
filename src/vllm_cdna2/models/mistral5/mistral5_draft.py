"""Short-history CPU execution of Mistral 5's sequential draft head."""

import torch
import torch.nn.functional as F

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu


def inputs(cfg):
    seed = torch.Generator().manual_seed(512)
    hidden = torch.randn(1, cfg["dim"], generator=seed).to(cpu.BF)
    return 512, hidden, None


def prepare(token, hidden, cache, weights, cfg, *, submit=None, ops=cpu, cache_only=False):
    """MTP has one stream and BF16 K/V. All draft positions fit inside the sparse cutoff."""
    if cache_only and (
        submit is not None
        or cfg["mtp"].get("shortcut_moe")
        or (cache is not None and not isinstance(cache, torch.Tensor))
    ):
        raise ValueError("Cache-only replay requires a contiguous short history without shortcut routing")
    arithmetic = getattr(ops, "arithmetic", cpu)
    eps = cfg["norm_eps"]
    sub = {k.removeprefix("mtp_layers.0."): w for k, w in weights.items() if k.startswith("mtp_layers.0.")}
    if not 0 <= token < len(weights["tok_embeddings.weight"]):
        raise ValueError("Unstaged draft token")
    e = arithmetic.rms(weights["tok_embeddings.weight"][token : token + 1], weights["mtp_norm_e.weight"], eps)
    h = arithmetic.rms(hidden, weights["mtp_norm_h.weight"], eps)
    x = ops.linear(torch.cat((e, h), -1), weights, "mtp_linear")

    def route(shortcut):
        if ops is cpu:
            logits = F.linear(shortcut.float(), sub["gate.weight"].float())
            gains, ids = cpu.route(logits, sub["router_biases"], cfg["moe"])
        else:
            gains, ids = ops.gate(shortcut, sub, cfg["moe"])
        if submit is not None:
            submit(shortcut, gains, ids, sub, cfg)
        return gains, ids

    if cfg["mtp"].get("shortcut_moe"):
        shortcut = arithmetic.rms(x, sub["shortcut_moe_pre_norm.weight"], eps)
        gains, ids = route(shortcut)
    a = arithmetic.rms(x, sub["attention_norm.weight"], eps)
    q = ops.linear(a, sub, "attention.wq").view(cfg["n_heads"], cfg["head_dim"])
    kv = torch.cat([ops.linear(a, sub, "attention." + k) for k in ("wk", "wv")], -1)
    if cache is not None and not isinstance(cache, torch.Tensor):
        from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory

        if not isinstance(cache, SparseHistory) or cache.dsa != cfg["mtp"]["dsa"]:
            raise ValueError("Expected the draft sparse cache")
        attn = {k.removeprefix("attention."): w for k, w in sub.items() if k.startswith("attention.")}
        y = cache.attend(a, attn, q, kv)
        kv = cache
    else:
        if cache is not None:
            kv = torch.cat((cache, kv))
        if len(kv) > cfg["mtp"]["dsa"]["topk"] or cfg["mtp"]["dsa"]["fp8_kv_cache"]:
            raise ValueError("Draft reference requires short BF16 history")
        if cache_only:
            return kv
        k, v = kv.float().chunk(2, -1)
        if arithmetic is cpu:
            y = ((q.float() @ k.T * cfg["head_dim"] ** -0.5).softmax(-1) @ v).to(cpu.BF)
        else:
            y = arithmetic.attention(q, k, v)
    update = ops.linear(y.view(1, -1), sub, "attention.wo")
    residual = (x.float() + update.float()).to(cpu.BF)
    shared = arithmetic.rms(residual, sub["ffn_norm.weight"], eps)
    if not cfg["mtp"].get("shortcut_moe"):
        shortcut = shared
        gains, ids = route(shortcut)
    return kv, residual, shared, shortcut, gains, ids


def finish(step, weights, cfg, *, worker=None, head=None, ops=cpu):
    arithmetic = getattr(ops, "arithmetic", cpu)
    kv, residual, shared, shortcut, gains, ids = step
    t = {k.removeprefix("mtp_layers.0."): w for k, w in weights.items() if k.startswith("mtp_layers.0.")}
    limit = cfg["squared_relu_tanh_clamp_scale"]
    up = ops.linear(shared, t, "shared_experts.w1")
    common = ops.linear(arithmetic.activate(up, limit, routed=False), t, "shared_experts.w2")
    if worker is None:
        latent = ops.linear(shortcut, t, "routed_expert_down_proj")
        experts = ids[0].tolist()
        banks = [cpu.bank(t, experts, p) for p in (1, 2)]
        slots = ops.expert_slots(latent, ids, experts, *banks, limit)
        mixed = (
            (slots.float() * gains[..., None]).sum(1).to(cpu.BF)
            if arithmetic is cpu
            else arithmetic.mix(slots, gains)
        )
        normed = arithmetic.rms(mixed, t["routed_expert_norm.weight"], cfg["norm_eps"])
        routed = ops.linear(normed, t, "routed_expert_up_proj")
    else:
        routed, _ = worker.result()
    hidden = arithmetic.rms((residual + (routed + common)), weights["mtp_norm.weight"], cfg["norm_eps"])
    if head is not None:
        return head(hidden, weights["output.weight"]), hidden, kv
    if len(weights["output.weight"]) > 1024:
        from vllm_cdna2.models.mistral5.mistral5_vocab import greedy

        return greedy(hidden, weights["output.weight"]), hidden, kv
    logits = F.linear(hidden.float(), weights["output.weight"].float())
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite draft logits")
    return int(logits.argmax()), hidden, kv


def optimized_step(state, weights, cfg, pool, *, head=None):
    """Reuse a single worker across draft steps, joining before the residual."""
    from vllm_cdna2.models.mistral5.mistral5_fast import routed

    pending = []

    def submit(*args):
        pending.append(pool.submit(routed, *args))

    step = prepare(*state, weights, cfg, submit=submit)
    (worker,) = pending
    return step, finish(step, weights, cfg, worker=worker, head=head)
