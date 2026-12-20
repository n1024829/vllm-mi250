"""Independent, uncached CPU equations over release tensors, without Transformers modules."""

import torch

from vllm_cdna2.models.ergo.tiny_ergo import BF, scalar_bank


def decode_banks(raw, model):
    """Check every element after conversion into Transformers' input-first layout."""
    decoded = {}
    for i in range(1, 4):
        experts = model.model.layers[i].mlp.experts
        for name in ("up_proj", "down_proj"):
            key = f"layers.{i}.feed_forward.{name}"
            weight = scalar_bank(raw[key], raw[key + "_scale"])
            if not torch.equal(weight.transpose(1, 2), getattr(experts, name)):
                raise ValueError(f"Scalar MXFP4 decoding differs at {key}")
            decoded[key] = weight
    return decoded


def rms(x, scale):
    v = x.float()
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-12) * scale).to(x.dtype)


def residual(x, branch, gate):
    # Keep the two FP32 factors separate. Reducing to sqrt(1 - mix**2)
    # can move a later BF16 activation across a rounding boundary.
    mix = gate.sigmoid()
    return branch * mix + x * (
        (1 + mix).sqrt() * (-0.5 * torch.logaddexp(gate, torch.zeros_like(gate))).exp()
    )


def attention(x, weights, local):
    """Explicit interleaved RoPE and a causal 512-token window. Global heads have no RoPE."""
    length = len(x)
    qkv = (x @ weights["attention.wqkv.weight"].T).view(length, 16, 64)
    q, k, v = qkv.transpose(0, 1).split((8, 4, 4))
    q = rms(q, weights["attention.q_norm.weight"])
    k = rms(k, weights["attention.k_norm.weight"])
    pos = torch.arange(length)
    delta = pos[:, None] - pos[None, :]
    mask = delta < 0
    if local:
        inv = 1 / (1_000_000.0 ** (torch.arange(32).float() / 32))
        angles = pos[:, None] * inv.double()
        cos, sin = angles.cos().float(), angles.sin().float()

        def rotate(t):
            real, imag = t.float().reshape(*t.shape[:-1], 32, 2).unbind(-1)
            return torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(-2).to(BF)

        q, k = rotate(q), rotate(k)
        mask |= delta >= 512
    groups = torch.arange(8) // 2
    scores = (q @ k[groups].transpose(1, 2)).float() / 8
    probabilities = scores.masked_fill(mask, -torch.inf).softmax(-1).to(BF)
    context = (probabilities @ v[groups]).transpose(0, 1).reshape(length, 512)
    return context @ weights["attention.wo.weight"].T


def route(logits, bias):
    scores = logits.sigmoid()
    selected = (scores + bias).argsort(descending=True, stable=True)[:, :8]
    # Export in increasing expert ID order, independent of backend topk slot order.
    ids = selected.sort().values
    values = scores.gather(1, ids)
    gamma = (values / (values.sum(1, keepdim=True) + 1e-20) * (8**0.5)).to(BF).float()
    return ids, gamma


def moe(x, w):
    """Keep stage outputs in token, expert-slot, channel order for device replay."""
    logits = x.float() @ w["gate_kernel"].float()
    ids, gamma = route(logits, w["router_bias"])

    def project(values, weights):
        # Limit the temporary gathered bank to 256 routes.
        chunks = []
        for tokens, selected in zip(values.split(32), ids.split(32), strict=True):
            chunks.append((weights[selected] @ tokens.unsqueeze(-1)).squeeze(-1))
        return torch.cat(chunks)

    up = project(x[:, None, :], w["up_proj"])
    activation = up.clamp_min(0).square()
    down = project(activation, w["down_proj"])
    norm = rms(down, w["expert_output_norm.scale"][ids])
    # IDs and weights above are independent of topk. Recreate the eager
    # reduction order only after checking that both selected the same set.
    slots = (logits.sigmoid() + w["router_bias"]).topk(8, sorted=False).indices
    if not torch.equal(slots.sort(1).values, ids):
        raise ValueError("Ambiguous or different top-eight selection")
    ranks = slots.argsort(1).argsort(1)
    products = norm.float() * gamma[..., None]
    routed = products.gather(1, ranks[..., None].expand_as(products)).sum(1).to(BF)
    # Match the output-major storage of linear layers. CPU BF16 reductions
    # on contiguous input-major matrices can round differently.
    shared_up = x @ w["shared_up_proj"].T.contiguous().T
    shared_down = shared_up.clamp_min(0).square() @ w["shared_down_proj"].T.contiguous().T
    shared = rms(shared_down, w["shared_expert_output_norm.scale"])
    return dict(
        input=x,
        router=logits,
        ids=ids,
        gamma=gamma,
        reduction_order=ranks,
        up=up,
        activation=activation,
        down=down,
        norm=norm,
        routed=routed,
        shared_up=shared_up,
        shared_down=shared_down,
        shared=shared,
        mlp=routed + shared,
    )


def layer_weights(raw, decoded, i):
    prefix = f"layers.{i}."
    return {k[len(prefix) :]: v for k, v in (raw | decoded).items() if k.startswith(prefix)}


def feed_forward(weights):
    return {k.removeprefix("feed_forward."): v for k, v in weights.items() if k.startswith("feed_forward.")}


def forward(tokens, raw, decoded, keep=1):
    """One unpadded sequence. Recompute every layer from the original embeddings."""
    x = raw["tok_embeddings.weight"][tokens]
    stages = {}
    for i in range(4):
        w = layer_weights(raw, decoded, i)
        attn = attention(rms(x, w["attention_norm.weight"]).to(BF), w, local=i < 3)
        x = residual(
            x, rms(attn.float(), w["post_attention_norm.weight"]), w["post_attention_residual.scale"]
        )
        y = rms(x, w["ffn_norm.weight"]).to(BF)
        ff = feed_forward(w)
        if i:
            values = moe(y, ff)
        else:
            up = y @ ff["up.weight"].T
            values = dict(input=y, up=up, mlp=up.relu().square() @ ff["down.weight"].T)
        x = residual(x, rms(values["mlp"].float(), w["post_ffn_norm.weight"]), w["post_ffn_residual.scale"])
        values.update(attention=attn, output=x)
        stages.update({f"layer{i}.{key}": v for key, v in values.items()})
    stages["final"] = rms(x, raw["norm.weight"])
    stages["logits"] = stages["final"][-keep:].to(BF).float() @ raw["output.weight"].float().T
    return stages
