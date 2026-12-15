"""Offline Ergo DSpark probe using real draft tensors and synthetic target inputs."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .cpu_drafts import spec, verify
from .ergo_dspark import configuration
from .io import digest, read, save

LOCK = spec("ergo")
BF = torch.bfloat16


def shapes(c):
    h, m, d = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    q, k = d * c["num_attention_heads"], d * c["num_key_value_heads"]
    v, r = c["vocab_size"], c["markov_rank"]
    expected = {
        "fc.weight": (h, h * len(c["dflash_config"]["target_layer_ids"])),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "markov_head.markov_w1.weight": (v, r),
        "markov_head.markov_w2.weight": (v, r),
        "confidence_head.proj.weight": (1, h + r),
        "confidence_head.proj.bias": (1,),
    }
    layer = {
        "input_layernorm": (h,), "post_attention_layernorm": (h,),
        "self_attn.q_norm": (d,), "self_attn.k_norm": (d,),
        "self_attn.q_proj": (q, h), "self_attn.k_proj": (k, h),
        "self_attn.v_proj": (k, h), "self_attn.o_proj": (h, q),
        "mlp.gate_proj": (m, h), "mlp.up_proj": (m, h), "mlp.down_proj": (h, m),
    }
    for i in range(c["num_hidden_layers"]):
        expected.update({f"layers.{i}.{name}.weight": shape for name, shape in layer.items()})
    return expected


def validate_layout(file, c):
    expected = shapes(c)
    if set(file.keys()) != set(expected):
        raise ValueError(f"Unexpected draft keys: {set(file.keys()) ^ set(expected)}")
    for name, shape in expected.items():
        item = file.get_slice(name)
        if item.get_dtype() != "BF16" or tuple(item.get_shape()) != shape:
            raise ValueError(f"Expected BF16 {shape} for {name}")


def _linear(x, weight):
    # Bound the FP32 weight conversion to 256 output rows even for the 40,960-wide FC.
    x = x.float()
    return torch.cat([F.linear(x, rows.float()).to(BF) for rows in weight.split(256)], dim=-1)


def _rotary(x, positions, theta):
    half = x.size(-1) // 2
    angle = positions[:, None, None].float() * theta ** (-torch.arange(half).float() / half)
    a, b = x.float().chunk(2, dim=-1)
    cos, sin = angle.cos(), angle.sin()
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(BF)


def attention(q, k, v, window, *, use_cropped=False):
    """All queries follow the context. Causal sliding attention includes the current row."""
    length, n, d = len(k), len(q), q.size(-1)
    positions = torch.arange(length)
    delta = positions[-n:, None] - positions[None, :]
    mask = (delta >= 0) & (delta < window)
    groups = q.size(1) // k.size(1)
    x = q.float().transpose(0, 1)
    key, value = [t.float().transpose(0, 1).repeat_interleave(groups, dim=0) for t in (k, v)]

    def evaluate(x, key, value):
        scores = (x @ key.transpose(1, 2)) * d**-0.5
        result = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ value
        cropped = torch.cat([
            F.scaled_dot_product_attention(x[:, i:i+1], key[:, max(end-window, 0):end],
                                           value[:, max(end-window, 0):end])
            for i, end in enumerate(range(length-n+1, length+1))
        ], dim=1)
        return result, cropped

    # Isolate masking and layout from FP32 dot-product and softmax sensitivity.
    # Keep FP32 as the forward path and report failures of the original tolerance.
    ref, cropped64 = evaluate(x.double(), key.double(), value.double())
    torch.testing.assert_close(ref, cropped64, atol=1e-10, rtol=1e-10)
    actual, cropped = evaluate(x, key, value)
    outside = (~torch.isclose(actual, cropped, atol=5e-5, rtol=5e-5)).nonzero()
    stats = dict(elements=actual.numel(), fp64_max_abs=(ref-cropped64).abs().max().item(),
                 fp32_max_abs=(actual-cropped).abs().max().item(),
                 fp32_outside_tolerance=len(outside),
                 first_outside_head_query_channel=outside[0].tolist() if len(outside) else None,
                 explicit_vs_fp64=(actual-ref).abs().max().item(),
                 cropped_vs_fp64=(cropped-ref).abs().max().item(),
                 bf16_differences=int((actual.to(BF) != cropped.to(BF)).sum()))
    chosen = cropped if use_cropped else actual
    return chosen.transpose(0, 1).reshape(n, -1).to(BF), stats


def backbone(c, get, taps, embeddings, *, use_cropped=False, attend=attention, observe=None):
    """Five tapped target outputs are concatenated, projected and shared as context."""
    n, h, d = c["block_size"], c["hidden_size"], c["head_dim"]
    if (taps.shape[1:] != (len(c["dflash_config"]["target_layer_ids"]), h)
            or embeddings.shape != (n, h) or len(taps) < 1):
        raise ValueError("Unexpected target features or query embeddings")
    positions = torch.arange(len(taps) + n)
    theta = c["rope_theta"]

    def norm(x, key):
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + c["rms_norm_eps"])
                * get(key + ".weight").float()).to(BF)

    ctx = norm(_linear(taps.flatten(1), get("fc.weight")), "hidden_norm")
    x, checks = embeddings, []
    for i in range(c["num_hidden_layers"]):
        prefix = f"layers.{i}."

        def project(data, key):
            return _linear(data, get(prefix + key + ".weight"))

        query = norm(x, prefix + "input_layernorm")
        joint = torch.cat((ctx, query))
        q = project(query, "self_attn.q_proj").reshape(n, -1, d)
        k = project(joint, "self_attn.k_proj").reshape(len(joint), -1, d)
        v = project(joint, "self_attn.v_proj").reshape(len(joint), -1, d)
        q = _rotary(norm(q, prefix + "self_attn.q_norm"), positions[-n:], theta)
        k = _rotary(norm(k, prefix + "self_attn.k_norm"), positions, theta)
        y, accuracy = attend(q, k, v, c["sliding_window"], use_cropped=use_cropped)
        out = project(y, "self_attn.o_proj")
        x = x + out
        z = norm(x, prefix + "post_attention_layernorm")
        gate = F.silu(project(z, "mlp.gate_proj").float())
        activated = (gate * project(z, "mlp.up_proj").float()).to(BF)
        mlp = project(activated, "mlp.down_proj")
        x = x + mlp
        if observe is not None:
            observe(i, context=ctx, query=query, values=v, attention=y, projected=out, normed=z,
                    gate=gate, activated=activated, mlp=mlp, residual=x)
        if not x.isfinite().all():
            raise ValueError(f"Nonfinite layer {i} output")
        checks.append(dict(layer=i, attention=accuracy, residual_max_abs=x.float().abs().max().item()))
    return norm(x, "norm"), checks


def sample(hidden, base, previous, w1, w2, confidence, bias):
    """Full-vocabulary greedy chain. Confidence uses the embedding before sampling."""
    batch, steps, width = hidden.shape
    if (steps != 8 or not batch or base.shape != (batch, steps, len(w2)) or previous.shape != (batch,)
            or w1.ndim != 2 or w1.shape != w2.shape or previous.dtype not in (torch.int32, torch.int64)
            or (previous < 0).any() or (previous >= len(w1)).any()
            or confidence.shape != (1, width + w1.size(1)) or bias.shape != (1,)
            or any(a.dtype != BF for a in (hidden, base, w1, w2, confidence, bias))
            or not base.isfinite().all() or not hidden.isfinite().all()):
        raise ValueError("Invalid full-vocabulary Ergo block")
    out, probs = [], []
    a, b = confidence.float().flatten().split((width, w1.size(1)))
    for step in range(steps):
        embed = w1[previous]
        z = hidden[:, step].float() @ a + embed.float() @ b + bias.float()
        probs.append(z.sigmoid())
        logits = base[:, step] + _linear(embed, w2)
        if not logits.isfinite().all() or not z.isfinite().all():
            raise ValueError("Nonfinite Markov or confidence projection")
        previous = logits.argmax(-1)
        out.append(previous)
    return torch.stack(out, dim=1), torch.stack(probs, dim=1)


def target_fixture(c, anchor, seed, length):
    """Synthetic repeated mask embedding, five distinct taps and an untied low-rank LM head."""
    h = c["hidden_size"]
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    taps = rand(length, len(c["dflash_config"]["target_layer_ids"]), h).to(BF)
    mask = c["dflash_config"]["mask_token_id"]
    query_ids = [anchor] + [mask] * (c["block_size"] - 1)
    rows = rand(2, h).to(BF)
    embeddings = rows[[int(i == mask) for i in query_ids]]
    left = rand(h, 32) / h**0.5
    right = rand(32, c["vocab_size"]) / 32**0.5

    def readout(hidden):
        return ((hidden.float() @ left) @ right).to(BF)

    return taps, query_ids, embeddings, readout


@torch.inference_mode()
def run(directory, source):
    from .ergo_dspark_cpu_pin import pinned

    policy = configuration(LOCK)
    verify("ergo", directory)
    c = LOCK["config"]
    if read(directory / "config.json") != c:
        raise ValueError("Ergo draft configuration changed")
    contract, stock_sample = pinned(source, c)
    seed, anchor, length = 1406, 37, 5
    taps, query_ids, embeddings, readout = target_fixture(c, anchor, seed, length)
    consumed = set()
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as file:
        validate_layout(file, c)

        def get(key):
            consumed.add(key)
            return file.get_tensor(key)

        hidden, layers = backbone(c, get, taps, embeddings)
        alt_hidden, alt_layers = backbone(c, get, taps, embeddings, use_cropped=True)
        heads = [get(name) for name in ("markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
                                       "confidence_head.proj.weight", "confidence_head.proj.bias")]
        if consumed != set(file.keys()):
            raise ValueError("Unconsumed draft tensors")
        # Two chains with the same backbone rows isolate the previous-token dependency.
        previous = torch.tensor([anchor, c["vocab_size"] - 1])

        def compare(x):
            base = readout(x)
            args = (x.repeat(2, 1, 1), base.repeat(2, 1, 1), previous, *heads)
            ids, confidence = sample(*args)
            observed_ids, observed_confidence = stock_sample(*args)
            torch.testing.assert_close(observed_ids, ids, rtol=0, atol=0)
            torch.testing.assert_close(observed_confidence, confidence, rtol=0, atol=2e-6)
            return dict(proposals=ids.tolist(), base_greedy=base.argmax(-1).tolist(),
                        confidence=confidence.tolist(), pinned_chain_matches=ids.numel(),
                        confidence_max_abs=(confidence-observed_confidence).abs().max().item())

        primary, alternative = compare(hidden), compare(alt_hidden)
        changed = torch.tensor(primary["proposals"]) != torch.tensor(alternative["proposals"])
        conf_gap = (torch.tensor(primary["confidence"]) - torch.tensor(alternative["confidence"])).abs()
    return dict(**policy, device="cpu", torch=torch.__version__, threads=torch.get_num_threads(),
                files=LOCK["files"], consumed=len(consumed), layout_sha256=digest(shapes(c)), contract=contract,
                synthetic_target=True, acceptance_measured=False, qualified=False,
                seed=seed, target_context_tokens=length, fp32_attention_atol=5e-5, fp32_attention_rtol=5e-5,
                query_ids=query_ids, sample_positions=list(range(length+1, length+1+c["block_size"])),
                previous_tokens=previous.tolist(), fp32_attention_close=all(
                    not x["attention"]["fp32_outside_tolerance"] for x in layers + alt_layers),
                explicit=dict(layers=layers, **primary), cropped=dict(layers=alt_layers, **alternative),
                changed_proposals=int(changed.sum()), confidence_max_abs_between_paths=conf_gap.max().item(),
                changed_hidden=int((hidden != alt_hidden).sum()),
                hidden_max_abs=(hidden-alt_hidden).float().abs().max().item())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path, default=Path("staging/vllm-0.35.0"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh report path")
    torch.set_num_threads(4)
    result = run(args.directory, args.source)
    save(args.output, result)
    print(f"Checked {result['consumed']} draft tensors. Changed proposals: {result['changed_proposals']}.")
    if not result["fp32_attention_close"]:
        print("FP32 attention differs between implementations. Inspect the per-layer diagnostics.")
