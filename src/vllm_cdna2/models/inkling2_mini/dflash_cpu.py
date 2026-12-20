"""Short, teacher-forced DFlash2 diagnostic using CPU PyTorch and local files."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm_cdna2 import hf_reference
from vllm_cdna2.catalog import MINI, checkpoint_check, models
from vllm_cdna2.io import save
from vllm_cdna2.kernels.common.reference import reference
from vllm_cdna2.kernels.common.reference.numerics import visits
from vllm_cdna2.models.inkling2.draft_cpu import accepted_prefix as _accepted_prefix
from vllm_cdna2.models.inkling2_mini.dflash import MASK, TOKENS, VISITS, VOCAB, cap_edges, verify_draft


class CPUProjection:
    """Decode only active Mini experts. Bound scratch space independently of prompt length."""

    def __init__(self):
        byte = torch.arange(256)
        code = torch.tensor([reference.e2m1(i) for i in range(16)])
        pair = code[torch.stack([byte & 15, byte >> 4], -1)]
        e4 = byte.byte().view(torch.float8_e4m3fn).float()
        self.nv = (e4[:, None, None] * pair).half().float().view(-1, 2)
        self.mx = torch.ldexp(e4.expand(256, -1), byte[:, None].int() - 127).bfloat16().float().flatten()

    def __call__(self, tensors, name, ids, values, maximum, repetitions):
        raw, scale = tensors[name], tensors[name + "_scale"]
        nv = maximum is not None
        table = self.nv if nv else self.mx
        result = torch.empty(len(ids), raw.shape[1])
        # Repeated routes use the same decoded weights. Never expand an
        # entire layer or construct one full matrix per token and route.
        for expert in ids.unique().tolist():
            rows = (ids == expert).nonzero().flatten()
            base = scale[expert].to(torch.int32).unsqueeze(-1) << 8
            index = base + raw[expert].view(*base.shape[:-1], -1)
            decoded = table.index_select(0, index.flatten()).view(raw.shape[1], -1)
            result[rows] = F.linear(values[rows].float(), decoded)
        if nv:
            factor = maximum.repeat_interleave(repetitions, dim=0) * tensors[name + "_amax"][ids, None]
            result *= factor * (1536 * tensors[name + "_outer_scale_denominator"]).reciprocal()
        return result.bfloat16()


def target_features(target, ids):
    """Collect three post-residual visits and the final norm in execution order."""
    sequence = visits(models()[MINI]["config"]["text_config"])
    text = target.model.language_model
    trace, features = [], []

    def observe(module, args, output):
        index = len(trace)
        if module is not text.layers[sequence[index][0]]:
            raise ValueError("Unexpected Mini execution order")
        trace.append(index)
        if index in VISITS[:-1]:
            features.append(output[0].bfloat16().clone())
        if index % 6 == 5:
            print(f"Target visit {index + 1}/{len(sequence)}", flush=True)

    hooks = [layer.register_forward_hook(observe) for layer in text.layers]
    try:
        final = text(input_ids=ids[None], use_cache=False).last_hidden_state[0]
    finally:
        for hook in hooks:
            hook.remove()
    if len(trace) != 48 or len(features) != 3:
        raise ValueError("Missing Mini draft features")
    logits = target.logit_softcap(target.lm_head(final).float())
    if logits.shape != (len(ids), VOCAB) or not logits.isfinite().all():
        raise ValueError("Invalid Mini reference logits")
    return torch.cat([*features, final], -1), logits.argmax(-1)


def norm(x, weight):
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps=1e-6).bfloat16()


def rotate(x, offset):
    pos = torch.arange(offset, offset + len(x)).float()
    angle = pos[:, None, None] * 10000 ** (-torch.arange(0, 128, 2).float() / 128)
    a, b = x.float().chunk(2, -1)
    c, s = angle.cos(), angle.sin()
    return torch.cat((a * c - b * s, a * s + b * c), -1).bfloat16()


def convolve(x, kernel, delta):
    taps = kernel[None] + delta.repeat_interleave(16, dim=-1)
    return x * taps[:, 0] + F.pad(x[:-1], (0, 0, 1, 0)) * taps[:, 1]


def branch(x, w, prefix, op):
    kernel = w[prefix + ".base_kernel"]
    delta = F.linear(x, w[prefix + ".kernel_projection.weight"]).view(len(x), 2, 2, -1)
    y = convolve(x, kernel[0], delta[:, 0])
    return convolve(op(y), kernel[1], delta[:, 1])


def attention(x, context, w):
    # Short, single-block, non-causal queries. All context K/V come from
    # the target projection, independently for each of the five layers.
    both = torch.cat([context, x])
    q = F.linear(x, w["self_attn.q_proj.weight"]).view(len(x), 32, 128)
    k = F.linear(both, w["self_attn.k_proj.weight"]).view(len(both), 8, 128)
    v = F.linear(both, w["self_attn.v_proj.weight"]).view(len(both), 8, 128)
    q = rotate(norm(q, w["self_attn.q_norm.weight"]), len(context))
    k = rotate(norm(k, w["self_attn.k_norm.weight"]), 0)
    y = F.scaled_dot_product_attention(
        q.transpose(0, 1).float(),
        k.repeat_interleave(4, 1).transpose(0, 1).float(),
        v.repeat_interleave(4, 1).transpose(0, 1).float(),
    )
    return F.linear(y.transpose(0, 1).reshape(len(x), -1).bfloat16(), w["self_attn.o_proj.weight"])


def mlp(x, w):
    gate = F.linear(x, w["mlp.gate_proj.weight"])
    up = F.linear(x, w["mlp.up_proj.weight"])
    return F.linear(F.silu(gate) * up, w["mlp.down_proj.weight"])


def walk(w, hidden, anchor, candidates, unary):
    projected = F.linear(hidden, w["candidate_selector.hidden_projection.weight"])
    pred = w["candidate_selector.predecessor_codebook"]
    succ = w["candidate_selector.successor_codebook"]
    result = []
    previous = anchor
    for row, ids, logits in zip(projected, candidates, unary, strict=True):
        # The pinned Triton selector rounds the weighted predecessor to
        # BF16, but adds the dot product to the unary score in FP32.
        correction = succ[ids].float() @ (pred[previous] * row).float()
        scores = cap_edges(logits.float() + correction)
        if not scores.isfinite().all():
            raise ValueError("Non-finite DFlash2 selector scores")
        previous = int(ids[scores.argmax()])
        result.append(previous)
    return result


def propose(w, target, features, anchor, *, normalise=True):
    if not 0 < len(features) <= 2048 - TOKENS - 1:
        raise ValueError("CPU reference supports short contexts only")
    ids = torch.tensor([anchor] + [MASK] * TOKENS)
    embed = target.model.language_model.embed_tokens
    x = embed(ids) if normalise else F.embedding(ids, embed.weight)
    context = norm(F.linear(features, w["fc.weight"]), w["hidden_norm.weight"])
    for i in range(5):
        prefix = f"layers.{i}."
        layer = {k[len(prefix) :]: value for k, value in w.items() if k.startswith(prefix)}
        a = norm(x, layer["input_layernorm.weight"])
        x = x + branch(a, layer, "attention_conv", lambda y: attention(y, context, layer))
        m = norm(x, layer["post_attention_layernorm.weight"])
        x = x + branch(m, layer, "mlp_conv", lambda y: mlp(y, layer))
    hidden = norm(x[1:], w["norm.weight"])
    unary, candidates = target.lm_head(hidden)[:, :VOCAB].topk(16, dim=-1)
    return walk(w, hidden, anchor, candidates, unary)


def accepted_prefix(proposed, expected):
    return _accepted_prefix(proposed, expected, width=TOKENS)


def decode(target, weights, ids, steps):
    """Verify each draft in one target pass. Retain only accepted context."""
    context = list(ids)
    features, greedy = target_features(target, torch.tensor(context))
    anchor = int(greedy[-1])
    records = []
    for _ in range(steps):
        draft = propose(weights, target, features, anchor)
        batch = context + [anchor] + draft
        states, scores = target_features(target, torch.tensor(batch))
        if int(scores[len(context) - 1]) != anchor:
            raise ValueError("Target anchor changed on verification")
        expected = scores[len(context) :].tolist()
        n = accepted_prefix(draft, expected[:-1])
        # A miss supplies a correction. Full acceptance supplies a bonus.
        # Neither has gone through the target yet, so it is the next anchor.
        record = dict(
            prefix=len(context),
            anchor=anchor,
            draft=draft,
            accepted=n,
            next_anchor=expected[n],
            bonus=n == TOKENS,
        )
        print(record, flush=True)
        records.append(record)
        context = batch[: len(context) + 1 + n]
        features = states[: len(context)]
        anchor = expected[n]
    generated = context[len(ids) :] + [anchor]
    # Recompute on exactly the committed sequence, without rejected rows.
    _, baseline = target_features(target, torch.tensor(context))
    expected = baseline[len(ids) - 1 :].tolist()
    return dict(
        steps=records,
        generated=generated,
        greedy=expected,
        parity=generated == expected,
        accepted=sum(r["accepted"] for r in records),
        proposed=TOKENS * steps,
    )


@torch.inference_mode()
def run(checkpoint, draft, output, text, lengths, steps=0):
    import transformers
    from tokenizers import Tokenizer

    if output.exists():
        raise ValueError("Choose a new output file")
    lock = verify_draft(draft)
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(f"Mini verification failed: {errors}")
    ids = Tokenizer.from_file(str(checkpoint / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    if steps < 0 or not ids or len(ids) + (TOKENS + 1) * steps > 128:
        raise ValueError("Use a nonempty prompt and at most 128 total CPU reference positions")
    if not steps and (not lengths or min(lengths) < 1 or max(lengths) + TOKENS > len(ids)):
        raise ValueError("Use a short input with seven or more tokens after every prefix")
    hf_reference.check_rounding(torch, "cpu")
    (name,) = [p["name"] for p in models()[MINI]["files"] if p["name"].startswith("model-")]
    with safe_open(str(checkpoint / name), framework="pt", device="cpu") as weights:
        target, _, source = hf_reference.load(
            torch, checkpoint, weights, "cpu", cpu_projection=CPUProjection()
        )
    data = dict(
        diagnostic=True,
        target_revision=lock["target_revision"],
        draft_revision=lock["revision"],
        transformers=transformers.__version__,
        target_source=source,
        torch=torch.__version__,
        input_ids=ids,
    )
    with safe_open(str(draft / "model.safetensors"), framework="pt", device="cpu") as weights:
        w = {k: weights.get_tensor(k) for k in weights.keys()}
        if len(w) != 81 or any(t.dtype != torch.bfloat16 or not t.isfinite().all() for t in w.values()):
            raise ValueError("Expected 81 finite BF16 draft tensors")
        if steps:
            result = decode(target, w, ids, steps)
            save(output, dict(data, decode=result))
            if not result["parity"]:
                raise ValueError("Speculative output differs from the fresh greedy replay")
            return
        features, greedy = target_features(target, torch.tensor(ids))
        data.update(target_greedy=greedy.tolist(), windows=[])
        for n in lengths:
            # The teacher-forced suffix is valid only until the target itself
            # diverges. Never count later coincidental matches as acceptance.
            anchor = int(greedy[n - 1])
            if ids[n : n + TOKENS] != greedy[n - 1 : n + TOKENS - 1].tolist():
                data["windows"].append(dict(prefix=n, status="non_greedy_suffix"))
                continue
            expected = greedy[n : n + TOKENS].tolist()
            row = dict(prefix=n, status="compared", anchor=anchor, expected=expected)
            for key in ("normalised", "raw"):
                proposed = propose(w, target, features[:n], anchor, normalise=key == "normalised")
                row[key] = dict(proposed=proposed, matching_prefix=accepted_prefix(proposed, expected))
            print(row, flush=True)
            data["windows"].append(row)
    save(output, data)
    if not any(r["status"] == "compared" for r in data["windows"]):
        raise ValueError("No greedy windows available in this prompt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--draft", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--text", default="1, 2, 3, 4, 5, 6, 7, 8, 9, 10")
    p.add_argument("--lengths", nargs="+", type=int, default=[11, 14, 17, 20])
    p.add_argument(
        "--steps", type=int, default=0, help="Run N greedy verification steps instead of fixed windows"
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.checkpoint, args.draft, args.output, args.text, args.lengths, args.steps)
