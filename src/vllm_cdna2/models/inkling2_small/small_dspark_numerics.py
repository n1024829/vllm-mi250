"""CPU arithmetic experiments for Small DSpark. No changes to serving."""

import argparse
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.inkling2 import dspark_cpu, dspark_emulate
from vllm_cdna2.models.inkling2.dspark import SMALL, profile, shapes
from vllm_cdna2.models.inkling2_small import small_dspark_cpu as draft


def reduced(seed=911, length=7):
    c = dict(
        profile(SMALL),
        hidden_size=16,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=4,
        intermediate_size=32,
        markov_rank=8,
        padded_vocab_size=32,
        vocab_size=30,
        sliding_window_size=5,
    )
    rng = torch.Generator().manual_seed(seed)

    def rand(*dims):
        return torch.randn(*dims, generator=rng)

    w = {k: (0.025 * rand(*shape) + int("norm" in k)).bfloat16() for k, shape in shapes(c).items()}
    embed = torch.nn.Embedding.from_pretrained(rand(32, 16).bfloat16())
    head = rand(32, 16).bfloat16()
    for name in ("weight", "bias"):
        w["fold_" + name] = (head.double() @ w["markov_head.hidden_out." + name].double()).bfloat16()
    taps = rand(length, 8, 16).bfloat16()
    return c, w, embed, head, taps, 19


def carried_dot(parts, weights):
    """Model the observed AVX2 BF16 dot using FP32 lanes across rank boundaries.

    Only aligned equal splits, including the 32 and 64 wide reduced fixtures.
    The state passed between ranks is the unfinished vector of sums.
    """
    width = sum(x.size(1) for x in parts)
    lanes = min(64, width)
    if (width not in (32, 64) and width % (64 * draft.TP)) or len(parts) != draft.TP:
        raise ValueError("Unsupported reduction width")
    acc = torch.zeros(len(parts[0]), len(weights[0]), lanes, dtype=torch.float32)
    offset = 0
    for x, weight in zip(parts, weights, strict=True):
        if (
            x.size(1) * draft.TP != width
            or weight.shape != (acc.size(1), x.size(1))
            or len(x) != len(acc)
            or x.dtype != draft.BF
            or weight.dtype != draft.BF
        ):
            raise ValueError("Unaligned rank")
        for t, w in zip(x.split(lanes, 1), weight.split(lanes, 1), strict=True):
            end = offset + t.size(1)
            acc[..., offset:end].addcmul_(t[:, None].float(), w[None].float())
            offset = end % lanes
    while acc.size(-1) > 8:
        left, right = acc.chunk(2, -1)
        acc = left + right
    return sum(acc.unbind(-1)).bfloat16()


def projection(parts, weights, name, *, attention="carry", mlp="carry"):
    policy = attention if name.endswith("o_proj.weight") else mlp
    if policy == "carry":
        return carried_dot(parts, weights)
    if policy not in ("bf16", "fp32"):
        raise ValueError("Unknown projection policy")
    dtype = torch.bfloat16 if policy == "bf16" else torch.float32
    rows = [F.linear(x.to(dtype), w.to(dtype)) for x, w in zip(parts, weights, strict=True)]
    return torch.stack(rows).sum(0, dtype=torch.float32).bfloat16()


def masked(q, k, v, start):
    """Keep masked columns in the softmax and value reduction on every rank."""
    group = q.size(1) // k.size(1)
    keys, values = [x.float().repeat_interleave(group, 1).transpose(0, 1) for x in (k, v)]
    scores = torch.bmm(q.float().transpose(0, 1), keys.transpose(1, 2)) / q.size(-1) ** 0.5
    scores[..., :start] = -torch.inf
    return torch.bmm(scores.softmax(-1), values).transpose(0, 1)


class Paged:
    """Swap just the CPU attention primitive in the isolated staged emulator."""

    explicit = False

    def __call__(self, q, k, v, out, **kw):
        if not self.explicit:
            return dspark_emulate.attention(q, k, v, out, **kw)
        block, window = kw["block"], kw["window"]
        for i, end in enumerate(kw["cache_seqlens"].tolist()):
            start = max(0, end - window) if window else 0
            rows = slice(i * block, (i + 1) * block)
            keys, values = [a[kw["block_table"][i]].flatten(0, 1)[:end] for a in (k, v)]
            out[rows].copy_(masked(q[rows], keys, values, start).reshape(block, -1))


def joint_head(model, stages, anchor):
    """Re-run the staged head with one FP32 dot per gate, using only its own hidden inputs."""
    head = model.model.markov_head
    hidden = stages["hidden"]
    trace = {k: v for k, v in stages.items() if not k.startswith("state.")}
    state = hidden.new_zeros(1, model.config.markov_rank)
    prev = torch.tensor([anchor])
    logits = model.compute_base_logits(hidden)
    tokens = []
    for j, row in enumerate(hidden):
        data = torch.cat((state[0], head.markov_w1(prev)[0], row, trace["f_rnn"]))
        raw = F.linear(data.float(), head.rnn_proj.weight.float(), head.rnn_proj.bias.float())
        state, latent = dspark_emulate.gate(raw[None], state)
        trace[f"state.{j}"] = state[0]
        bias = torch.addmm(head.fold_bias, latent, head.fold_weight.T)
        prev = model.markov_argmax(logits[j : j + 1], bias)
        tokens.append(prev.item())
    return tokens, trace


def compare(actual, control):
    stats = draft.compare(actual, control)
    changes = {}
    for key, row in actual[1].items():
        ref = control[1][key]
        if row.dtype != ref.dtype:
            raise ValueError(f"Different dtype for {key}")
        changes[key] = int((row != ref).sum())
    return dict(
        **stats, changed=changes, exact=stats["matching_positions"] == 7 and not any(changes.values())
    )


def check_baseline(old, paths, anchor, control):
    """Verify the original recorded errors as well as the ID sequences."""
    if old["independent"] != control[0] or anchor != old["anchor"]:
        raise ValueError("Different unsharded Small replay")
    for path, key in (("tp8", "tp8_vs_independent"), ("stock", "stock_cpu_vs_independent")):
        observed = {k: v for k, v in paths[path].items() if k not in ("changed", "exact")}
        if observed != old[key]:
            raise ValueError(f"Different {path} baseline at length {old['context']}")


def staged_cases(stock, paged, taps, anchor, control, *, ablate):
    """Temporarily align the staged rotary table, attention and Markov arithmetic."""
    model = stock.draft
    cache = model.model.cos_sin_cache
    original = cache.clone()
    d = model.config.head_dim
    freq = model.config.rope_theta ** (-torch.arange(0, d, 2).float() / d)
    phase = torch.arange(len(cache))[:, None] * freq
    results = {}
    try:
        results["stock"] = compare(stock(taps, anchor), control)
        if ablate:
            paged.explicit = True
            results["stock_masked"] = compare(stock(taps, anchor), control)
            paged.explicit = False
        cache.copy_(torch.cat((phase.cos(), phase.sin()), -1))
        if ablate:
            results["stock_rope"] = compare(stock(taps, anchor), control)
        paged.explicit = True
        split = stock(taps, anchor)
        results["stock_rope_masked"] = compare(split, control)
        results["staged_aligned"] = compare(joint_head(model, split[1], anchor), control)
    finally:
        cache.copy_(original)
        paged.explicit = False
    return results


@torch.inference_mode()
def run(directory, site, baseline=None):
    paged = Paged()
    pin, c, w, embedding, head, stock, rng = draft.fixture(directory, site, attention_fn=paged)
    history = read(baseline) if baseline else None
    if history is not None and (
        history["draft"] != pin or [r["context"] for r in history["cases"]] != [9, 33, 1025]
    ):
        raise ValueError("Use the original three Small cases and draft")
    report = dict(
        device="cpu",
        torch=torch.__version__,
        cpu=torch.backends.cpu.get_cpu_capability(),
        threads=torch.get_num_threads(),
        draft=pin,
        baseline_sha256=sha(baseline) if baseline else None,
        target_loaded=False,
        synthetic=["target_features", "anchor_embedding", "lm_head"],
        qualified=False,
        cases=[],
    )
    held_out = torch.Generator().manual_seed(20261214)
    for seed, gen, lengths in ((815, rng, [9, 33, 1025]), (20261214, held_out, [17, 1024, 1026])):
        for i, n in enumerate(lengths):
            print("Replaying seed", seed, "context", n, flush=True)
            taps = torch.randn(n, len(c["target_layer_ids"]), c["hidden_size"], generator=gen).bfloat16()
            anchor = n % 64
            args = c, w, embedding, head, taps, anchor
            control = dspark_cpu.reference(*args)
            original = seed == 815
            paths = staged_cases(stock, paged, taps, anchor, control, ablate=original)
            paths["tp8"] = compare(draft.tp_forward(*args), control)
            if original and history is not None:
                check_baseline(history["cases"][i], paths, anchor, control)
            fp32 = partial(projection, attention="fp32", mlp="fp32")
            paths["tp8_fp32"] = compare(draft.tp_forward(*args, projection=fp32), control)
            if original:
                paths["tp8_carry"] = compare(draft.tp_forward(*args, projection=projection), control)
                paths["tp8_carry_masked"] = compare(
                    draft.tp_forward(*args, projection=projection, attend=masked), control
                )
            paths["tp8_aligned"] = compare(
                draft.tp_forward(*args, projection=projection, attend=masked, joint_rnn=True), control
            )
            ok = paths["tp8_aligned"]["exact"] and paths["staged_aligned"]["exact"]
            print("Aligned both", ok, flush=True)
            report["cases"].append(
                dict(
                    feature_seed=seed,
                    context=n,
                    anchor=anchor,
                    independent=control[0],
                    elements=sum(t.numel() for t in control[1].values()),
                    paths=paths,
                    exact=ok,
                )
            )
    report["exact"] = all(r["exact"] for r in report["cases"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("site", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Use a new report path")
    torch.set_num_threads(4)
    report = run(args.directory, args.site, args.baseline)
    save(args.report, report)
    if not report["exact"]:
        raise SystemExit("At least one CPU candidate differs from the unsharded calculation")
