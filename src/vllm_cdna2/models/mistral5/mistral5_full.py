"""Offline full-vocabulary and full-expert Mistral 5 draft validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from vllm_cdna2.io import save, sha
from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.kernels.common.reference import packed_cpu
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5_probe import compare, fingerprint, sub


def vocabulary(hidden, weight):
    # CPU reference uses independent contiguous chunks and a global stable sort.
    x = hidden.float().flatten()
    ref = torch.cat([torch.mv(chunk.float(), x) for chunk in weight.split(2048)])
    scores = vocab.logits(hidden, weight, tp=8)[0]
    compare(scores, ref)
    expected = ref.argsort(descending=True, stable=True)[:10]
    for tp in (1, 2, 4, 8):
        values, winners = vocab.distributed_topk(scores, 10, tp)
        compare((values, winners), (ref[expected], expected))
    return dict(
        top10=expected.tolist(),
        scores=ref[expected].tolist(),
        checked=len(ref),
        logits_sha256=fingerprint(scores),
        margin=float(ref[expected[0]] - ref[expected[1]]),
    )


def feedback(cfg, w, ready, token):
    _, hidden, _ = draft.inputs(cfg)
    state = token, hidden, None
    report = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(3):
            step = draft.prepare(*state, w, cfg)
            start = perf_counter()
            _, ref, kv = draft.finish(step, w, cfg, head=lambda *_: None)
            candidates = vocabulary(ref, w["output.weight"])
            reference_seconds = perf_counter() - start
            start = perf_counter()
            fast_step, state = draft.optimized_step(state, ready, cfg, pool)
            elapsed = perf_counter() - start
            compare(step, fast_step)
            compare(state, (candidates["top10"][0], ref, kv))
            report.append(
                dict(
                    **candidates,
                    token=state[0],
                    cache_rows=len(kv),
                    experts=step[-1][0].tolist(),
                    hidden_sha256=fingerprint(ref),
                    cache_sha256=fingerprint(kv),
                    optimized_seconds=elapsed,
                    reference_with_checks_seconds=reference_seconds,
                )
            )
            print("feedback", i + 1, state[0], "top5", candidates["top10"][:5], flush=True)
    return report


def experts(cfg, w):
    """Exercise all complete draft matrices, plus independent first/last row decodes."""
    t = sub(w, "mtp_layers.0.")
    moe = cfg["moe"]
    latent, inner = moe["expert_latent_dim"], moe["expert_hidden_dim"]
    count = moe["num_experts"]
    x = torch.linspace(-0.25, 0.25, latent).to(cpu.BF)[None]
    checks = 0
    for i, (n, k) in enumerate(((inner, latent), (latent, inner)), 1):
        p = packed.Projection("mxfp4", count, n, k, 1)
        for e in range(count):
            key = f"experts.{e}.w{i}."
            raw, scales = t[key + "weight"], t[key + "weight_scale"]
            if raw.shape != p.weight_shape[1:] or scales.shape != p.scale_shape[1:] or (scales == 255).any():
                raise ValueError(f"Invalid expert layout {key}")
            idx = [0, n - 1]
            compare(fast._decode_pairs(raw[idx], scales[idx]), packed_cpu.decode(p, raw[idx], scales[idx]))
            checks += 2 * k
    all_slots = []
    for start in range(0, count, 32):
        ids = torch.arange(start, min(start + 32, count))[None]
        # Deliberately exercise all experts without treating this as a real router decision.
        all_slots.append(fast.routed_slots(x, ids, t, cfg["squared_relu_tanh_clamp_scale"]))
        if start % 128 == 0:
            print("experts", start, flush=True)
    out = torch.cat(all_slots, 1)
    if not torch.isfinite(out).all() or not out.any(-1).all():
        raise ValueError("Non-finite or empty expert result")
    return dict(count=count, decoded_words=checks, results=out.numel(), output_sha256=fingerprint(out))


def split_expert(cfg, w, e):
    """Simulate column-parallel W1 and row-parallel W2 with FP32 collective sums."""
    t = sub(w, f"mtp_layers.0.experts.{e}.")
    a, sa, b, sb = (t[k] for k in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"))
    x = cpu.mx_input(torch.linspace(-0.5, 0.5, len(b)).to(cpu.BF)[None])
    limit = cfg["squared_relu_tanh_clamp_scale"]
    hidden = cpu.mx_input(cpu.activate(fast._expert_dot(x, a, sa), limit, routed=True))
    full = torch.cat(
        [
            fast._decode_pairs(r, s).float() @ hidden[0].float()
            for r, s in zip(b.split(256), sb.split(256), strict=True)
        ]
    )
    results = []
    for tp in (2, 4, 8):
        if len(a) % (32 * tp):
            raise ValueError("Tensor-parallel split would bisect a scale group")
        pieces = []
        for wr, sr, wc, sc in zip(a.chunk(tp), sa.chunk(tp), b.chunk(tp, 1), sb.chunk(tp, 1), strict=True):
            h = cpu.mx_input(cpu.activate(fast._expert_dot(x, wr, sr), limit, routed=True))
            pieces.append(
                (
                    h,
                    torch.cat(
                        [
                            fast._decode_pairs(r, s).float() @ h[0].float()
                            for r, s in zip(wc.split(256), sc.split(256), strict=True)
                        ]
                    ),
                )
            )
        compare(torch.cat([h for h, _ in pieces], 1), hidden)
        reduced = torch.stack([y for _, y in pieces]).sum(0)
        relative = (reduced - full).norm() / full.norm()
        if not torch.isfinite(relative) or relative > 1e-5:
            raise ValueError("Split expert reduction failed")
        results.append(dict(tp=tp, relative_l2=relative.item(), max_abs=(reduced - full).abs().max().item()))
    return results


def run(name, root):
    tokenizer = vocab.tokenizer(root.parent / "tekken.json")
    prompts = [
        "The capital of France is",
        "def add(a, b):\n    return",
        "125 + 17 =",
        "Bonjour à tous !",
        '{"answer":',
        "東京 🌍",
    ]
    encoded = [tokenizer.encode_ordinary(s) for s in prompts]
    if [tokenizer.decode(ids) for ids in encoded] != prompts:
        raise ValueError("Text failed Tekken round trip")
    cfg, w, manifest = store.load(root, name)
    size = cfg["vocab_size"]
    if tokenizer.n_vocab != size or any(w[key].shape != (size, cfg["dim"]) for key in store.VOCAB):
        raise ValueError("Vocabulary mismatch")
    for key in store.VOCAB:
        if not all(torch.isfinite(block).all() for block in w[key].split(2048)):
            raise ValueError("Invalid vocabulary matrix")
    ready = fast.prepare(w)
    results = dict(
        model=name,
        manifest=manifest,
        synthetic_hidden=True,
        acceptance_measured=False,
        torch=torch.__version__,
        tokenizer_sha256=store.TEKKEN,
        round_trips=encoded,
        sources={
            Path(p).name: sha(p)
            for p in (__file__, store.__file__, draft.__file__, fast.__file__, cpu.__file__, vocab.__file__)
        },
    )
    results["steps"] = feedback(cfg, w, ready, 512)
    results["text_seed_steps"] = feedback(cfg, w, ready, encoded[0][-1])
    results["splits"] = split_expert(cfg, w, results["steps"][0]["experts"][0])
    results["experts"] = experts(cfg, w)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("nano", "flash"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists() or not __debug__:
        cli.error("Use assertions and a fresh output")
    torch.set_num_threads(2)
    with torch.inference_mode():
        save(args.output, run(args.name, Path("staging/mistral5") / args.name))
