"""Replay bounded full-width Mistral 5 components on CPU with real weights and synthetic inputs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm_cdna2.catalog import DATA, MISTRAL5
from vllm_cdna2.io import save, sha
from vllm_cdna2.kernels.common.reference.reference import e2m1
from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft

# Only these pure CPU functions are compiled from the verified files. No imports
# from the checkout, GPU initialization, remote code loading or network access.
SOURCES = {
    "moe.py": (
        "4a1eeb196129d38ae5d60f25ab56096e0ea967b0be123df62cde865e15f0c620",
        ("sigmoid_bias_routing", "clamped_relu2"),
    ),
    "model.py": (
        "d946533e0630c027fc307a96bff44608f4d3198eb8882cbddb5fe07d93151348",
        ("mxfp8_scale_exponents", "quantize_weight_to_mxfp8"),
    ),
    "gdp.py": (
        "9ebe8e459f49a91a97efcae263511f48df8dcc3a25cf14b0d84a7f399059f3b9",
        ("compute_log_decay", "_expand_householder_updates"),
    ),
}


def controls(folder):
    env = dict(
        torch=torch,
        F=F,
        RouterBiasSpace=str,
        MXFP8_VALUE_DTYPE=cpu.FP8,
        current_platform=SimpleNamespace(is_cuda=lambda: False),
    )
    for file, (checksum, functions) in SOURCES.items():
        data = (folder / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Expected pinned {file} from {fixtures.FORK}")
        tree = ast.parse(data)
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in functions]
        exec(compile(tree, file, "exec"), env)
    return SimpleNamespace(**env)


def fingerprint(t):
    if not torch.isfinite(t).all():
        raise ValueError("Non-finite result")
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load(root, lock):
    fixtures.stage(root, lock, True)
    types = {"U8": torch.uint8, "BF16": cpu.BF, "F32": torch.float32}
    folder = root / ("draft" if "cases" in lock else "sample")
    return {
        key: torch.from_file(
            str(folder / (key + ".bin")),
            size=t["length"] // fixtures.SIZES[t["dtype"]],
            dtype=types[t["dtype"]],
        ).view(t["shape"])
        for key, t in lock["ranges"].items()
    }


def sub(tensors, prefix):
    return {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)}


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def dense_slots(x, up, down, limit, ref, *, bf16_dot=False):
    """Independent dense FP32 matrix-vector control, decoding in original expert order."""
    lut = torch.tensor([e2m1(i) for i in range(16)])

    def dot(a, pair, index):
        w, s = (t[index] for t in pair)
        # Bound the temporary int64 indices and the dense control matrix.
        pieces = []
        for raw, exp in zip(w.split(256), s.split(256)):
            codes = torch.stack((raw % 16, raw // 16), -1).flatten(1)
            matrix = lut[codes.long()] * (2.0 ** (exp.float() - 127)).repeat_interleave(32, -1)
            if bf16_dot:
                partial = torch.bmm(matrix.to(cpu.BF)[None], a.view(1, -1, 1))
                pieces.append(partial.flatten())
            else:
                pieces.append(matrix @ a.float())
        return torch.cat(pieces).to(cpu.BF)

    def prepare(a):
        blocks = a.float().view(-1, 32)
        peak = blocks.abs().amax(-1, keepdim=True)
        scale = (2.0 ** torch.ceil(torch.log2((peak.double() / 448).clamp_min(2.0**-127)))).float()
        return ((blocks / scale).to(cpu.FP8).float() * scale).flatten().to(cpu.BF)

    y = []
    for i in range(len(up[0])):
        hidden = dot(prepare(x), up, i)
        act = cpu.activate(hidden, limit, routed=True)
        if ref:
            compare(act, ref.clamped_relu2(hidden, limit))
        y.append(dot(prepare(act), down, i))
    return torch.stack(y)[None]


def attention(x, t, cfg, generator, *, select=cpu.sparse_indices):
    """One live query just beyond the sparse cutoff with a synthetic prefix."""
    idx = sub(t, "indexer.")
    dim, heads, limit = (cfg["dsa"][key] for key in ("head_dim", "n_heads", "topk"))

    def norm(a, name):
        return F.layer_norm(
            a.float(),
            (a.shape[-1],),
            idx[name + ".weight"].float(),
            idx[name + ".bias"].float(),
            cfg["dsa"]["norm_eps"],
        ).to(cpu.BF)

    def history(a):
        return torch.cat((torch.randn(limit + 5, a.size(-1), generator=generator).to(cpu.BF), a))

    iq = cpu.linear(norm(x, "q_input_norm"), idx, "wq_b").view(heads, dim)
    ik = norm(cpu.linear(x, idx, "wk"), "k_norm")
    weights = cpu.linear(x, idx, "weights_proj")[0]
    index_rows = cpu.fp8_rows(history(ik))
    end = len(index_rows)
    ids = select(iq, weights, index_rows, limit, end)
    q = cpu.linear(x, t, "wq").view(cfg["n_heads"], cfg["head_dim"])
    kv = torch.cat([cpu.linear(x, t, p) for p in ("wk", "wv")], dim=-1)
    cache = cpu.fp8_rows(history(kv))
    y = cpu.sparse_mqa(q, cache, ids, end)
    # Dense masked softmax in chronological order, independent of sparse gather order.
    k, v = cpu.unpack_rows(cache).chunk(2, -1)
    score = q.float() @ k.T / cfg["head_dim"] ** 0.5
    mask = torch.ones(end, dtype=torch.bool)
    mask[ids] = False
    baseline = score.masked_fill(mask, -torch.inf).softmax(-1) @ v
    torch.testing.assert_close(y.float(), baseline, rtol=0.005, atol=2e-5)
    return cpu.linear(y.view(1, -1), t, "wo"), dict(
        rows=end, selected=len(ids), cache_bytes=cache.numel(), selected_sha256=fingerprint(ids)
    )


def moe_block(t, cfg, experts, ref, *, optimized=False):
    """Evaluate the first sparse-attention plus shortcut MoE block, checkpoint index 5."""
    g = torch.Generator().manual_seed(512)
    streams = torch.randn(1, 3, cfg["dim"], generator=g).to(cpu.BF)
    moe, limit = cfg["moe"], cfg["squared_relu_tanh_clamp_scale"]
    discount = cfg["residual"]["wide_residual"]["retention"]["max_forget"]

    def read(key, norm):
        return cpu.wide_read(streams, t[key + ".read_logit"], t[norm + ".weight"], cfg["norm_eps"])

    shortcut = read("shortcut_moe_reader", "shortcut_moe_pre_norm")
    logits = F.linear(shortcut.float(), t["gate.weight"].float())
    gains, ids = cpu.route(logits, t["router_biases"], moe)
    if ids[0].tolist() != experts:
        raise ValueError(f"Router drift, got {ids.tolist()}")
    if ref:
        expected = ref.sigmoid_bias_routing(
            shortcut,
            logits,
            len(experts),
            True,
            router_biases=t["router_biases"],
            routed_scale=moe["routed_scale"],
            bias_space=moe["router_bias_space"],
            is_padding=torch.tensor([False]),
        )
        compare((gains, ids), expected)

    def shared_path(select=cpu.sparse_indices):
        x = read("attention_connection.reader", "attention_norm")
        attn, stats = attention(x, sub(t, "attention."), cfg, g, select=select)
        updated = cpu.wide_write(streams, attn, t, "attention_connection", discount)
        ffn = cpu.wide_read(
            updated, t["ffn_connection.reader.read_logit"], t["ffn_norm.weight"], cfg["norm_eps"]
        )
        shared = cpu.linear(ffn, t, "shared_experts.w1")
        shared = cpu.linear(cpu.activate(shared, limit, routed=False), t, "shared_experts.w2")
        return updated, shared, stats

    if optimized:
        from vllm_cdna2.models.mistral5.mistral5_fast import branches, sparse_indices

        (updated, shared, stats), (routed, slots) = branches(
            shortcut, gains, ids, t, cfg, lambda: shared_path(sparse_indices)
        )
        result = cpu.wide_write(updated, shared.float() + routed.float(), t, "ffn_connection", discount)
        return dict(
            experts=experts,
            gain_sum=gains.sum().item(),
            slot_words=slots.numel(),
            output_sha256=fingerprint(result),
            slot_sha256=fingerprint(slots),
            attention=stats,
        )
    updated, shared, stats = shared_path()
    latent = cpu.linear(shortcut, t, "routed_expert_down_proj")
    banks = [cpu.bank(t, experts, p) for p in (1, 2)]
    slots = cpu.expert_slots(latent, ids, experts, *banks, limit)
    control = dense_slots(latent, *banks, limit, ref)
    error = (control.float() - slots.float()).abs()
    # The packed CPU adapter uses BF16 bmm. Isolate any reduction-order
    # difference by keeping the control's independent decode and activation.
    if error.any():
        compare(slots, dense_slots(latent, *banks, limit, ref, bf16_dot=True))
    rel = error.norm() / control.float().norm()
    if not torch.isfinite(rel) or rel > 0.001:
        raise ValueError(f"Routed relative L2 error {rel.item()}")
    mixed = (slots.float() * gains[..., None]).sum(1).to(cpu.BF)
    normed = cpu.rms(mixed, t["routed_expert_norm.weight"], cfg["norm_eps"])
    routed = cpu.linear(normed, t, "routed_expert_up_proj")
    result = cpu.wide_write(updated, shared.float() + routed.float(), t, "ffn_connection", discount)
    return dict(
        experts=experts,
        gain_sum=gains.sum().item(),
        slot_words=slots.numel(),
        dense_differences=int(error.count_nonzero()),
        max_abs=error.max().item(),
        relative_l2=rel.item(),
        differing_slots=error.nonzero()[:8].tolist(),
        output_sha256=fingerprint(result),
        slot_sha256=fingerprint(slots),
        attention=stats,
    )


def check_gdp_state(x, a, cfg, ref, snaps):
    """Expand with Mistral's step layout and track the transposed state in FP64."""
    heads, count = cfg["n_v_heads"], cfg["num_householder"]
    width = cfg["conv_kernel_size"]

    def convolution(part, updates, dim):
        raw = cpu.linear(x, a, "w" + part)
        windows = F.pad(raw, (0, 0, width - 1, 0)).unfold(0, width, 1)
        values = F.silu((windows.float() * a[part + "_conv1d.weight"].float()).sum(-1)).to(cpu.BF)
        return values.view(len(x), heads, updates, dim)

    q = convolution("q", 1, cfg["qk_head_dim"]).squeeze(2)
    k = convolution("k", count, cfg["qk_head_dim"])
    v = convolution("v", count, cfg["v_head_dim"])
    beta = cpu.linear(x, a, "w_beta").float().view(len(x), heads, count).sigmoid()
    decay = cpu.linear(x, a, "w_decay")
    args = (a["decay.A_log"], decay, a["decay.dt_bias"], cfg["decay"]["lower_bound"])
    log_decay = ref.compute_log_decay(*args)
    compare(log_decay, cpu.decay_logits(*args))
    expanded = ref._expand_householder_updates(q, k, v, log_decay, beta)
    state = torch.zeros_like(snaps[0].memory.transpose(-1, -2), dtype=torch.float64)
    worst = 0.0
    for i, (_, key, value, log, rate) in enumerate(zip(*(t[0] for t in expanded))):
        state *= log.double().exp()[:, None, None]
        key = F.normalize(key.double(), dim=-1)
        predicted = torch.einsum("hk,hkv->hv", key, state)
        state += torch.einsum("h,hk,hv->hkv", rate.double(), key, value.double() - predicted)
        if (i + 1) % count == 0:
            actual = snaps[i // count].memory.transpose(-1, -2).double()
            torch.testing.assert_close(actual, state, rtol=1e-5, atol=1e-6)
            worst = max(worst, (actual - state).abs().max().item())
    return worst


def recurrent(t, cfg, ref):
    """Verify a four-token window, then restore at every possible draft acceptance length."""
    g = torch.Generator().manual_seed(3)
    streams = torch.randn(5, 3, cfg["dim"], generator=g).to(cpu.BF)
    x = cpu.wide_read(
        streams, t["attention_connection.reader.read_logit"], t["attention_norm.weight"], cfg["norm_eps"]
    )
    a = sub(t, "attention.")
    y, snaps = cpu.gdp(x, a, cfg)
    max_abs = check_gdp_state(x, a, cfg["gdp"], ref, snaps) if ref else None
    for accepted in range(cfg["mtp"]["depth"] + 1):
        start = 1 + accepted
        tail, resumed = cpu.gdp(x[start:], a, cfg, snaps[accepted])
        compare(tail, y[start:])
        compare(resumed[-1].memory, snaps[-1].memory)
        compare(resumed[-1].conv, snaps[-1].conv)
    output = cpu.wide_write(
        streams, y, t, "attention_connection", cfg["residual"]["wide_residual"]["retention"]["max_forget"]
    )
    return dict(
        tokens=len(x),
        restores=cfg["mtp"]["depth"] + 1,
        output_sha256=fingerprint(output),
        fp64_state_max_abs=max_abs,
        state_sha256=fingerprint(snaps[-1].memory),
    )


def prefixes(tensors, ref):
    results = {}
    for key in ("layers.1.ffn.ffn.w1", "layers.1.ffn.ffn.w2", "mtp_linear"):
        w = tensors[key + ".weight"]
        x = torch.linspace(-1.0, 1.0, w.shape[1]).view(1, -1).to(cpu.BF)
        results[key] = fingerprint(cpu.linear(x, tensors, key))
    scaled = 0
    for key, scale in tensors.items():
        if not key.endswith(".qscale_weight"):
            continue
        weight = tensors[key.removesuffix(".qscale_weight") + ".weight"]
        if ref:
            q, s = cpu.mx_weight(weight, scale)
            q_ref, s_ref = ref.quantize_weight_to_mxfp8(weight, scale)
            compare((q.view(torch.uint8), s), (q_ref.view(torch.uint8), s_ref))
        scaled += weight.numel()
    return dict(prefix_sha256=results, scaled_values=scaled)


def run_draft(name, root, ref):
    model, lock = fixtures.fixture(name, draft=True)
    tensors = load(root, lock)
    cfg = model["config"]
    steps = []
    state = draft.inputs(cfg)
    for i, case in enumerate(lock["cases"]):
        step = draft.prepare(*state, tensors, cfg)
        if step[-1][0].tolist() != case["experts"]:
            raise ValueError(f"Draft router changed at step {i}")
        if ref:
            shortcut, gains, ids = step[3:]
            logits = F.linear(shortcut.float(), tensors["mtp_layers.0.gate.weight"].float())
            expected = ref.sigmoid_bias_routing(
                shortcut,
                logits,
                ids.size(1),
                True,
                router_biases=tensors["mtp_layers.0.router_biases"],
                routed_scale=cfg["moe"]["routed_scale"],
                bias_space=cfg["moe"]["router_bias_space"],
                is_padding=torch.tensor([False]),
            )
            compare((gains, ids), expected)
        token, hidden, cache = draft.finish(step, tensors, cfg)
        if token != case["token"] or len(cache) != i + 1:
            raise ValueError(f"Draft token or cache changed at step {i}")
        if i:
            compare(cache[:-1], state[2])
        steps.append(
            dict(
                token=token,
                experts=case["experts"],
                cache_rows=len(cache),
                hidden_sha256=fingerprint(hidden),
                cache_sha256=fingerprint(cache),
            )
        )
        state = token, hidden, cache
    return dict(
        model=lock["id"],
        revision=lock["revision"],
        torch=torch.__version__,
        device_execution=False,
        fork=fixtures.FORK if ref else None,
        lock_sha256=sha(DATA / f"mistral5-{name}-draft.lock.json"),
        sources={Path(f).name: sha(f) for f in (__file__, cpu.__file__, fixtures.__file__, draft.__file__)},
        audit=fixtures.audit(root, model, lock),
        vocabulary_rows=len(tensors["output.weight"]),
        steps=steps,
    )


def run(name, root, ref):
    model, lock = fixtures.fixture(name)
    tensors = load(root, lock)
    cfg = model["config"]
    return dict(
        model=lock["id"],
        revision=lock["revision"],
        torch=torch.__version__,
        device_execution=False,
        fork=fixtures.FORK if ref else None,
        lock_sha256=sha(DATA / f"mistral5-{name}.lock.json"),
        sources={Path(f).name: sha(f) for f in (__file__, cpu.__file__, fixtures.__file__)},
        audit=fixtures.audit(root, model, lock),
        **prefixes(tensors, ref),
        recurrent=recurrent(sub(tensors, "layers.0."), cfg, ref),
        sparse_block=moe_block(sub(tensors, "layers.5."), cfg, lock["experts"], ref),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=MISTRAL5)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--draft", action="store_true", help="Replay the separate restricted-vocabulary fixture")
    cli.add_argument("--source", type=Path, help="Pinned directory with moe.py, model.py and gdp.py")
    args = cli.parse_args()
    if not __debug__ or args.output.exists():
        cli.error("Use enabled assertions and a fresh report path")
    torch.set_num_threads(2)
    with torch.inference_mode():
        runner = run_draft if args.draft else run
        result = runner(args.name, args.root, controls(args.source) if args.source else None)
    save(args.output, result)
    print(json.dumps(result, indent=2))
