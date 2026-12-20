"""GPU screening for canonical synthetic weight layouts."""

import math
import statistics
from types import SimpleNamespace

from vllm_cdna2.io import save, save_rows
from vllm_cdna2.kernels.common.reference.numerics import activation, bf16, combine, expert, route
from vllm_cdna2.kernels.common.reference.reference import decode, error_metrics, matmul, stable_topk
from vllm_cdna2.plugin import capability


def gpu():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("GPU worker requires ROCm PyTorch") from error
    devices = capability(torch)
    if not devices or not all(item["supported"] for item in devices):
        raise RuntimeError("Expected visible gfx90a devices")
    return torch, devices


def timed(torch, function, count=7):
    function()
    torch.cuda.synchronize()
    values = []
    for _ in range(count):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return values


def test_device(torch, devices, trial, output):
    for device in devices:
        a = torch.ones((16, 16), device=f"cuda:{device['index']}", dtype=torch.bfloat16)
        if (a @ a).sum().item() != 4096:
            raise RuntimeError("BF16 device smoke failed")
    peer = None
    if len(devices) > 1:
        peer = torch.cuda.can_device_access_peer(0, 1)
        value = torch.tensor([123], device="cuda:0").to("cuda:1").item()
        if value != 123:
            raise RuntimeError("Cross-device copy failed")
    save(
        output / "dispatch.json",
        {"devices": devices, "torch": torch.__version__, "hip": torch.version.hip, "peer_access": peer},
    )
    return {"verdict": "pass", "coverage": "BF16 and device copy smoke"}


def _allreduce(rank, rendezvous, output):
    import os
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    import time

    from vllm_cdna2.io import read

    path = output / f"worker-{rank}.json"
    visible = os.environ["ROCR_VISIBLE_DEVICES"].split(",")
    if len(set(visible)) != 2 or len(visible) != 2:
        raise ValueError("Expected two distinct ROCr indices")
    save(
        path,
        dict(
            rank=rank,
            rocr=int(visible[rank]),
            nccl_p2p_disable=os.getenv("NCCL_P2P_DISABLE"),
            hip=torch.version.hip,
            rccl=torch.cuda.nccl.version(),
            device=torch.cuda.get_device_name(rank),
        ),
    )
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        value = torch.full((1024,), rank + 1.0, dtype=torch.bfloat16, device=f"cuda:{rank}")
        torch.cuda.synchronize()
        start = time.monotonic()
        dist.all_reduce(value)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if not torch.all(value == 3).item():
            raise RuntimeError("Incorrect two-rank RCCL reduction")
        save(path, dict(read(path), verdict="pass", cold_allreduce_seconds=elapsed))
    finally:
        dist.destroy_process_group()


def collective(torch, output):
    torch.multiprocessing.spawn(
        _allreduce, args=((output / "rendezvous").resolve().as_uri(), output), nprocs=2
    )
    import os

    from vllm_cdna2.io import read

    workers = [read(output / f"worker-{i}.json") for i in range(2)]
    if any(
        r["rank"] != i or r["verdict"] != "pass" or r["nccl_p2p_disable"] != os.getenv("NCCL_P2P_DISABLE")
        for i, r in enumerate(workers)
    ):
        raise ValueError("Mismatched collective evidence")
    save(
        output / "dispatch.json",
        {"ranks": 2, "backend": "RCCL via torch.distributed nccl", "elements": 1024, "workers": workers},
    )
    return {"verdict": "pass", "coverage": "two-rank BF16 all-reduce"}


def dynamic_tap_check(torch, batch_rows, seed):
    """Compare Mini's 96 per-token tap coefficients at its 2304-wide input."""
    from vllm_cdna2.models.inkling2.backend.sconv import Inkling2ShortConv

    def tensor(rows, seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(rows, 2304, generator=generator, device="cpu").bfloat16().cuda()

    conv = SimpleNamespace(dynamic=True, weight_proj=tensor(96, seed))
    prefix = tensor(65, seed + 1)
    x = torch.cat([prefix, tensor(batch_rows - 65, seed + 2)])
    solo = Inkling2ShortConv.dynamic_taps(conv, prefix)
    batch = Inkling2ShortConv.dynamic_taps(conv, x)
    if (
        solo.shape != (65, 96)
        or batch.shape != (batch_rows, 96)
        or batch.dtype != torch.bfloat16
        or solo.dtype != torch.bfloat16
    ):
        raise ValueError("Unexpected dynamic tap projection shape or dtype")
    mismatches = (solo.view(torch.int16) != batch[:65].view(torch.int16)).sum().item()
    finite = torch.isfinite(batch).all().item() and torch.isfinite(solo).all().item()
    conv.dynamic = False
    static_noop = Inkling2ShortConv.dynamic_taps(conv, x[:65]) is None
    return {
        "stage": "attention_batch",
        "case": "dynamic_taps",
        "geometry": [65, batch_rows],
        "mismatched_bf16_values": mismatches,
        "static_noop": static_noop,
        "finite": finite,
        "verdict": "pass" if mismatches == 0 and static_noop and finite else "failed",
    }


def attention_batch_checks(torch):
    """Run the two 0018 kernels at the actual 65-row and 130-row shapes on gfx90a."""
    from vllm_cdna2.models.inkling2.backend.ops.attn_res import attn_res
    from vllm_cdna2.models.inkling2.backend.ops.linear import linear_k_groups

    generator = torch.Generator(device="cpu").manual_seed(20261211)

    def tensor(shape, dtype):
        return torch.randn(shape, generator=generator, device="cpu").to(device="cuda", dtype=dtype)

    x = tensor((130, 2048), torch.bfloat16)
    weight = tensor((512, 2048), torch.bfloat16)
    last = tensor((130, 512), torch.bfloat16)
    addend = tensor(last.shape, torch.bfloat16)
    stack = tensor((5, 130, 512), torch.bfloat16)
    queries = tensor((3, 512), torch.float32)
    norm = tensor(queries.shape, torch.float32)

    def residual(tokens):
        return attn_res(
            stack[:, :tokens].contiguous(), last[:tokens], addend[:tokens], queries, norm, 1e-6, True
        )

    pairs = [
        (
            "attention_projection",
            linear_k_groups(x[:65], weight, x.dtype),
            linear_k_groups(x, weight, x.dtype)[:65],
        ),
        ("attention_residual", residual(65), residual(130)[:, :65]),
    ]
    for case, solo, batch in pairs:
        mismatches = (solo.view(torch.int16) != batch.view(torch.int16)).sum().item()
        yield {
            "stage": "attention_batch",
            "case": case,
            "geometry": [65, 130],
            "mismatched_bf16_values": mismatches,
            "verdict": "failed" if mismatches else "pass",
        }


def plugin_smoke(torch, output):
    """Exercise the actual packed serving kernels, including activation rounding."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _quantize_rows, project

    ids = torch.tensor([[0], [0]], device="cuda", dtype=torch.int32)
    routing = moe_align_block_size(
        ids,
        16,
        1,
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        pad_sorted_ids=True,
        ignore_invalid_experts=True,
    )
    x = torch.ones((2, 64), device="cuda", dtype=torch.bfloat16)
    x[1].neg_()
    unit = torch.ones(1, device="cuda", dtype=torch.float32)
    rows = []
    for fmt in ("nvfp4", "mxfp8"):
        nv = fmt == "nvfp4"
        # E2M1 0x2 and E4M3 0x38 both encode +1. Each expected dot is +/-64.
        w = torch.full((1, 32, 32 if nv else 64), 0x22 if nv else 56, dtype=torch.uint8, device="cuda")
        scale = torch.full((1, 32, 4 if nv else 2), 56 if nv else 127, dtype=torch.uint8, device="cuda")
        result = project(x, w, scale, unit if nv else None, unit if nv else None, routing, 2, 1)
        ok = torch.equal(result, (64 * x[:, :32]))
        rows.append(
            {
                "case": fmt,
                "stage": "plugin_projection",
                "expected": [64, -64],
                "observed": result[:, 0].tolist(),
                "verdict": "pass" if ok else "failed",
            }
        )
        values = (
            [6, -6, 0.25, -0.75, 1.25, 1.75, 2.5, -3.5, 5, 0, 1, -1, 2, -2, 3, -3] * 2
            + [0] * 16
            + [i / 128 for i in range(16)]
        )
        activations = torch.tensor([values, [0] * 64], device="cuda", dtype=torch.bfloat16)
        rounded = torch.empty_like(activations, dtype=torch.float16 if nv else torch.bfloat16)
        maxima = torch.empty(2, device="cuda", dtype=torch.float32)
        _quantize_rows[(2,)](activations, rounded, maxima, 64, 64, nv, enable_fp_fusion=False)
        expected = [activation(row, fmt)[0] for row in activations.tolist()]
        observed = rounded.tolist()
        rows.append(
            {
                "case": fmt,
                "stage": "plugin_activation",
                "expected": expected,
                "observed": observed,
                "tolerance": 0,
                "reference_id": "scalar-rne-v1",
                "verdict": "pass" if observed == expected else "failed",
            }
        )
    rows.extend(attention_batch_checks(torch))
    rows.extend(dynamic_tap_check(torch, size, seed) for size, seed in ((512, 20261214), (130, 20261215)))
    save_rows(output / "accuracy.jsonl", rows)
    return {
        "verdict": "pass" if all(row["verdict"] == "pass" for row in rows) else "failed",
        "coverage": "NVFP4/MXFP8 projections, activation rounding, attention and dynamic convolution taps",
    }


def build_matrix(torch, n, k, fmt, row_group):
    group = 16 if fmt == "nvfp4" else 32
    stride = k if fmt == "mxfp8" else math.ceil(k / 2)
    grid = torch.arange(n * stride, dtype=torch.int32, device="cuda").reshape(n, stride)
    if fmt == "mxfp8":
        raw = torch.where(grid % 3 == 0, 184, torch.where(grid % 3 == 1, 56, 48)).to(torch.uint8)
        numeric = torch.where(raw == 184, -1.0, torch.where(raw == 56, 1.0, 0.5))
    else:
        raw = torch.where(grid % 2 == 0, 0x23, 0xA1).to(torch.uint8)
        # 0x23 -> 1.5, 1.0 and 0xA1 -> 0.5, -1.0.
        low = torch.where(raw == 0x23, 1.5, 0.5)
        high = torch.where(raw == 0x23, 1.0, -1.0)
        numeric = torch.stack((low, high), dim=-1).flatten(1)[:, :k]
    scales = torch.full(
        (math.ceil(n / row_group), math.ceil(k / group)),
        56 if fmt == "nvfp4" else 127,
        device="cuda",
        dtype=torch.uint8,
    )
    return raw, scales, numeric.to(torch.bfloat16).contiguous()


def components(torch, trial, output):
    from vllm_cdna2.models.inkling2_mini.triton_ops import packed_matvec

    fmt, shape, row_group = trial["format"], trial["shape"], trial["row_group"]
    hidden, mid = shape["hidden"], shape["intermediate"]
    metrics = []
    evidence = []
    ergo = bool(shape["shared_intermediate"])
    name = "up" if ergo else "gate_up"
    for name, n, k in ((name, mid if ergo else 2 * mid, hidden), ("down", hidden, mid)):
        raw, scales, dense = build_matrix(torch, n, k, fmt, row_group)
        for m in trial["tokens"]:
            x = ((torch.arange(m * k, device="cuda").reshape(m, k) % 7 - 3) / 16).to(torch.bfloat16)
            out = torch.empty((m, n), device="cuda", dtype=torch.float32)
            x_float = x.float()
            dense_float = dense.float()

            def candidate():
                packed_matvec[(n, m)](
                    x,
                    raw,
                    scales,
                    out,
                    k,
                    n,
                    row_group,
                    16 if fmt == "nvfp4" else 32,
                    fmt,
                    1.0,
                    256,
                    num_warps=4,
                )
                return out

            def baseline():
                return x_float @ dense_float.T

            def resident_bf16():
                return x @ dense.T

            scores = error_metrics(baseline().flatten().tolist(), candidate().flatten().tolist())
            first_rows = min(4, n)
            cpu_weights = decode(
                bytes(raw[:first_rows].cpu().flatten().tolist()),
                bytes(scales[: math.ceil(first_rows / row_group)].cpu().flatten().tolist()),
                n=first_rows,
                k=k,
                fmt=fmt,
                row_block=row_group,
            )
            cpu_check = error_metrics(matmul([x[0].tolist()], cpu_weights)[0], out[0, :first_rows].tolist())
            good = all(item.get("max_abs", float("inf")) <= 1e-4 for item in (scores, cpu_check))
            evidence.append(
                {
                    "stage": "projection",
                    "case": f"{name}-m{m}",
                    "reference_id": "scalar rows plus analytic dense matrix",
                    "verdict": "pass" if good else "failed",
                    "observed": scores,
                    "cpu_rows": cpu_check,
                    "tolerance": 1e-4,
                }
            )
            for ident, fn in (("torch_bf16_gemm", resident_bf16), ("triton_packed_matvec", candidate)):
                samples = timed(torch, fn)
                metrics.append(
                    {
                        "operation": name,
                        "implementation": ident,
                        "tokens": m,
                        "n": n,
                        "k": k,
                        "latency_ms": statistics.median(samples),
                        "samples_ms": samples,
                        "weight_bytes": raw.numel() + scales.numel()
                        if ident.startswith("triton")
                        else dense.numel() * 2,
                        "verdict": "pass" if good else "failed",
                    }
                )
        raw = scales = dense = None
    router = [float(i % 13) for i in range(shape["experts"])]
    expected = stable_topk(router, shape["topk"])
    scores = torch.tensor(router, device="cuda")
    actual = torch.argsort(scores, descending=True, stable=True)[: shape["topk"]].tolist()
    evidence.append(
        {
            "stage": "routing",
            "case": "full-width-with-ties",
            "reference_id": "scalar stable routing ordering",
            "expected": expected,
            "observed": actual,
            "verdict": "pass" if expected == actual else "failed",
        }
    )
    evidence.extend(layer_fixture(torch, trial))
    if not trial["screen"]:
        grouped_check, grouped_measure = grouped_screen(torch, trial)
        evidence.append(grouped_check)
        metrics.append(grouped_measure)
    if shape["shared_intermediate"]:
        val = torch.arange(hidden, device="cuda", dtype=torch.float32) % 17 - 8
        values = val.tolist()
        rms = math.sqrt(sum(v * v for v in values) / hidden + 1e-12)
        reference = [x / rms for x in values]
        result = (val * torch.rsqrt(val.square().mean() + 1e-12)).tolist()
        error = error_metrics(reference, result)
        evidence.append(
            {
                "stage": "shared_normalisation",
                "case": "unit-scale",
                "reference_id": "scalar RMS",
                "observed": error,
                "tolerance": 1e-6,
                "verdict": "pass" if error.get("max_abs", 1) <= 1e-6 else "failed",
            }
        )
    save_rows(output / "accuracy.jsonl", evidence)
    save_rows(output / "components.jsonl", metrics)
    save(
        output / "dispatch.json",
        {
            "requested": "triton_packed_matvec",
            "executed": "triton_packed_matvec",
            "reference": "torch_fp32_gemm_from_bf16",
            "activation": "bf16",
            "kv": None,
            "checkpoint_activation_equivalent": False,
        },
    )
    return {
        "verdict": "provisional" if all(x["verdict"] == "pass" for x in evidence) else "failed",
        "coverage": "synthetic projection and router primitives, weight-only BF16 arithmetic",
    }


def grouped_screen(torch, trial):
    from vllm_cdna2.models.inkling2_mini.triton_ops import grouped_matvec

    shape = trial["shape"]
    n, k, active = shape["intermediate"], shape["hidden"], shape["topk"]
    fmt, row_group = trial["format"], trial["row_group"]
    raw, scale, weight = build_matrix(torch, n, k, fmt, row_group)
    # Use powers of two so each local expert differs without changing the
    # reference arithmetic. Routes are indexes into the staged expert subset.
    exponents = [(i % 3) - 1 for i in range(active)]
    packed = raw.repeat(active, 1)
    scales = torch.cat([scale + (8 * e if fmt == "nvfp4" else e) for e in exponents])
    if fmt != "nvfp4":
        scales = scales.to(torch.uint8)
    x = ((torch.arange(2 * k, device="cuda").reshape(2, k) % 7 - 3) / 16).to(torch.bfloat16)
    routes = torch.tensor(
        [list(range(active)), list(reversed(range(active)))], dtype=torch.int32, device="cuda"
    )
    out = torch.empty((2, active, n), device="cuda", dtype=torch.float32)

    def run():
        grouped_matvec[(n, 2, active)](
            x,
            packed,
            scales,
            routes,
            out,
            k,
            n,
            active,
            row_group,
            16 if fmt == "nvfp4" else 32,
            fmt,
            256,
            num_warps=4,
        )
        return out

    unscaled = x.float() @ weight.float().T
    factors = torch.tensor([2.0**e for e in exponents], device="cuda")[routes.long()]
    expected = unscaled[:, None, :] * factors[:, :, None]
    errors = error_metrics(expected.flatten().tolist(), run().flatten().tolist())
    verdict = "pass" if errors.get("max_abs", 1) <= 1e-4 else "failed"
    samples = timed(torch, run)
    return (
        {
            "stage": "grouped_projection",
            "case": "two-tokens-reordered-experts",
            "reference_id": "dense projection with independent expert scales",
            "observed": errors,
            "verdict": verdict,
        },
        {
            "operation": "grouped_projection",
            "implementation": "triton_grouped_matvec",
            "tokens": 2,
            "active_experts": active,
            "n": n,
            "k": k,
            "latency_ms": statistics.median(samples),
            "samples_ms": samples,
            "verdict": verdict,
        },
    )


def projection(torch, trial, output):
    from vllm_cdna2.models.inkling2_mini.triton_ops import bf16_matvec

    k = trial["shape"]["hidden"]
    n = 2 * k
    x = (torch.arange(k, device="cuda") % 13 / 32).to(torch.bfloat16)
    w = (torch.arange(n * k, device="cuda").reshape(n, k) % 7 / 32).to(torch.bfloat16)
    x_float, w_float = x.float(), w.float()
    y = torch.empty(n, device="cuda", dtype=torch.float32)

    def candidate():
        bf16_matvec[(n,)](x, w, y, k, 256, num_warps=4)
        return y

    def baseline():
        return w_float @ x_float

    errors = error_metrics(baseline().tolist(), candidate().tolist())
    verdict = "provisional" if errors.get("max_abs", 1) < 1e-4 else "failed"
    save_rows(
        output / "accuracy.jsonl",
        [{"stage": "projection", "case": "bf16-single-row", "observed": errors, "verdict": verdict}],
    )
    save_rows(
        output / "components.jsonl",
        [
            {
                "implementation": name,
                "operation": "bf16_projection",
                "tokens": 1,
                "n": n,
                "k": k,
                "samples_ms": timed(torch, fn),
                "verdict": verdict,
            }
            for name, fn in (("torch_fp32_gemv_from_bf16", baseline), ("triton_bf16_matvec", candidate))
        ],
    )
    return {"verdict": verdict, "coverage": "synthetic projection only"}


def layer_fixture(torch, trial):
    """Synthetic narrow expert arithmetic with the full router width, including ties."""
    shape = trial["shape"]
    ergo = bool(shape["shared_intermediate"])
    from vllm_cdna2.catalog import models

    config = models()[trial["model"]]["config"]
    config = config.get("text_config", config)
    factor = config["moe_routed_scaling_factor"] if ergo else config["route_scale"]
    k = shape["topk"]
    width = shape["experts"]
    logits = [float(i % 7 - 3) for i in range(width)]
    bias = [1.0 if i in (width // 2 - 1, width // 2) else 0.0 for i in range(width)]
    ids, weights = route(logits, bias, k, factor, ergo=ergo)

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64, device="cuda")

    probs = tensor(logits).sigmoid()
    picks = torch.argsort(probs + tensor(bias), descending=True, stable=True)[:k]
    gamma = probs[picks] / probs[picks].sum() * factor
    x = [2.0, -1.0]
    up = [[1.0, 2.0], [1.0, -1.0]] if ergo else [[1.0, 0.0], [1.0, 2.0], [0.0, 1.0], [1.0, -1.0]]
    down = [[1.0, -1.0], [1.0, 2.0]]
    caps = (config.get("mlp_gate_softcap", 0), config.get("mlp_up_softcap", 0))

    def run(index, weight):
        # Different expert scales make a swapped route observable.
        norm = [1.0 + index / width, 0.5] if ergo else None
        expected = expert(x, up, down, norm=norm, gamma=weight, caps=caps)
        a = tensor(up) @ tensor(x)
        if ergo:
            act = a.relu().square()
        else:
            g, u = a[::2], a[1::2]
            gate = caps[0] * (g / caps[0]).tanh() if caps[0] else g
            value = caps[1] * (u / caps[1]).tanh() if caps[1] else u
            act = gate * g.sigmoid() * value * weight
        result = tensor(down) @ act
        if ergo:
            result = result * torch.rsqrt(result.square().mean() + 1e-12) * tensor(norm) * weight
        return expected, {"up": a, "activation": act, "down": result}

    pairs = [run(i, w) for i, w in zip(ids, weights)]
    shared = run(0, 1.0) if ergo else None
    target = combine([a["down"] for a, _ in pairs], shared[0]["down"] if shared else None)
    actual = torch.stack([b["down"] for _, b in pairs]).sum(0)
    if shared:
        actual += shared[1]["down"]
    checks = [("selected_ids", ids, picks.tolist()), ("weights", weights, gamma.tolist())]
    for name in ("up", "activation", "down"):
        checks.append(
            (name, [v for a, _ in pairs for v in a[name]], torch.cat([b[name] for _, b in pairs]).tolist())
        )
    if shared:
        checks.append(("shared", shared[0]["down"], shared[1]["down"].tolist()))
    checks.append(("combine", target, actual.tolist()))
    for stage, ref, output in checks:
        errors = error_metrics(ref, output)
        tol = 0 if stage == "selected_ids" else 1e-11
        yield {
            "stage": stage,
            "case": "synthetic-fp64-stage",
            "expected": ref,
            "observed": output,
            "tolerance": tol,
            "reference_id": "scalar-stage-v1",
            "errors": errors,
            "verdict": "pass" if errors.get("max_abs", math.inf) <= tol else "failed",
        }


def official_components(torch, trial, output):
    from vllm_cdna2.models.inkling2_mini.triton_ops import packed_matvec
    from vllm_cdna2.sample_checks import prefixes

    metrics, checks = [], []
    for row in prefixes("/samples", trial["sample_cap_bytes"], include_data=True):
        if row["model"] != trial["model"] or row["format"] != trial["format"]:
            continue
        n, k, fmt = row["rows"], row["columns"], row["format"]
        raw = torch.tensor(list(row.pop("packed")), device="cuda", dtype=torch.uint8)
        scales = torch.tensor(list(row.pop("scales")), device="cuda", dtype=torch.uint8)
        weights = row.pop("weights")
        # One-hot probes on each side of a scale boundary avoid reduction error.
        group = 16 if fmt == "nvfp4" else 32
        positions = [0, group - 1, group, k - 1]
        x = torch.zeros((len(positions), k), device="cuda", dtype=torch.bfloat16)
        x[list(range(len(positions))), positions] = 1
        out = torch.empty((len(positions), n), device="cuda", dtype=torch.float32)

        def run():
            packed_matvec[(n, len(positions))](
                x, raw, scales, out, k, n, 1, group, fmt, row["outer"], 256, num_warps=4
            )
            return out

        expected = [bf16(w[j]) for j in positions for w in weights]
        errors = error_metrics(expected, run().flatten().tolist())
        good = errors.get("max_abs", math.inf) == 0
        checks.append(
            {
                "stage": "prefix_projection",
                "case": row["tensor"],
                "source": row,
                "observed": errors,
                "positions": positions,
                "tolerance": 0,
                "reference_id": "scalar-bf16-one-hot-v1",
                "verdict": "pass" if good else "failed",
            }
        )
        if good:
            samples = timed(torch, run)
            metrics.append(
                {
                    "operation": row["tensor"],
                    "implementation": "triton_packed_matvec",
                    "n": n,
                    "k": k,
                    "tokens": len(positions),
                    "latency_ms": statistics.median(samples),
                    "samples_ms": samples,
                    "verdict": "diagnostic",
                }
            )
        save_rows(output / "accuracy.jsonl", checks)
        save_rows(output / "components.jsonl", metrics)
    return {
        "verdict": "provisional" if len(checks) == len(metrics) == 2 else "failed",
        "coverage": "official expert 0 prefix only, one-hot BF16 probes",
    }
