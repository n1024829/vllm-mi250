"""GPU screening for canonical synthetic weight layouts."""
import math
import statistics

from .io import save, save_rows
from .plugin import capability
from .reference import decode, error_metrics, matmul, stable_topk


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
    save(output / "dispatch.json", {"devices": devices, "torch": torch.__version__,
                                   "hip": torch.version.hip, "peer_access": peer})
    return {"verdict": "pass", "coverage": "BF16 and device copy smoke"}


def plugin_smoke(torch, output):
    """Exercise the actual packed serving kernels, including activation rounding."""
    from cdna2_inkling.ops.cdna2 import project
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    ids = torch.tensor([[0], [0]], device="cuda", dtype=torch.int32)
    routing = moe_align_block_size(ids, 16, 1, torch.zeros(1, dtype=torch.int32, device="cuda"),
                                   pad_sorted_ids=True, ignore_invalid_experts=True)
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
        rows.append({"case": fmt, "stage": "plugin_projection", "expected": [64, -64],
                     "observed": result[:, 0].tolist(), "verdict": "pass" if ok else "failed"})
    save_rows(output / "accuracy.jsonl", rows)
    return {"verdict": "pass" if all(row["verdict"] == "pass" for row in rows) else "failed",
            "coverage": "plugin resolution and signed unit NVFP4/MXFP8 projections"}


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
    scales = torch.full((math.ceil(n / row_group), math.ceil(k / group)),
                        56 if fmt == "nvfp4" else 127, device="cuda", dtype=torch.uint8)
    return raw, scales, numeric.to(torch.bfloat16).contiguous()


def components(torch, trial, output):
    from .triton_ops import packed_matvec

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
                packed_matvec[(n, m)](x, raw, scales, out, k, n, row_group,
                                       16 if fmt == "nvfp4" else 32, fmt, 1.0, 256, num_warps=4)
                return out

            def baseline():
                return x_float @ dense_float.T

            def resident_bf16():
                return x @ dense.T

            scores = error_metrics(baseline().flatten().tolist(), candidate().flatten().tolist())
            first_rows = min(4, n)
            cpu_weights = decode(bytes(raw[:first_rows].cpu().flatten().tolist()),
                                 bytes(scales[:math.ceil(first_rows / row_group)].cpu().flatten().tolist()),
                                 n=first_rows, k=k, fmt=fmt, row_block=row_group)
            cpu_check = error_metrics(matmul([x[0].tolist()], cpu_weights)[0], out[0, :first_rows].tolist())
            good = all(item.get("max_abs", float("inf")) <= 1e-4 for item in (scores, cpu_check))
            evidence.append({"stage": "projection", "case": f"{name}-m{m}",
                             "reference_id": "scalar rows plus analytic dense matrix",
                             "verdict": "pass" if good else "failed",
                             "observed": scores, "cpu_rows": cpu_check, "tolerance": 1e-4})
            for ident, fn in (("torch_bf16_gemm", resident_bf16), ("triton_packed_matvec", candidate)):
                samples = timed(torch, fn)
                metrics.append({"operation": name, "implementation": ident, "tokens": m, "n": n, "k": k,
                                "latency_ms": statistics.median(samples), "samples_ms": samples,
                                "weight_bytes": raw.numel() + scales.numel() if ident.startswith("triton") else dense.numel() * 2,
                                "verdict": "pass" if good else "failed"})
        del raw, scales, dense
    router = [float(i % 13) for i in range(shape["experts"])]
    expected = stable_topk(router, shape["topk"])
    scores = torch.tensor(router, device="cuda")
    actual = torch.argsort(scores, descending=True, stable=True)[:shape["topk"]].tolist()
    evidence.append({"stage": "routing", "case": "full-width-with-ties",
                     "reference_id": "scalar stable routing ordering", "expected": expected,
                     "observed": actual, "verdict": "pass" if expected == actual else "failed"})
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
        evidence.append({"stage": "shared_normalisation", "case": "unit-scale",
                         "reference_id": "scalar RMS", "observed": error, "tolerance": 1e-6,
                         "verdict": "pass" if error.get("max_abs", 1) <= 1e-6 else "failed"})
    save_rows(output / "accuracy.jsonl", evidence)
    save_rows(output / "components.jsonl", metrics)
    save(output / "dispatch.json", {"requested": "triton_packed_matvec", "executed": "triton_packed_matvec",
                                   "reference": "torch_fp32_gemm_from_bf16", "activation": "bf16",
                                   "kv": None, "checkpoint_activation_equivalent": False})
    return {"verdict": "provisional" if all(x["verdict"] == "pass" for x in evidence) else "failed",
            "coverage": "synthetic projection and router primitives, weight-only BF16 arithmetic"}


def grouped_screen(torch, trial):
    from .triton_ops import grouped_matvec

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
    routes = torch.tensor([list(range(active)), list(reversed(range(active)))],
                          dtype=torch.int32, device="cuda")
    out = torch.empty((2, active, n), device="cuda", dtype=torch.float32)

    def run():
        grouped_matvec[(n, 2, active)](x, packed, scales, routes, out, k, n, active,
                                      row_group, 16 if fmt == "nvfp4" else 32, fmt, 256,
                                      num_warps=4)
        return out

    unscaled = x.float() @ weight.float().T
    factors = torch.tensor([2.0 ** e for e in exponents], device="cuda")[routes.long()]
    expected = unscaled[:, None, :] * factors[:, :, None]
    errors = error_metrics(expected.flatten().tolist(), run().flatten().tolist())
    verdict = "pass" if errors.get("max_abs", 1) <= 1e-4 else "failed"
    samples = timed(torch, run)
    return (
        {"stage": "grouped_projection", "case": "two-tokens-reordered-experts",
         "reference_id": "dense projection with independent expert scales",
         "observed": errors, "verdict": verdict},
        {"operation": "grouped_projection", "implementation": "triton_grouped_matvec",
         "tokens": 2, "active_experts": active, "n": n, "k": k, "latency_ms": statistics.median(samples),
         "samples_ms": samples, "verdict": verdict},
    )


def projection(torch, trial, output):
    from .triton_ops import bf16_matvec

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
    save_rows(output / "accuracy.jsonl", [{"stage": "projection", "case": "bf16-single-row",
                                           "observed": errors, "verdict": verdict}])
    save_rows(output / "components.jsonl", [
        {"implementation": name, "operation": "bf16_projection", "tokens": 1, "n": n, "k": k,
         "samples_ms": timed(torch, fn), "verdict": verdict}
        for name, fn in (("torch_fp32_gemv_from_bf16", baseline), ("triton_bf16_matvec", candidate))])
    return {"verdict": verdict, "coverage": "synthetic projection only"}
