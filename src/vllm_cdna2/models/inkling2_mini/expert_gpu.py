"""Hardware-only grouped expert diagnostics. Never register an Ergo serving backend."""

import math
import statistics

from vllm_cdna2.catalog import models
from vllm_cdna2.io import append, save
from vllm_cdna2.kernels.common.reference.reference import error_metrics
from vllm_cdna2.models.inkling2_mini.components import timed
from vllm_cdna2.models.inkling2_mini.expert_fixture import inputs, reference, routing


def _weights(torch, bank, n, k, fmt, *, device="cuda"):
    """Build packed bytes for the device screen or its offline rehearsal."""
    group = 16 if fmt == "nvfp4" else 32
    stride = k if fmt == "mxfp8" else k // 2
    raw = torch.zeros((len(bank), n, stride), dtype=torch.uint8, device=device)
    r = torch.arange(n, device=device)[None, :]
    e = torch.tensor(bank, device=device)[:, None]
    c = (7 * r + 3 * e) % k
    negative = (r + e) % 3 == 0
    if fmt == "mxfp8":
        codes = torch.where(negative, 184, 56)
    else:
        codes = torch.where(negative, 10, 2) << (4 * (c % 2))
        c = c // 2
    raw.scatter_(2, c.unsqueeze(2), codes.to(torch.uint8).unsqueeze(2))
    b = torch.arange(k // group, device=device)
    exp = ((r + e).unsqueeze(2) + b) % 3 - 1
    scales = (56 + 8 * exp if fmt == "nvfp4" else 127 + exp).to(torch.uint8)
    return raw, scales


def _small(torch, fmt, bank, local, top):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from vllm_cdna2.models.inkling2.backend.ops.cdna2 import project

    # The bank contains the sampled experts only. The caller verifies global-to-local routing.
    indices = torch.arange(len(bank), dtype=torch.int32, device="cuda")
    aligned = moe_align_block_size(
        local, 16, len(bank), indices, pad_sorted_ids=True, ignore_invalid_experts=True
    )
    amax = den = None
    if fmt == "nvfp4":
        amax = torch.ones(len(bank), dtype=torch.float32, device="cuda")
        den = torch.ones(1, dtype=torch.float32, device="cuda")

    def invoke(x, weights, down=False):
        return project(x, *weights, amax, den, aligned, local.numel(), 1 if down else top)

    return invoke


def _ergo(torch, fmt, local, top):
    from vllm_cdna2.models.inkling2_mini.triton_ops import grouped_matvec

    def invoke(x, weights, down=False, fused=False):
        w, scale = weights
        k, n = x.shape[1], w.shape[1]
        out = x.new_empty((local.numel(), n))
        grouped_matvec[(n, len(local), top)](
            x, w, scale, local, out, k, n, top, 1, 32, fmt, 256, SLOTTED=down, RELU2=fused, num_warps=4
        )
        return out

    return invoke


def _case(torch, trial, output, count, pattern, narrow):
    shape, fmt = trial["shape"], trial["format"]
    ergo = bool(shape["shared_intermediate"])
    hidden, mid = (64, 64) if narrow else (shape["hidden"], shape["intermediate"])
    if ergo and (hidden & (hidden - 1) or shape["shared_intermediate"] != shape["hidden"]):
        raise ValueError("Review Ergo merge width or shared branch")
    cfg = models()[trial["model"]]["config"]
    cfg = cfg.get("text_config", cfg)
    top = shape["topk"]
    routes = routing(trial["model"], count, pattern)
    if ergo and narrow:
        ties = torch.zeros((1, 256), device="cuda")
        ties[:, 124:134] = 1.0
        actual = torch.argsort(ties.sigmoid(), dim=-1, descending=True, stable=True)[:, :8]
        if actual.tolist() != [list(range(124, 132))]:
            raise ValueError("Ergo tie or boundary routing changed")
    case = f"{pattern}-m{count}-h{hidden}"
    bank = routes["bank"]
    logits = torch.tensor(routes["logits"], device="cuda", dtype=torch.float32)

    def router():
        prob = logits.sigmoid()
        ids = torch.argsort(prob, descending=True, stable=True)[:, :top].contiguous()
        if ergo:
            scores = prob.gather(1, ids)
            gamma = scores / (scores.sum(1, keepdim=True) + 1e-20) * cfg["moe_routed_scaling_factor"]
            return ids, gamma.bfloat16().float()
        selected = torch.nn.functional.logsigmoid(logits.gather(1, ids))
        return ids, selected.softmax(-1) * cfg["route_scale"]

    def check(stage, expected, actual, tolerance=0.0):
        errors = error_metrics(expected, actual.flatten().tolist())
        ok = errors.get("max_abs", math.inf) <= tolerance
        append(
            output / "accuracy.jsonl",
            {
                "case": case,
                "stage": stage,
                "reference_id": "scalar-packed" if narrow else "scalar-sparse",
                "observed": errors,
                "tolerance": tolerance,
                "verdict": "pass" if ok else "failed",
            },
        )
        if not ok:
            raise ValueError(f"Expert mismatch in {case} at {stage}, index {errors.get('worst_index')}")

    ids, gamma = router()
    check("routing", [i for row in routes["ids"] for i in row], ids)
    check("gamma", [v for row in routes["weights"] for v in row], gamma, 0 if ergo else 1e-6)
    mapping = torch.full((shape["experts"],), -1, device="cuda", dtype=torch.int32)
    mapping[bank] = torch.arange(len(bank), device="cuda", dtype=torch.int32)
    local = mapping[ids].contiguous()
    check("expert_map", [i for row in routes["local"] for i in row], local)
    expected = reference(
        trial["model"], fmt, count=count, pattern=pattern, width=64 if narrow else None, detailed=True
    )
    x = torch.tensor(inputs(count, hidden), device="cuda", dtype=torch.bfloat16)
    up_weights = _weights(torch, bank, mid if ergo else 2 * mid, hidden, fmt)
    down_weights = _weights(torch, bank, hidden, mid, fmt)
    project = _ergo(torch, fmt, local, top) if ergo else _small(torch, fmt, bank, local, top)
    up = project(x, up_weights)
    check("up", expected["up"], up)
    benchmarks = [
        ("route", "torch_stable", router),
        ("up" if ergo else "gate_up", "packed_grouped", lambda: project(x, up_weights)),
    ]
    if ergo:

        def separate():
            return project(x, up_weights).relu().square()

        def fused():
            return project(x, up_weights, fused=True)

        act = fused()
        check("unfused_relu2", expected["activation"], separate())
        benchmarks.extend([("up_relu2", "packed_unfused", separate), ("up_relu2", "packed_fused", fused)])
    else:

        def activate():
            g, u = up[:, ::2].float(), up[:, 1::2].float()
            sigmoid = g.sigmoid()
            a, b = cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"]
            g = a * (g / a).tanh() if a else g
            u = b * (u / b).tanh() if b else u
            return (g * sigmoid * u * gamma.reshape(-1, 1)).bfloat16()

        act = activate()
        benchmarks.append(("capped_swiglu_weight", "torch", activate))
    check("activation", expected["activation"], act)
    down = project(act, down_weights, down=True)
    check("down", expected["down"], down)
    benchmarks.append(("down", "packed_grouped", lambda: project(act, down_weights, down=True)))
    if ergo:
        from vllm_cdna2.models.inkling2_mini.triton_ops import ergo_merge

        eps = cfg["rms_norm_eps"]
        identity = torch.eye(hidden, device="cuda", dtype=torch.bfloat16)
        negative = -identity

        def shared_branch():
            return (x @ identity).relu().square() @ negative

        shared = shared_branch()
        scales = (
            torch.tensor([1 + i % 4 / 8 for i in bank], device="cuda")[:, None]
            .expand(-1, hidden)
            .contiguous()
        )
        shared_scale = torch.full((hidden,), 0.75, device="cuda")

        def norm(value, scale):
            v = value.float()
            return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * scale).bfloat16()

        def unfused_merge():
            normalized = norm(down, scales[local.long().flatten()])
            routed = (normalized.view(count, top, hidden) * gamma.unsqueeze(-1)).sum(1).bfloat16()
            return routed + norm(shared, shared_scale)

        def fused_merge():
            result = torch.empty_like(x)
            ergo_merge[(count,)](
                down,
                shared,
                scales,
                shared_scale,
                local,
                gamma,
                result,
                hidden,
                top,
                eps,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return result

        check("norm", expected["norm"], norm(down, scales[local.long().flatten()]))
        weighted = norm(down, scales[local.long().flatten()]).view(
            count, top, hidden
        ).float() * gamma.unsqueeze(-1)
        check("weighted", expected["weighted"], weighted)
        check("routed", expected["routed"], weighted.sum(1, dtype=torch.float32).bfloat16())
        check("shared", expected["shared"], norm(shared, shared_scale))
        check("unfused_combine", expected["combine"], unfused_merge())
        check("fused_combine", expected["combine"], fused_merge())
        benchmarks.extend(
            [
                ("shared_mlp", "bf16", shared_branch),
                ("norm_combine", "torch", unfused_merge),
                ("norm_combine", "triton_fused", fused_merge),
            ]
        )
    else:

        def combine():
            return down.view(count, top, hidden).sum(1, dtype=torch.float32).bfloat16()

        check("combine", expected["combine"], combine())
        benchmarks.append(("combine", "torch", combine))
    if narrow:
        return
    for operation, implementation, fn in benchmarks:
        samples = timed(torch, fn)
        latency = statistics.median(samples)
        append(
            output / "components.jsonl",
            {
                "case": case,
                "operation": operation,
                "implementation": implementation,
                "routing": pattern,
                "tokens": count,
                "hidden": hidden,
                "intermediate": mid,
                "active_experts": len(bank),
                "router_width": shape["experts"],
                "topk": top,
                "samples_ms": samples,
                "latency_ms": latency,
                "routed_rows_per_s": count * top * 1000 / latency
                if latency > 0 and operation not in {"shared_mlp", "route"}
                else None,
                "verdict": "diagnostic",
            },
        )


def screen(torch, trial, output):
    ergo = bool(trial["shape"]["shared_intermediate"])
    save(
        output / "dispatch.json",
        {
            "fixture": "synthetic signed channel projections",
            "activation": "BF16 ReLU squared"
            if ergo
            else trial["format"] + " via vllm_cdna2.models.inkling2.backend.ops.cdna2.project",
            "requested": "grouped_matvec and ergo_merge" if ergo else "CDNA 2 grouped projection",
            "checkpoint_activation_equivalent": False,
        },
    )
    _case(torch, trial, output, 2, "spread", True)
    for count, pattern in trial["cases"]:
        _case(torch, trial, output, count, pattern, False)
    return {"verdict": "provisional", "coverage": "synthetic sampled expert bank, both projections and merge"}
