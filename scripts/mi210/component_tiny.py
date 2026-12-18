"""Replay the saved Tiny Ergo mismatch rows through the ordered MLP kernels."""

from cdna2.io import save, sha


ROWS_SHA256 = "eace25c87dd7a83098986b215db17e8a959f66f7c68f81795a70a326c7039a0b"
STAGES = ("up", "activation", "down", "norm", "routed", "shared_up",
          "shared_activation", "shared_down", "shared", "mlp")


def forward(torch, case, device):
    # Only weights, input, route order and gains enter either implementation.
    x, ids, gains = case["x"], case["routes"], case["gamma"]
    count = len(x)
    if device:
        from cdna2 import ergo_exact_ops as ops
        options = dict(num_warps=4, num_stages=1, enable_fp_fusion=False)

        def project(source, name, fused=False):
            out = x.new_empty((count, 8, 128))
            ops.routed[(2, count, 8)](source, case[name+"_proj"], case[name+"_proj_scale"],
                                      ids, out, ROWS=64, DOWN=name == "down", RELU2=fused, **options)
            return out

        def shared(source, weight, fused=False):
            out = torch.empty_like(x)
            ops.shared[(4, count)](source, weight, out, ROWS=32, RELU2=fused, **options)
            return out

        def merge(down, branch, gamma):
            norm = torch.empty_like(down)
            routed, other, mlp = [torch.empty_like(x) for _ in range(3)]
            ops.merge[(count,)](down, branch, case["scale"], case["other"], ids,
                                gamma, norm, routed, other, mlp, **options)
            return dict(norm=norm, routed=routed, shared=other, mlp=mlp)
    else:
        from cdna2 import tiny_ergo_exact as cpu
        from cdna2.tiny_ergo import unpack

        def project(source, name, fused=False):
            w = unpack(case[name+"_proj"], case[name+"_proj_scale"])
            result = cpu.routed(source[:, None] if name == "up" else source, w, ids)
            return result.relu().square() if fused else result

        def shared(source, weight, fused=False):
            result = cpu.dense(source, weight)
            return result.relu().square() if fused else result

        def merge(down, branch, gamma):
            norm = cpu.normalize(down, case["scale"][ids])
            routed = cpu.serial(norm.float() * gamma[..., None], 1).bfloat16()
            other = cpu.normalize(branch, case["other"])
            return dict(norm=norm, routed=routed, shared=other, mlp=routed+other)

    up = project(x, "up")
    activation = project(x, "up", True)
    down = project(activation, "down")
    shared_up = shared(x, case["u"])
    hidden = shared(x, case["u"], True)
    branch = shared(hidden, case["v"])
    stages = dict(up=up, activation=activation, down=down, shared_up=shared_up,
                  shared_activation=hidden, shared_down=branch, **merge(down, branch, gains))
    return stages, merge(down, branch, gains.flip(1))["mlp"]


def replay(torch, path, out, device):
    import numpy as np

    if sha(path) != ROWS_SHA256:
        raise ValueError("Changed Tiny Ergo row archive")
    names = ["control"] + [f"{name}.layer{i}" for name in
                           ("short", "window", "hold1", "hold17", "hold257", "hold513")
                           for i in (1, 2, 3)]
    report = dict(rows_sha256=ROWS_SHA256, device_execution=device, cases={}, words=0,
                  different=0, reversed_gain_differences=0)
    with np.load(path, allow_pickle=False) as archive:
        for name in names:
            inputs, expected = {}, {}
            tokens = archive[name+".tokens"].tolist()
            for key in ("x", "routes", "gamma", "scale", "other", "u", "v",
                        "up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
                array = archive[name+"."+key]
                value = (torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
                         if array.dtype == np.uint16 else torch.from_numpy(array))
                inputs[key] = value.cuda() if device else value
            stages, reversed_gain = forward(torch, inputs, device)
            record = dict(rows=len(tokens), differences={})
            for key in STAGES:
                if key == "shared_activation":
                    ref = expected["shared_up"].relu().square()
                else:
                    ref = torch.from_numpy(archive[name+".cpu_"+key].view(np.int16)).view(torch.bfloat16)
                expected[key] = ref
                value = stages[key].cpu()
                if value.shape != ref.shape or value.dtype != ref.dtype:
                    raise ValueError(f"Invalid {name} {key} output")
                diff = (value.view(torch.int16) != ref.view(torch.int16)).nonzero()
                report["words"] += ref.numel()
                report["different"] += len(diff)
                if len(diff):
                    row, *coords = diff[0].tolist()
                    record["differences"][key] = dict(count=len(diff), token=tokens[row], index=coords)
            wrong = (reversed_gain.cpu() != expected["mlp"]).sum().item()
            report["reversed_gain_differences"] += wrong
            report["cases"][name] = record
            save(out/"tiny.json", report)
    if (report["words"] != 676096 or report["different"] or
            report["reversed_gain_differences"] != 16460):
        raise ValueError("Tiny Ergo stage mismatch or failed reversed-gain control")
    return dict(cases=len(names), rows=sum(r["rows"] for r in report["cases"].values()),
                words=report["words"], reversed_gain_differences=report["reversed_gain_differences"])
