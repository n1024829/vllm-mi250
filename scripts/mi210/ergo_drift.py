"""Attribute Tiny Ergo replay differences with fixed operands. No serving or timing."""
import argparse
import math
from pathlib import Path

from cdna2.io import save, sha


def validate(report, replay):
    """Require the nine distinct stages in each replay and the original error magnitudes."""
    stages = {"up", "down", "shared_up", "fixed_shared_down", "shared_down",
              "mlp", "fixed_routed", "fixed_shared", "fixed_both"}
    names = {"control"} | {f"{group}.layer{i}" for group in ("short", "window") for i in (1, 2, 3)}
    records = report["checks"]
    by_key = {(row["case"], row["stage"]): row for row in records}
    if (report["diagnostic"] is not True or report["reference_sha256"] != replay["reference_sha256"]
            or set(replay["cases"]) != names or len(records) != len(by_key)
            or set(by_key) != {(name, stage) for name in names for stage in stages}):
        raise ValueError("Unexpected replay or incomplete stage coverage")
    for (name, stage), row in by_key.items():
        error = row["max_abs"]
        if (not math.isfinite(error) or error < 0 or not 0 <= row["differing"] <= row["count"]
                or (error == 0) != (row["differing"] == 0)):
            raise ValueError("Inconsistent difference counts")
        if stage in ("up", "down", "shared_down", "mlp") and error != replay["cases"][name][stage]:
            raise ValueError("Original replay did not reproduce")
        if stage in ("up", "down", "shared_up", "fixed_shared_down") and row["differing"]:
            if sum(row[key] for key in ("device_closer", "cpu_closer", "ties")) != row["differing"]:
                raise ValueError("Incomplete dot-product comparison")
    return len(records)


def cases(torch, weights, expected):
    from cdna2.expert_gpu import _ergo
    from cdna2.tiny_ergo import unpack
    from cdna2.triton_ops import ergo_merge

    x = expected["input"]
    length = len(x)
    order = expected["reduction_order"]
    ids = expected["ids"]
    routes = ids.gather(1, order).int().contiguous().cuda()
    gains = expected["gamma"].gather(1, order).contiguous().cuda()
    project = _ergo(torch, "mxfp4", routes, 8)
    index = order.argsort(1)[..., None].expand(-1, -1, 128)
    rows = []

    def compare(stage, value, target, lhs=None, rhs=None):
        value = value.cpu()
        assert value.dtype == target.dtype == torch.bfloat16 and value.shape == target.shape
        assert value.isfinite().all() and target.isfinite().all()
        # Ignore the sign bit of zero, as the original absolute error check does.
        where = (value != target).nonzero()
        row = dict(stage=stage, count=target.numel(), differing=len(where),
                   max_abs=(value.float() - target.float()).abs().max().item())
        rows.append(row)
        if not len(where) or lhs is None:
            return
        indices = tuple(where.T)
        a, b = value[indices].double(), target[indices].double()
        if value.ndim == 3:
            token, slot, channel = indices
            left = lhs[token, slot] if lhs.ndim == 3 else lhs[token]
            right = rhs[ids[token, slot], channel]
        else:
            token, channel = indices
            left, right = lhs[token], rhs.T[channel]
        # Compare both candidates to the same higher-precision dot. Only
        # differing coordinates are inspected. This is not a calibrated oracle.
        dot = (left.double() * right.double()).sum(1)
        gap_a, gap_b = (a - dot).abs(), (b - dot).abs()
        row.update(device_closer=int((gap_a < gap_b).sum()), cpu_closer=int((gap_b < gap_a).sum()),
                   ties=int((gap_a == gap_b).sum()))

    for label, data in (("up", x), ("down", expected["activation"])):
        key = label + "_proj"
        pair = (weights[key], weights[key + "_scale"])
        source = data if label == "up" else data.gather(1, order[..., None].expand_as(data)).reshape(-1, 128)
        actual = project(source.contiguous().cuda(), tuple(a.cuda() for a in pair), down=label == "down")
        canonical = actual.reshape(length, 8, 128).cpu().gather(1, index)
        compare(label, canonical, expected[label], data, unpack(*pair))
        if label == "down":
            down = actual

    def shared(data, name):
        return data @ weights["shared_" + name + "_proj"].cuda().T.contiguous().T

    act = expected["shared_up"].relu().square()
    up = shared(x.cuda(), "up")
    compare("shared_up", up, expected["shared_up"], x, weights["shared_up_proj"])
    isolated = shared(act.cuda(), "down")
    compare("fixed_shared_down", isolated, expected["shared_down"], act, weights["shared_down_proj"])
    branch = shared(up.relu().square(), "down")
    compare("shared_down", branch, expected["shared_down"])

    fixed = expected["down"].gather(1, order[..., None].expand_as(expected["down"])).contiguous().cuda()
    ref = expected["shared_down"].cuda()
    scales = weights["expert_output_norm.scale"].cuda()
    other = weights["shared_expert_output_norm.scale"].cuda()
    for tag, routed, shared_value in (("mlp", down, branch), ("fixed_routed", fixed, branch),
                                      ("fixed_shared", down, ref), ("fixed_both", fixed, ref)):
        output = torch.empty_like(ref)
        ergo_merge[(length,)](routed, shared_value, scales, other, routes, gains, output, 128, 8, 1e-12,
                               num_warps=4, enable_fp_fusion=False)
        compare(tag, output, expected["mlp"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new receipt")
    from cdna2.components import gpu
    from cdna2.tiny_ergo import load
    from cdna2.tiny_ergo_replay import reference

    torch, devices = gpu()
    if len(devices) != 1 or "MI210" not in torch.cuda.get_device_name():
        parser.error("require one MI210")
    torch.set_num_threads(4)
    raw = load(args.snapshot)
    refs = reference(args.directory)
    result = dict(diagnostic=True, checks=[], reference_sha256=sha(args.directory / "reference.safetensors"))
    with torch.inference_mode():
        for label in ("short", "window", "control"):
            for layer in ([1] if label == "control" else [1, 2, 3]):
                name = "control" if label == "control" else f"{label}.layer{layer}"
                prefix = f"layers.{layer}.feed_forward."
                w = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
                expected = {k[len(name)+1:]: v for k, v in refs.items() if k.startswith(name + ".")}
                if label == "control":
                    for key in ("expert_output_norm.scale", "shared_expert_output_norm.scale"):
                        w[key] = expected[key]
                result["checks"].extend(dict(case=name, **r) for r in cases(torch, w, expected))
                save(args.output, result)


if __name__ == "__main__":
    main()
