"""Full, trained layer-1 Ergo MoE on desktop CPU. No GPU entry point."""

import argparse
from pathlib import Path

import numpy as np
import torch

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.kernels.common.reference import packed_cpu
from vllm_cdna2.models.ergo import ergo_full_reference as eager
from vllm_cdna2.models.ergo import ergo_layer, ergo_shard, ergo_slice


def load(directory):
    """Keep the 4 GiB banks in read-only file mappings. All consumers are out of place."""
    path = directory / ergo_shard.FILE
    entries = ergo_shard.verify(path)
    weights, scales = {}, {}
    for entry in entries:
        name = entry["tensor"].removeprefix(ergo_slice.PREFIX)
        dtype = {"U8": np.uint8, "BF16": np.uint16, "F32": np.float32}[entry["dtype"]]
        a = np.memmap(path, dtype=dtype, mode="r", offset=entry["offset"], shape=tuple(entry["shape"]))
        if name.endswith("_scale"):
            scales[name] = [int(a.min()), int(a.max())]
            if scales[name][1] == 255:
                raise ValueError("Reserved E8M0 code")
        value = torch.from_numpy(a)
        if dtype == np.uint16:
            value = value.view(torch.bfloat16)
        if value.is_floating_point() and not value.isfinite().all():
            raise ValueError(f"Nonfinite {name}")
        weights[name] = value
    return weights, scales


def coverage(gate):
    """Make a test input for each disjoint group of eight, leaving the real router intact."""
    g = gate.double()
    count = g.shape[1]
    groups = torch.randperm(count, generator=torch.Generator().manual_seed(1216)).reshape(-1, 8)
    # Minimum-norm solution to X @ G = target. Allow for the trained selection bias.
    target = g.new_full((len(groups), count), -4.0)
    target.scatter_(1, groups, torch.linspace(2.25, 4.0, 8, dtype=g.dtype).expand_as(groups))
    x = torch.linalg.solve(g.T @ g, target.T).T @ g.T
    return x.bfloat16(), groups


def cases(gate):
    for name, x in ergo_layer.fixtures():
        yield name, x, None
    random = torch.randn((9, gate.shape[0]), generator=torch.Generator().manual_seed(1216)).bfloat16()
    yield "decode", random[:1], None
    yield "mixed", random[1:], None
    yield "repeated", random[:1].repeat(17, 1), None
    yield "coverage", *coverage(gate)


def route(x, w):
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != w["gate_kernel"].shape[0]
        or x.device.type != "cpu"
        or x.dtype != torch.bfloat16
        or not x.isfinite().all()
    ):
        raise ValueError("Expected a finite matrix of CPU BF16 inputs")
    logits = x.float() @ w["gate_kernel"].float()
    scores = logits.sigmoid()
    ids = (scores + w["router_bias"]).topk(8, sorted=False).indices
    gain = scores.gather(1, ids)
    gain = gain / (gain.sum(1, keepdim=True) + 1e-20) * 8**0.5
    return dict(router=logits, ids=ids, gamma=gain.bfloat16().float())


def forward(x, w):
    """Use the original packed projection adapter with global expert and route indices."""
    out = route(x, w)
    ids = out["ids"].flatten()
    slots = packed.align(ids.tolist(), 0, len(w["up_proj"]))
    routing = tuple(torch.tensor(v, dtype=torch.int32) for v in slots)

    def project(a, name, repeat):
        return packed.ergo_project(a, w[name], w[name + "_scale"], routing, repeat)

    out["up"] = project(x, "up_proj", 8)
    out["activation"] = out["up"].relu().square()
    out["down"] = project(out["activation"], "down_proj", 1)
    out["norm"] = ergo_layer.rms(out["down"], w["expert_output_norm.scale"][ids])
    norm = out["norm"].view(len(x), 8, -1)
    out["routed"] = (norm * out["gamma"][..., None]).sum(1).bfloat16()
    out["shared_up"] = x @ w["shared_up_proj"].T.contiguous().T
    out["shared_activation"] = out["shared_up"].relu().square()
    out["shared_down"] = out["shared_activation"] @ w["shared_down_proj"].T.contiguous().T
    out["shared"] = ergo_layer.rms(out["shared_down"], w["shared_expert_output_norm.scale"])
    out["mlp"] = out["routed"] + out["shared"]
    return out


def check_routes(out, bias, groups):
    counts = torch.bincount(out["ids"].flatten(), minlength=len(bias))
    if groups is not None:
        if not (counts == 1).all() or not torch.equal(groups.sort(1).values, out["ids"].sort(1).values):
            raise ValueError("Coverage inputs did not reach every expert exactly once")
    top = (out["router"].sigmoid() + bias).topk(9).values
    return dict(
        counts=counts.tolist(),
        active=int((counts > 0).sum()),
        max_rows=int(counts.max()),
        margin=float((top[:, 7] - top[:, 8]).min()),
        slots=int(counts.sum()),
    )


def snapshot(x, stages):
    return {
        k: (t.view(torch.uint16) if t.dtype == torch.bfloat16 else t).numpy()
        for k, t in dict(stages, input=x).items()
    }


def check_previous(directory, name, arrays):
    report = read(directory / "report.json")
    path = directory / "reference.npz"
    if (
        report["exact"] is not True
        or report["lock_sha256"] != sha(ergo_slice.LOCK)
        or report["revision"] != ergo_shard.REVISION
        or report["reference_sha256"] != sha(path)
    ):
        raise ValueError("Stale eight-expert reference")
    with np.load(path, allow_pickle=False) as archive:
        for k, value in arrays.items():
            other = archive[name + "." + k]
            if other.dtype != value.dtype or not np.array_equal(value, other):
                raise ValueError(f"Previous slice differs at {name}.{k}")
    return report["reference_sha256"]


@torch.inference_mode()
def run(directory, output, previous=None):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    weights, scales = load(directory)
    reference = eager.build(weights)
    print("Verified shard and mapped ten tensors", flush=True)
    results = {}
    for name, x, groups in cases(weights["gate_kernel"]):
        print(name, len(x), "inputs", flush=True)
        expected = eager.observe(reference, x)
        info = check_routes(expected, weights["router_bias"], groups)
        arrays = snapshot(x, expected)
        if previous is not None and name in ("sparse", "tail"):
            info["previous_sha256"] = check_previous(previous, name, arrays)
        path = output / (name + ".npz")
        np.savez(path, **arrays)
        print(name, info["active"], "experts, checking packed paths", flush=True)
        actual = forward(x, weights)
        checks = ergo_layer.compare(expected, actual)
        info.update(reference_sha256=sha(path), checks=checks, inputs=len(x))
        results[name] = info
        save(output / (name + ".json"), info)
        print(name, {k: c["different"] for k, c in checks.items() if c["different"]}, flush=True)
    counts = np.sum([case["counts"] for case in results.values()], axis=0)
    exact = all(c["different"] == 0 for case in results.values() for c in case["checks"].values())
    report = dict(
        model=ergo_shard.ERGO,
        revision=ergo_shard.REVISION,
        file_sha256=ergo_shard.SHA256,
        layer=1,
        layer_bytes=sum(v.nbytes for v in weights.values()),
        scale_codes=scales,
        experts_executed=int(np.count_nonzero(counts)),
        visits=counts.tolist(),
        cases=results,
        torch=torch.__version__,
        numpy=np.__version__,
        transformers=eager.transformers.__version__,
        threads=torch.get_num_threads(),
        script=sha(__file__),
        eager=sha(eager.__file__),
        packed=sha(packed.__file__),
        packed_cpu=sha(packed_cpu.__file__),
        exact=exact,
        device="cpu",
        synthetic_inputs=True,
        serving=False,
        qualified=False,
    )
    save(output / "report.json", report)
    if not exact or report["experts_executed"] != 256:
        raise ValueError("Review full-bank stage comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    run(args.directory, args.output, args.previous)
