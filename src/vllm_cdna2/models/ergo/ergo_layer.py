"""Offline CPU replay of the first trained Ergo MoE using eight selected experts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from vllm_cdna2.io import save, sha
from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.kernels.common.reference import packed_cpu
from vllm_cdna2.layouts import ERGO
from vllm_cdna2.models.ergo import ergo_layer_reference as eager
from vllm_cdna2.models.ergo import ergo_slice


def load(root):
    arrays, experts = ergo_slice.arrays(root)
    weights = {}
    for name, array in arrays.items():
        data = torch.from_numpy(array)
        if data.dtype == torch.uint16:
            data = data.view(torch.bfloat16)
        if data.is_floating_point() and not data.isfinite().all():
            raise ValueError(f"Nonfinite support tensor {name}")
        weights[name] = data
    return weights, experts


def fixtures():
    x = torch.zeros((1, 8192), dtype=torch.bfloat16)
    x[0, :128] = ((torch.arange(128) % 7) - 3) / 16
    yield "sparse", x
    # Exercise the remaining columns and a different order of the same eight experts.
    y = x.clone()
    signs = torch.randint(0, 2, (8064,), generator=torch.Generator().manual_seed(1216))
    y[0, 128:] = (2 * signs - 1) / 1024
    yield "tail", y


def route(x, weights, experts):
    if (
        x.shape != (1, weights["gate_kernel"].shape[0])
        or x.dtype != torch.bfloat16
        or x.device.type != "cpu"
        or not x.isfinite().all()
    ):
        raise ValueError("Expected one finite CPU BF16 input")
    logits = x.float() @ weights["gate_kernel"].float()
    scores = logits.sigmoid()
    choice = scores + weights["router_bias"]
    ids = choice.topk(8, sorted=False).indices
    if ids.sort().values[0].tolist() != experts:
        raise ValueError("Input requires a different expert bank")
    gain = scores.gather(1, ids)
    gamma = (gain / (gain.sum(1, keepdim=True) + 1e-20) * 8**0.5).bfloat16().float()
    return dict(router=logits, ids=ids, gamma=gamma, local=torch.searchsorted(torch.tensor(experts), ids))


def rms(x, scale):
    values = x.float()
    inv = torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-12)
    return (values * inv * scale).bfloat16()


def forward(x, weights, experts):
    out = route(x, weights, experts)
    slots = out["local"][0]
    routing = tuple(torch.tensor(v, dtype=torch.int32) for v in packed.align(slots.tolist(), 0, len(experts)))

    def project(a, key, repeat):
        return packed.ergo_project(a, weights[key], weights[key + "_scale"], routing, repeat)

    out["up"] = project(x, "up_proj", 8)
    out["activation"] = out["up"].relu().square()
    out["down"] = project(out["activation"], "down_proj", 1)
    out["norm"] = rms(out["down"], weights["expert_output_norm.scale"][slots])
    out["routed"] = (out["norm"].float() * out["gamma"].T).sum(0, keepdim=True).bfloat16()
    out["shared_up"] = x @ weights["shared_up_proj"].T.contiguous().T
    out["shared_activation"] = out["shared_up"].relu().square()
    out["shared_down"] = out["shared_activation"] @ weights["shared_down_proj"].T.contiguous().T
    out["shared"] = rms(out["shared_down"], weights["shared_expert_output_norm.scale"])
    out["mlp"] = out["routed"] + out["shared"]
    return out


def compare(expected, actual):
    if expected.keys() != actual.keys():
        raise ValueError("Missing MoE stage")
    checks = {}
    for key, ref in expected.items():
        value = actual[key]
        if (
            value.shape != ref.shape
            or value.dtype != ref.dtype
            or not value.isfinite().all()
            or not ref.isfinite().all()
        ):
            raise ValueError(f"Invalid tensor at {key}")
        changed = (value != ref).nonzero()
        item = dict(
            count=ref.numel(),
            different=len(changed),
            max_abs=(value.float() - ref.float()).abs().max().item(),
        )
        if len(changed):
            i = tuple(changed[0].tolist())
            item["first"] = dict(index=i, expected=ref[i].item(), actual=value[i].item())
        checks[key] = item
    return checks


def controls(stages):
    """Check that the witness actually detects permutations and missing shared contributions."""
    wrong = (stages["norm"].float() * stages["gamma"].flip(1).T).sum(0, keepdim=True).bfloat16()
    counts = dict(
        reversed_gains=int(((wrong + stages["shared"]) != stages["mlp"]).sum()),
        missing_shared=int((stages["routed"] != stages["mlp"]).sum()),
    )
    if not all(counts.values()):
        raise ValueError("Ineffective Ergo negative control")
    return counts


@torch.inference_mode()
def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    weights, experts = load(root)
    reference = eager.build(weights, experts)
    print("Both decoders agree across the compact expert bank", flush=True)
    cases, archive = {}, {}
    for name, x in fixtures():
        expected = eager.observe(reference, experts, x)
        actual = forward(x, weights, experts)
        checks = compare(expected, actual)
        scores = expected["router"].sigmoid() + weights["router_bias"]
        top = scores.topk(9).values[0]
        fp64 = eager.projections_fp64(reference, x, expected)
        cases[name] = dict(
            ids=expected["ids"][0].tolist(),
            margin=(top[7] - top[8]).item(),
            checks=checks,
            controls=controls(expected),
            fp64_fixed_inputs=compare({k: expected[k] for k in fp64}, fp64),
        )
        tensors = dict(expected, input=x, **{"fp64_" + k: v for k, v in fp64.items()})
        for k, v in tensors.items():
            archive[name + "." + k] = (v.view(torch.uint16) if v.dtype == torch.bfloat16 else v).numpy()
        print(name, {k: v["different"] for k, v in checks.items()}, flush=True)
    if cases["sparse"]["ids"] == cases["tail"]["ids"]:
        raise ValueError("Missing route order change")
    np.savez(output / "reference.npz", **archive)
    exact = all(c["different"] == 0 for case in cases.values() for c in case["checks"].values())
    report = dict(
        device="cpu",
        serving=False,
        qualified=False,
        synthetic_inputs=True,
        model=ERGO,
        revision=ergo_slice.plan()["revision"],
        layer=1,
        experts=experts,
        bytes=ergo_slice.TOTAL,
        lock_sha256=sha(ergo_slice.LOCK),
        script_sha256=sha(__file__),
        eager_sha256=sha(eager.__file__),
        reference_sha256=sha(output / "reference.npz"),
        torch=torch.__version__,
        numpy=np.__version__,
        packed_cpu_sha256=sha(packed_cpu.__file__),
        threads=torch.get_num_threads(),
        transformers=eager.transformers.__version__,
        decoded=sum(weights[k].numel() * 2 for k in ("up_proj", "down_proj")),
        cases=cases,
        exact=exact,
    )
    save(output / "report.json", report)
    if not exact:
        raise ValueError("Review CPU stage differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.directory, args.output)
