"""Replay saved Tiny Ergo MoE inputs on the CPU or explicitly on a gfx90a device."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.ergo.tiny_ergo import BF, LOCK, load, unpack


def reference(directory):
    metadata = read(directory / "manifest.json")
    path = directory / "reference.safetensors"
    if (
        metadata["checkpoint"] != LOCK
        or metadata["verdict"] != "passed"
        or metadata["device"] != "cpu"
        or sha(path) != metadata["reference_sha256"]
    ):
        raise ValueError("Changed or unverified Tiny Ergo reference")
    return load_file(str(path), device="cpu")


def replay(weights, expected, device):
    """Recompute routing, grouped projections, shared MLP and fused merge in sequence."""
    x = expected["input"].to(device)
    length = len(x)
    scores = (x.float() @ weights["gate_kernel"].float()).sigmoid()
    ids = (scores + weights["router_bias"]).topk(8, sorted=False).indices.sort(1).values
    gamma = scores.gather(1, ids)
    gamma = (gamma / (gamma.sum(1, keepdim=True) + 1e-20) * (8**0.5)).to(BF).float()

    # Reproduce CPU reduction order without assuming that GPU topk returns the same slots.
    order = expected["reduction_order"].to(device)
    local = ids.gather(1, order).int().contiguous()
    gains = gamma.gather(1, order).contiguous()
    shared = (x @ weights["shared_up_proj"].T.contiguous().T).relu().square()
    shared = shared @ weights["shared_down_proj"].T.contiguous().T
    scales = weights["expert_output_norm.scale"]
    other = weights["shared_expert_output_norm.scale"]

    def pair(name):
        return weights[name], weights[name + "_scale"]

    if device == "cuda":
        from vllm_cdna2.models.inkling2_mini.expert_gpu import _ergo
        from vllm_cdna2.models.inkling2_mini.triton_ops import ergo_merge

        project = _ergo(torch, "mxfp4", local, 8)
        up = project(x, pair("up_proj"))
        act = project(x, pair("up_proj"), fused=True)
        down = project(act, pair("down_proj"), down=True)
        result = torch.empty_like(x)
        ergo_merge[(length,)](
            down,
            shared,
            scales,
            other,
            local,
            gains,
            result,
            128,
            8,
            1e-12,
            num_warps=4,
            enable_fp_fusion=False,
        )
    else:
        # CPU rehearsal consumes the same saved inputs and route permutation.
        up = (unpack(*pair("up_proj"))[local] @ x[:, None, :, None]).squeeze(-1)
        act = up.relu().square()
        down = (unpack(*pair("down_proj"))[local] @ act.unsqueeze(-1)).squeeze(-1)
        norm = torch.nn.functional.rms_norm(down.float(), (128,), eps=1e-12)
        routed = ((norm * scales[local]).to(BF) * gains[..., None]).sum(1).to(BF)
        result = routed + torch.nn.functional.rms_norm(shared.float(), (128,), other, 1e-12).to(BF)

    def canonical(rows):
        index = order.argsort(1)[..., None].expand(-1, -1, 128)
        return rows.reshape(length, 8, 128).gather(1, index)

    actual = dict(
        ids=ids,
        gamma=gamma,
        up=canonical(up),
        activation=canonical(act),
        down=canonical(down),
        shared_down=shared,
        mlp=result,
    )
    errors = {}
    for name, value in actual.items():
        ref = expected[name]
        if value.shape != ref.shape or value.dtype != ref.dtype or not value.isfinite().all():
            raise ValueError(f"Invalid {name} output")
        errors[name] = (value.cpu() - ref).abs().max().item()
    return errors


@torch.inference_mode()
def run(checkpoint, directory, output, device):
    torch.set_num_threads(4)
    report = dict(device=device, torch=torch.__version__, cases={}, serving=False)
    if device == "gfx90a":
        from vllm_cdna2.models.inkling2_mini.components import gpu

        _, report["devices"] = gpu()
        device = "cuda"
    raw = load(checkpoint)
    refs = reference(directory)
    report["reference_sha256"] = sha(directory / "reference.safetensors")
    for case in ("short", "window", "control"):
        for i in [1] if case == "control" else [1, 2, 3]:
            name = "control" if case == "control" else f"{case}.layer{i}"
            prefix = f"layers.{i}.feed_forward."
            w = {k[len(prefix) :]: v.to(device) for k, v in raw.items() if k.startswith(prefix)}
            expected = {k[len(name) + 1 :]: v for k, v in refs.items() if k.startswith(name + ".")}
            if case == "control":
                for key in ("router_bias", "expert_output_norm.scale", "shared_expert_output_norm.scale"):
                    w[key] = expected[key].to(device)
            report["cases"][name] = replay(w, expected, device)
    report["exact"] = all(not any(row.values()) for row in report["cases"].values())
    save(output, report)
    if not report["exact"]:
        raise ValueError(f"Review differences against the CPU reference in {output}")
    print("All seven expert replays matched exactly on", report["device"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", choices=("cpu", "gfx90a"), default="cpu")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output file")
    run(args.checkpoint, args.directory, args.output, args.device)
