"""Diagnostic graph replay on a locked resident Flash MTP expert bank."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5_flash.expert_graph import LATENT, RANKS, WIDTH, ExpertGraph

PREFIX = "mtp_layers.0."


def reference(weights, rank, ids, x, part):
    # Decode the original matrix before slicing, independently of the GPU layout.
    span = slice(rank * WIDTH, (rank + 1) * WIDTH)
    outputs = []
    for slot, expert in enumerate(ids.flatten().tolist()):
        key = f"{PREFIX}experts.{expert}.w{part}.weight"
        full = fast._decode_pairs(weights[key], weights[key + "_scale"])
        matrix = full[span] if part == 1 else full[:, span]
        outputs.append(matrix.float() @ x[0 if part == 1 else slot].float())
    return torch.stack(outputs)


def compare(actual, expected):
    delta = (actual - expected).norm(dim=1)
    error = delta / expected.norm(dim=1).clamp_min(1e-30)
    if not torch.isfinite(error).all() or error.max() > 1e-5:
        raise ValueError(f"FP32 slot relative L2 {error.tolist()}")
    return dict(
        max_relative_l2=error.max().item(),
        changed_bf16=(actual.bfloat16() != expected.bfloat16()).sum().item(),
    )


def verify(graph, weights, rank, x, ids):
    graph.x.copy_(x)
    graph.ids.copy_(ids)
    graph.w2.fill_(float("nan"))
    result = graph.replay().cpu()
    prepared = cpu.mx_input(x)
    torch.testing.assert_close(graph.prepared.cpu(), prepared, rtol=0, atol=0)
    w1 = graph.w1.cpu()
    first = compare(w1, reference(weights, rank, ids, prepared, 1))
    # Compare W2 on identical operands, isolating any W1 rounding difference.
    hidden = cpu.mx_input(cpu.activate(w1.bfloat16(), 16.0, routed=True))
    torch.testing.assert_close(graph.hidden.cpu(), hidden, rtol=0, atol=0)
    second = compare(result, reference(weights, rank, ids, hidden, 2))
    return result, dict(w1=first, w2=second)


def diagnostic(graph):
    samples = []
    for _ in range(10):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(100):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 10)
    return dict(median_us=statistics.median(samples), min_us=min(samples), max_us=max(samples))


@torch.inference_mode()
def check(root, rank):
    if not torch.version.hip or torch.cuda.device_count() != 1 or "MI210" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected one MI210")
    cfg, weights, manifest = store.load(root, "flash")
    if cfg["squared_relu_tanh_clamp_scale"] != 16.0:
        raise ValueError("Unexpected activation clamp")
    torch.cuda.reset_peak_memory_stats()
    graph = ExpertGraph(weights, PREFIX, rank)
    rng = torch.Generator().manual_seed(186)
    a, b = torch.randn((2, 1, LATENT), generator=rng).bfloat16()
    low = torch.arange(10, dtype=torch.int32).reshape(1, 10)
    high = 511 - low
    checks = []
    for x, ids in ((a, low), (a, high), (b, high), (a, low.flip(1)), (a, low)):
        result, errors = verify(graph, weights, rank, x, ids)
        if not checks:
            first = result
        checks.append(errors)
    if not torch.equal(first, result):
        raise ValueError("Restored input did not reproduce first replay")
    return dict(
        device=torch.cuda.get_device_name(),
        rank=rank,
        manifest=manifest["layout"],
        bank_bytes=sum(t.nbytes for t in (*graph.up, *graph.down)),
        checks=checks,
        diagnostic=diagnostic(graph),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--rank", type=int, choices=range(RANKS), required=True)
    args = cli.parse_args()
    print(json.dumps(check(args.root, args.rank)))
