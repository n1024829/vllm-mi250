"""One-row gfx90a Mini BF16 projections. Sweep tiles on identical captured streams."""
import argparse
from pathlib import Path
from statistics import median

from .bench import build_identity
from .components import gpu
from .io import append, save


def measure(torch, streams, n, k, dtype):
    from cdna2_inkling.ops.linear import _k_group_kernel, _k_group_sum_kernel, linear_k_groups
    from cdna2_inkling.ops.loop import _grouped_linear_kernel, grouped_linear
    from vllm.triton_utils import triton
    shape = (streams,) if streams else ()
    x = torch.randn((*shape, 1, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((*shape, n, k), device="cuda", dtype=torch.bfloat16)
    op = grouped_linear if streams else linear_k_groups
    ref = op(x, w, dtype)
    pair = op(torch.cat((x, torch.randn_like(x)), dim=-2), w, dtype)
    assert torch.equal(ref.view(torch.int16), pair[..., :1, :].view(torch.int16))
    y = torch.empty_like(ref)
    groups = triton.cdiv(k, 1024)
    partial = torch.empty((groups, 1, n), device="cuda", dtype=torch.float32)

    def launch(bn, warps, split):
        blocks = triton.cdiv(n, bn)
        if streams:
            _grouped_linear_kernel[(streams, 1, blocks)](x, w, y, 1, n, k, 16, bn, 64,
                num_warps=warps, num_stages=1, enable_fp_fusion=False)
        else:
            _k_group_kernel[(blocks, 1, groups if split else 1)](
                x, w, partial if split else y, 1, n, k, 16, bn, split, num_warps=warps,
                num_stages=1, enable_fp_fusion=False)
            if split:
                _k_group_sum_kernel[(triton.cdiv(n, 1024),)](partial, y, n, groups, 1024)

    baseline = (64 if streams and n > 64 else 32, 4, not streams)
    variants = [baseline] + [(bn, warps, split) for bn in (16, 32, 64) for warps in (1, 2, 4)
                             for split in ((False,) if streams else (True, False))
                             if (bn, warps, split) != baseline]
    graphs, rejected = {}, {}
    for params in variants:
        name = "-".join(map(str, params))
        y.fill_(float("nan"))
        launch(*params)
        different = y.view(torch.int16) != ref.view(torch.int16)
        if different.any():
            if params == baseline:
                raise ValueError("Baseline launch differs from serving")
            rejected[name] = int(different.sum())
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(32):
                launch(*params)
        y.fill_(float("nan"))
        graph.replay()
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
        graphs[name] = graph
    order = list(graphs)
    samples = {name: [] for name in order}
    for r in range(15):
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 32)
        order = order[1:] + order[:1]
    medians = {name: median(v) for name, v in samples.items()}
    control = next(iter(medians))
    print(streams, n, k, control, round(medians[control], 2), sorted(medians.items(), key=lambda p: p[1])[:3],
          "rejected", rejected, flush=True)
    return dict(streams=streams, n=n, k=k, dtype=str(dtype), control=control, rejected=rejected,
                samples_us=samples, median_us=medians)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    if any(out.iterdir()):
        parser.error("Use an empty directory")
    torch, devices = gpu()
    assert len(devices) == 1
    torch.manual_seed(20261212)
    save(out / "config.json", dict(seed=20261212, fixture="synthetic BF16 Mini projections", **build_identity()))
    for n, k in ((8600, 2304), (6552, 2304), (1024, 2304), (2304, 3072), (128, 2304), (96, 2304), (32, 2304)):
        append(out / "components.jsonl", measure(torch, 0, n, k, torch.float32 if n==128 else torch.bfloat16))
    for streams in (1, 3):
        for n, k in ((64, 4608), (4608, 64)):
            append(out / "components.jsonl", measure(torch, streams, n, k, torch.float32 if k==64 else torch.bfloat16))


if __name__ == "__main__":
    main()
