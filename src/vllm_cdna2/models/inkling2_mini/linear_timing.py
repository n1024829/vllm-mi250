"""Mini BF16 projection screen for ordinary decode or fixed-width verification."""

import argparse
from pathlib import Path
from statistics import median

from vllm_cdna2.io import append, save, sha
from vllm_cdna2.models.inkling2_mini.components import gpu
from vllm_cdna2.runtime import build_identity, check_version


def shapes():
    """(streams, output columns, input columns, FP32 output)."""
    for n, k in ((8600, 2304), (6552, 2304), (1024, 2304), (2304, 3072), (128, 2304), (96, 2304), (32, 2304)):
        yield 0, n, k, n == 128
    for streams in (1, 3):
        for n, k in ((64, 4608), (4608, 64)):
            yield streams, n, k, k == 64


def launches(streams, n):
    baseline = (64 if streams and n > 64 else 32, 4, not streams)
    yield baseline
    for bn in (16, 32, 64):
        for warps in (1, 2, 4):
            for split in (False,) if streams else (True, False):
                if (bn, warps, split) != baseline:
                    yield bn, warps, split


def rotation(streams, n, k, budget):
    """Whole BF16 matrices. Both arms capture the same number of launches."""
    if min(n, k, budget) <= 0 or streams < 0:
        raise ValueError("Invalid rotation geometry")
    size = max(streams, 1) * n * k * 2
    count = max(2, (budget + size - 1) // size)
    return count, size * count, count * max(1, (32 + count - 1) // count)


def measure(torch, streams, n, k, dtype, tokens=1, *, ring_bytes=0, rotate=False):
    if tokens not in (1, 8, 16) and not (ring_bytes and tokens in (5, 10)):
        raise ValueError("Expected one ordinary row or a full verifier width")
    if rotate and not ring_bytes:
        raise ValueError("Rotation needs an explicit weight budget")
    from vllm.triton_utils import triton

    from vllm_cdna2.models.inkling2.backend.ops.linear import (
        _k_group_kernel,
        _k_group_sum_kernel,
        linear_k_groups,
    )
    from vllm_cdna2.models.inkling2.backend.ops.loop import _grouped_linear_kernel, grouped_linear

    shape = (streams,) if streams else ()
    x = torch.randn((*shape, tokens, k), device="cuda", dtype=torch.bfloat16)
    slots, footprint, repetitions = rotation(streams, n, k, ring_bytes) if ring_bytes else (1, 0, 32)
    weights = [torch.randn((*shape, n, k), device="cuda", dtype=torch.bfloat16) for _ in range(slots)]
    w = weights[0]
    op = grouped_linear if streams else linear_k_groups
    ref = op(x, w, dtype)
    pair = op(torch.cat((x, torch.randn_like(x)), dim=-2), w, dtype)
    if not torch.equal(ref.view(torch.int16), pair[..., :tokens, :].view(torch.int16)):
        raise ValueError("Serving projection depends on batch neighbours")
    original = x.clone()
    changed = x.flip(-1)
    second = op(changed, w, dtype)
    y = torch.empty_like(ref)
    groups = triton.cdiv(k, 1024)
    partial = torch.empty((groups, tokens, n), device="cuda", dtype=torch.float32)

    def launch(bn, warps, split, weight=w, result=y):
        blocks = triton.cdiv(n, bn)
        if streams:
            _grouped_linear_kernel[(streams, 1, blocks)](
                x,
                weight,
                result,
                tokens,
                n,
                k,
                16,
                bn,
                64,
                num_warps=warps,
                num_stages=1,
                enable_fp_fusion=False,
            )
        else:
            _k_group_kernel[(blocks, 1, groups if split else 1)](
                x,
                weight,
                partial if split else result,
                tokens,
                n,
                k,
                16,
                bn,
                split,
                num_warps=warps,
                num_stages=1,
                enable_fp_fusion=False,
            )
            if split:
                _k_group_sum_kernel[(triton.cdiv(tokens * n, 1024),)](
                    partial, result, tokens * n, groups, 1024
                )

    variants = list(launches(streams, n))
    cycle = weights if rotate else [w] * slots
    outputs = [y] + [torch.empty_like(y) for _ in range(slots - 1)]
    checks = [(changed, [second]), (original, [ref])]
    if slots > 1:
        if len({v.data_ptr() for v in weights}) != slots:
            raise ValueError("Aliased projection weights")
        for value, expected in checks:
            expected.extend(op(value, v, dtype) for v in cycle[1:])
    baseline = variants[0]
    graphs, rejected = {}, {}
    for params in variants:
        name = "-".join(map(str, params))
        y.fill_(float("nan"))
        partial.fill_(float("nan"))
        launch(*params)
        different = y.view(torch.int16) != ref.view(torch.int16)
        if different.any():
            if params == baseline:
                raise ValueError("Baseline launch differs from serving")
            rejected[name] = int(different.sum())
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(repetitions):
                launch(*params, cycle[i % slots], outputs[i % slots])
        for data, expected in checks:
            x.copy_(data)
            for buf in outputs:
                buf.fill_(float("nan"))
            partial.fill_(float("nan"))
            graph.replay()
            if any(
                not torch.equal(buf.view(torch.int16), wanted.view(torch.int16))
                for buf, wanted in zip(outputs, expected, strict=True)
            ):
                raise ValueError(f"Graph replay mismatch for {params} at width {tokens}")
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
            samples[name].append(start.elapsed_time(end) * 1000 / repetitions)
        order = order[1:] + order[:1]
    medians = {name: median(v) for name, v in samples.items()}
    control = next(iter(medians))
    print(
        streams,
        n,
        k,
        control,
        round(medians[control], 2),
        sorted(medians.items(), key=lambda p: p[1])[:3],
        "rejected",
        rejected,
        flush=True,
    )
    return dict(
        streams=streams,
        n=n,
        k=k,
        tokens=tokens,
        dtype=str(dtype),
        control=control,
        rejected=rejected,
        samples_us=samples,
        median_us=medians,
        **(
            dict(
                rotation=rotate,
                slots=slots,
                graph_launches=repetitions,
                weight_bytes=footprint if rotate else footprint // slots,
            )
            if ring_bytes
            else {}
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", type=int, choices=(1, 8, 16), default=1)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use an empty directory")
    torch, devices = gpu()
    if len(devices) != 1:
        parser.error("Expose one gfx90a device")
    torch.manual_seed(20261212)
    save(
        out / "config.json",
        dict(
            seed=20261212,
            tokens=args.tokens,
            devices=devices,
            vllm=check_version(),
            fixture="synthetic BF16 Mini projections",
            **build_identity(),
        ),
    )
    for streams, n, k, fp32 in shapes():
        dtype = torch.float32 if fp32 else torch.bfloat16
        append(out / "components.jsonl", measure(torch, streams, n, k, dtype, args.tokens))
    save(
        out / "complete.json",
        dict(cases=len(list(shapes())), config=sha(out / "config.json"), data=sha(out / "components.jsonl")),
    )


if __name__ == "__main__":
    main()
