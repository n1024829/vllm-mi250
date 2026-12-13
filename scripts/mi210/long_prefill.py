"""Compare Mini's bounded prefill with independent single-query decode launches."""
import argparse
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

from cdna2.io import save


def run(torch, ops, past, n, compare=False):
    heads, kv, dim, page, extent = 24, 8, 128, 64, 1280
    pages = 262912 // page
    torch.manual_seed(913)
    bf = torch.bfloat16

    def rand(*shape):
        return torch.randn(shape, dtype=bf, device="cuda")

    k = rand(pages + 1, page, kv, dim)
    v = rand(pages + 1, page, kv, dim)
    q = rand(n + 2, heads, dim)
    gates = rand(n + 2, heads * dim)
    sinks = rand(n + 2, heads)
    bias = rand(n + 2, heads, extent)
    table = (1 + torch.randperm(pages, device="cuda", dtype=torch.int32))[None]
    out = torch.full_like(gates, float("nan"))
    lengths = torch.tensor([past + n], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    scale = dim ** -.5
    allocated = []
    launch = ops._launch

    def observe(*args, **kwargs):
        result = launch(*args, **kwargs)
        allocated.append(sum(t.numel() * t.element_size() for t in result))
        return result

    def forward():
        ops.gated_rel_attention(q, k, v, bias, gates, sinks, out, block_table=table,
                                cache_seqlens=lengths, cu_seqlens_q=offsets, max_seqlen_q=n,
                                num_actual_tokens=n, softmax_scale=scale, window=-1)

    with patch.object(ops, "_launch", observe):
        forward()
    required = ops._partial_bytes(pages, n, heads, dim)
    if (sum(allocated) != required or max(allocated) > 2**30 or len(allocated) < 2
            or not out.isfinite().all() or out[n:].count_nonzero()):
        raise ValueError("Incomplete output, incorrect coverage or scratch allocation")

    # Decode a selection around every 128-row boundary. A single query's
    # relative-bias tile can end before the prefill tile when past is unaligned.
    # Translate its columns so that every key sees exactly the original bias.
    indices = sorted({0, n - 1, *(i for j in range(128, n, 128) for i in (j - 1, j, j + 1) if i < n)})
    mismatches = []
    for i in indices:
        col = math.ceil((past + min(n, (i // 128 + 1) * 128)) / 128) * 128
        delta = col - math.ceil((past + i + 1) / 128) * 128
        assert delta in (0, 128)
        translated = torch.zeros_like(bias[i:i+1])
        translated[:, :, delta:] = bias[i:i+1, :, :extent-delta]
        row = torch.empty_like(gates[:1])
        ops.rel_decode_attention(q[i:i+1], k, v, translated, gates[i:i+1], sinks[i:i+1], row,
                                 block_table=table, cache_seqlens=lengths - (n - 1 - i),
                                 cu_seqlens_q=offsets.clamp_max(1), max_query_len=1, num_actual_tokens=1,
                                 softmax_scale=scale, is_local=False, num_splits=17)
        if not torch.equal(out[i:i+1].view(torch.int16), row.view(torch.int16)):
            mismatches.append(i)
    report = dict(history=past, tokens=n, required_bytes=required, peak_partial_bytes=max(allocated),
                  launches=len(allocated), positions=indices, differing=mismatches, passed=not mismatches)
    if compare and not mismatches:
        baseline = out.clone()
        candidates = (1, 16, 64, 128)
        samples = {str(s): [] for s in candidates}

        def split(*args, **kwargs):
            # Vary only the physical assignment of logical 64-key tiles.
            kwargs["num_splits"] = count
            return launch(*args, **kwargs)

        with patch.object(ops, "_launch", split):
            for count in candidates:
                out.fill_(float("nan"))
                forward()
                if not torch.equal(out.view(torch.int16), baseline.view(torch.int16)):
                    raise ValueError(f"Parallel prefill mismatch at {count} splits")
            for i in range(12):
                order = candidates[i % 4:] + candidates[:i % 4]
                for count in order:
                    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    forward()
                    stop.record()
                    stop.synchronize()
                    samples[str(count)].append(start.elapsed_time(stop))
        report.update(samples_ms=samples, median_ms={k: median(v) for k, v in samples.items()})
    return report


def warmup_batch(torch, ops):
    """Replay the 16 x 2 warm-up shape with fewer live queries and changed inputs."""
    heads, kv, dim, page = 24, 8, 128, 64
    pages = 262912 // page
    torch.manual_seed(927)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    q, gate, sink = rand(32, heads, dim), rand(32, heads * dim), rand(32, heads)
    bias = rand(32, heads, 1280)
    k, v = rand(pages + 1, page, kv, 2 * dim).split(dim, -1)
    table = torch.stack([1 + torch.randperm(pages, device="cuda", dtype=torch.int32) for _ in range(16)])
    offsets = torch.arange(17, dtype=torch.int32, device="cuda") * 2
    lengths = torch.arange(16, dtype=torch.int32, device="cuda") * 13 + 262144
    output = torch.empty_like(gate)

    def decode(rows, requests, cu, target):
        ops.rel_decode_attention(
            q[rows], k, v, bias[rows], gate[rows], sink[rows], target,
            block_table=table[requests], cache_seqlens=lengths[requests], cu_seqlens_q=cu,
            max_query_len=2, num_actual_tokens=len(target), softmax_scale=dim**-.5,
            is_local=False, num_splits=1)

    def batch():
        decode(slice(None), slice(None), offsets, output)

    def check(live):
        if output[live:].count_nonzero() or not output.isfinite().all():
            raise ValueError("Nonfinite or nonzero padding")
        for request in range(16):
            start = 2 * request
            rows = slice(start, min(start + 2, live))
            isolated = torch.empty_like(output[rows])
            decode(rows, slice(request, request + 1), offsets[request:request+2] - start, isolated)
            if not torch.equal(output[rows].view(torch.int16), isolated.view(torch.int16)):
                raise ValueError(f"Warm-up batch mismatch at request {request}")

    allocated = []
    launch = ops._launch

    def observe(*args, **kwargs):
        result = launch(*args, **kwargs)
        allocated.append(sum(t.numel() * t.element_size() for t in result))
        return result

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), patch.object(ops, "_launch", observe):
        batch()
    torch.cuda.current_stream().wait_stream(stream)
    check(32)
    if len(allocated) != 2 or max(allocated) > 2**30:
        raise ValueError("Incorrect warm-up partial allocation")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        batch()
    q.neg_()
    offsets[-1] = 31
    output.fill_(float("nan"))
    graph.replay()
    check(31)
    return dict(launches=len(allocated), peak_partial_bytes=max(allocated), tokens=32,
                replay=True, positions=[32, 31], passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", action="store_true", help="Check and time split counts on identical inputs")
    parser.add_argument("--warmup-batch", action="store_true", help="Check multi-request decode warm-up and replay")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output")
    from cdna2.bench import build_identity
    from cdna2.components import gpu
    from cdna2_inkling.ops import attention

    torch, devices = gpu()
    if len(devices) != 1 or "MI210" not in torch.cuda.get_device_name() or not attention.MINI_PARITY:
        parser.error("require one MI210 and the Mini parity site")
    report = dict(diagnostic=True, checks=[], **build_identity())
    if args.warmup_batch:
        report["warmup"] = warmup_batch(torch, attention)
        save(args.output, report)
    for past, n in ((262144, 512), (262127, 385)):
        report["checks"].append(run(torch, attention, past, n, args.compare))
        save(args.output, report)
    if not all(r["passed"] for r in report["checks"]):
        raise ValueError("Long prefill differs from isolated decode")


if __name__ == "__main__":
    main()
