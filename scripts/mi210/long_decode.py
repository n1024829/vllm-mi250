"""Isolated Mini target decode scheduling checks. Never change the served model."""
import argparse
import math
from pathlib import Path
from statistics import median

from cdna2.io import save


def probe(torch, ops, length, rows):
    heads, kv, dim, page = 24, 8, 128, 64
    pages = math.ceil(length / page)
    torch.manual_seed(9401 + rows)
    current = ops.plan_decode_attention(False, rows, 1, heads, kv, 1024)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    q, gate, sink = rand(rows, heads, dim), rand(rows, heads * dim), rand(rows, heads)
    bias = rand(rows, heads, 1280)
    k, v = rand(pages + 1, page, kv, 2 * dim).split(dim, -1)
    table = torch.stack([1 + torch.randperm(pages, device="cuda", dtype=torch.int32) for _ in range(rows)])
    seq = torch.tensor([length - 17 * i for i in range(rows)], device="cuda", dtype=torch.int32)
    cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)

    def reference():
        out = torch.empty_like(gate)
        ops.rel_decode_attention(q, k, v, bias, gate, sink, out, block_table=table, cache_seqlens=seq,
                                 cu_seqlens_q=cu, max_query_len=1, num_actual_tokens=rows,
                                 softmax_scale=dim**-.5, is_local=False, num_splits=current)
        return out

    def parts(splits):
        return ops._launch(q, k, v, bias, None, None, table, seq, cu, 1, dim**-.5, -1,
                           draft=False, num_splits=splits)

    def merge(data, waves, dtype):
        part, mass = data
        out = torch.empty_like(gate, dtype=dtype)
        ops._split_combine_kernel[(rows, heads)](
            part, mass, gate, sink, out, cu, rows, pages, rows,
            mass.stride(0), gate.stride(0), sink.stride(0), H=heads, D=dim,
            GATED=True, BLOCK_S=64, num_warps=waves, enable_fp_fusion=False)
        return out

    def equal(a, b):
        integer = torch.int32 if a.dtype == torch.float32 else torch.int16
        return a.dtype == b.dtype and torch.equal(a.view(integer), b.view(integer))

    # Require exact partials, FP32 post-gate values and BF16 output on
    # three inputs before comparing any candidate with the real entry point.
    splits = sorted({current, 32, 64, 128, 256})
    waves = [1, 2, 4, 8]
    discarded = []
    for _ in range(3):
        q.normal_()
        data = parts(current)
        expected = reference()
        if not expected.isfinite().all() or not equal(merge(data, 1, gate.dtype), expected):
            raise ValueError("Invalid decode control")
        fp32 = merge(data, 1, torch.float32)
        for value in splits.copy():
            if not all(equal(a, b) for a, b in zip(data, parts(value), strict=True)):
                discarded.append(dict(splits=value, waves=1))
                splits.remove(value)
        for value in waves.copy():
            if not equal(merge(data, value, torch.float32), fp32) or not equal(merge(data, value, gate.dtype), expected):
                discarded.append(dict(splits=current, waves=value))
                waves.remove(value)
        del data
    if current not in splits or 1 not in waves:
        raise ValueError("Unstable control")
    graphs, outputs = {}, {}
    for s in splits:
        for w in waves:
            choice = (s, w)
            graphs[choice] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[choice], stream=torch.cuda.current_stream()):
                outputs[choice] = merge(parts(s), w, gate.dtype)
    q.neg_()
    seq.sub_(31)
    changed = reference()
    if equal(expected, changed) or not changed.isfinite().all():
        raise ValueError("Invalid changed-input control")
    for choice, graph in graphs.items():
        outputs[choice].fill_(float("nan"))
        graph.replay()
        if not equal(outputs[choice], changed):
            raise ValueError("Changed-input graph mismatch")
    samples = {choice: [] for choice in graphs}
    repeats = 8
    order = list(graphs)
    for i in range(20):
        for choice in order:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                graphs[choice].replay()
            stop.record()
            stop.synchronize()
            elapsed = start.elapsed_time(stop) / repeats
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Invalid device timing")
            samples[choice].append(elapsed)
        order.reverse()
        if i % 2:
            order = order[1:] + order[:1]
    if not all(equal(t, changed) for t in outputs.values()):
        raise ValueError("Timed graph output changed")
    results = [dict(splits=s, waves=w, median_ms=median(values), samples_ms=values)
               for (s, w), values in samples.items()]
    return dict(length=length, tokens=rows, splits=current, graph_repeats=repeats, replay=True,
                exact=True, rejected=discarded, checks=results)


def main():
    from cdna2.bench import build_identity
    from cdna2.components import gpu
    from cdna2_inkling.ops import attention

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch, devices = gpu()
    if (args.output.exists() or len(devices) != 1 or "MI210" not in torch.cuda.get_device_name()
            or not attention.MINI_PARITY):
        parser.error("Require a fresh output, the Mini parity build and one MI210")
    result = dict(diagnostic=True, checks=[], **build_identity())
    with torch.cuda.stream(torch.cuda.Stream()):
        for length in (4096, 262912):
            for n in (1, 2):
                result["checks"].append(probe(torch, attention, length, n))
                save(args.output, result)


if __name__ == "__main__":
    main()
