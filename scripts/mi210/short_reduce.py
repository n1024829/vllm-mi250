"""Screen dimension tiling of the Mini parity merge for single-user 4K graph decode."""

import argparse
import math
from pathlib import Path
from statistics import median

import triton
import triton.language as tl

from cdna2.io import save


@triton.jit
def _merge(parts, masses, gates, sinks, out, count, stride_mass, WIDTH: tl.constexpr):
    # One live query. No padding, no second block of partials, 24 heads of dimension 128.
    h = tl.program_id(0)
    d = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    t = tl.arange(0, 64)
    lse = tl.load(masses + h * stride_mass + t, t < count, other=-float("inf"))
    peak = tl.max(lse, 0)
    weight = tl.math.exp2(lse - peak)
    denom = tl.sum(weight, 0)
    partial = tl.load(parts + (t * 24 + h)[:, None] * 128 + d[None, :],
                      weight[:, None] > 0, other=0.0)
    value = tl.sum(partial * weight[:, None], 0) / denom
    gate = tl.load(gates + h * 128 + d).to(tl.float32)
    sink = tl.load(sinks + h).to(tl.float32)
    lse_e = (peak + tl.math.log2(denom)) * 0.6931471805599453
    value = value * (1.0 / (1.0 + tl.math.exp2(-gate * 1.4426950408889634)))
    value = value * (1.0 / (1.0 + tl.math.exp2(-(lse_e - sink) * 1.4426950408889634)))
    tl.store(out + h * 128 + d, value.to(out.dtype.element_ty))


def probe(torch, ops, local):
    torch.manual_seed(445 + int(local))
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    heads, kv, dim, page = 24, 8, 128, 64
    q, gate, sink = rand(1, heads, dim), rand(1, heads * dim), rand(1, heads)
    bias = rand(1, heads, 1280)
    k, v = rand(65, page, kv, 2 * dim).split(dim, -1)
    table = (1 + torch.randperm(64, device="cuda", dtype=torch.int32)).view(1, 64)
    seq = torch.tensor([1025], device="cuda", dtype=torch.int32)
    cu = torch.arange(2, device="cuda", dtype=torch.int32)
    splits = ops.plan_decode_attention(local, 1, 1, heads, kv, 1024)
    count = ops._target_tiles(64, page, 1023 if local else -1)
    if count != (17 if local else 64):
        raise ValueError("Unexpected partial count")

    def reference():
        out = torch.empty_like(gate)
        ops.rel_decode_attention(q, k, v, bias, gate, sink, out, block_table=table, cache_seqlens=seq,
                                 cu_seqlens_q=cu, max_query_len=1, num_actual_tokens=1,
                                 softmax_scale=dim**-.5, is_local=local, num_splits=splits)
        return out

    def launch():
        return ops._launch(q, k, v, bias, None, None, table, seq, cu, 1, dim**-.5,
                           1023 if local else -1, draft=False, num_splits=splits)

    def reduce(data, width, dtype):
        parts, mass = data
        out = torch.empty_like(gate, dtype=dtype)
        if width:
            _merge[(heads, dim // width)](parts, mass, gate, sink, out, count, mass.stride(0),
                                          WIDTH=width, num_warps=1, enable_fp_fusion=False)
        else:
            ops._combine(parts, mass, gate, sink, out, cu, count, True)
        return out

    def same(x, y):
        bits = torch.int32 if x.dtype == torch.float32 else torch.int16
        return x.dtype == y.dtype and torch.equal(x.view(bits), y.view(bits))

    widths = [0, 128, 64, 32, 16]
    rejected = []
    lengths = (65, 832, 833, 1024, 1025, 1088, 1151, 2049, 4096)
    for length in lengths:
        seq.fill_(length)
        q.normal_()
        data = launch()
        expected = reference()
        fp = reduce(data, 0, torch.float32)
        if not fp.isfinite().all() or not same(reduce(data, 0, gate.dtype), expected):
            raise ValueError("Unstable short merge control")
        for width in widths[1:]:
            if not same(reduce(data, width, torch.float32), fp) or not same(reduce(data, width, gate.dtype), expected):
                rejected.append(dict(width=width, length=length))
                widths.remove(width)

    graphs, outputs = {}, {}
    for width in widths:
        graphs[width] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[width], stream=torch.cuda.current_stream()):
            outputs[width] = reduce(launch(), width, gate.dtype)
    q.neg_()
    seq.fill_(1088)
    target = reference()
    if not target.isfinite().all() or same(target, expected):
        raise ValueError("Invalid changed-input control")
    for width, graph in graphs.items():
        outputs[width].fill_(float("nan"))
        graph.replay()
        if not same(outputs[width], target):
            raise ValueError("Changed-input graph mismatch")
    samples = {w: [] for w in widths}
    repeats = 32
    for i in range(30):
        for w in widths:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                graphs[w].replay()
            stop.record()
            stop.synchronize()
            elapsed = start.elapsed_time(stop) / repeats
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Invalid device timing")
            samples[w].append(elapsed)
        widths.reverse()
        if i % 2:
            widths = widths[1:] + widths[:1]
    if not all(same(x, target) for x in outputs.values()):
        raise ValueError("Timed graph mismatch")
    return dict(case="local" if local else "full", history=1088, positions=list(lengths),
                exact=True, replay=True, graph_repeats=repeats, rejected=rejected,
                checks=[dict(width=w, samples_ms=v, median_ms=median(v)) for w, v in samples.items()])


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
        for local in (True, False):
            result["checks"].append(probe(torch, attention, local))
            save(args.output, result)


if __name__ == "__main__":
    main()
