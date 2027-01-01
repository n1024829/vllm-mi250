"""One MI210, synthetic Mini rank. Compare full and live-length gated merges."""

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl

from scripts import mini_reader_device as probe
from scripts.mini_reader_device import emit, require
from scripts.mini_reader_rank import CASES, Rank, digest, exact
from vllm_cdna2.kernels.common import attention
from vllm_cdna2.kernels.common.attention import parity
from vllm_cdna2.models.inkling2_mini import q8_reader


@triton.jit
def _live_merge(Parts, Mass, Gate, Sink, Y, Cu, Seq, N: tl.constexpr, T, stride_lh, stride_gate, stride_sink):
    # At most two packed requests. Padding rows are handled by the stock kernel.
    request = 0
    if N == 2:
        request = (tl.program_id(0) >= tl.load(Cu + 1)).to(tl.int32)
    tiles = tl.cdiv(tl.load(Seq + request), 64)
    # Keep the physical head stride even when the logical prefix shrinks.
    parity._split_combine_kernel(
        Parts,
        Mass,
        Gate,
        Sink,
        Y,
        Cu,
        N,
        tiles,
        T,
        stride_lh,
        stride_gate,
        stride_sink,
        H=12,
        D=128,
        GATED=True,
        BLOCK_S=64,
    )


def merge(run, live):
    args = (run.parts, run.mass, run.gate, run.sink, run.y, run.cu)
    strides = (run.nt, run.mass.stride(0), run.gate.stride(0), run.sink.stride(0))
    grid = (run.nt, run.h)
    if live:
        return _live_merge[grid](*args, run.seq, run.n, *strides, num_warps=1, enable_fp_fusion=False)
    return parity._split_combine_kernel[grid](
        *args,
        run.n,
        run.tiles,
        *strides,
        H=12,
        D=128,
        BLOCK_S=64,
        GATED=True,
        num_warps=1,
        enable_fp_fusion=False,
    )


def compare(run, name, case, out):
    q8_reader.check(*run.args, **run.meta)

    def decode(live):
        run.reset()
        reader = run.read("q8v+base", 0)
        return reader, merge(run, live)

    def reference():
        q8_reader.decode(*run.args, **run.meta)
        return run.y.clone()

    frozen = reference()
    require(frozen[: sum(m for _, m in case)].any(), "Empty control")
    code = {}
    graphs = {}
    merges = {}
    for arm, live in (("full", False), ("live", True)):
        reader, kernel = decode(live)
        exact(name, arm, frozen, run.y)
        code[arm] = (
            probe.record(out, reader, "_reader_q8v")["sha256"],
            probe.record(out, kernel, "_live_merge" if live else "_split_combine_kernel")["sha256"],
        )
        graphs[arm] = probe.capture(lambda live=live: decode(live))
        merges[arm] = probe.capture(lambda live=live: merge(run, live))
    require(code["full"][0] == code["live"][0] and code["full"][1] != code["live"][1], "Dispatch")

    def check(change):
        expected = reference()
        for graph in graphs.values():
            run.parts.fill_(torch.nan)
            run.mass.fill_(torch.nan)
            run.y.fill_(torch.nan)
            graph.replay()
            exact(name, change, expected, run.y)
        return expected

    check("poison")
    first = case[0][1]
    slot = int(run.table[0, 1])
    for change, page in (("alias", int(run.table[0, 0])), ("replace", len(run.kv) - 1)):
        run.table[0, 1] = page
        changed = check(change)
        require(not torch.equal(changed[:first], frozen[:first]), "Stale page")
        exact(name, "isolation", frozen[first:], changed[first:])
    run.table[0, 1] = slot
    seq, cu = run.seq.clone(), run.cu.clone()
    run.cu[1:].fill_(1)
    run.seq.zero_()
    run.seq[0] = 65
    require(not check("shrink")[1:].any(), "Stale padding")
    run.cu.zero_()
    run.seq.zero_()
    require(not check("cancel").any(), "Stale cancelled rows")
    run.seq.copy_(seq)
    run.cu.copy_(cu)
    exact(name, "refill", frozen, check("refill"))
    for phase, arms in (("merge", merges), ("total", graphs)):
        for graph in arms.values():
            run.y.fill_(torch.nan)
            graph.replay()
            exact(name, phase, frozen, run.y)
        probe.paired(name, phase, arms)
        exact(name, "timed", frozen, run.y)
    run.y.fill_(torch.nan)
    exact(name, "rollback", frozen, reference())
    emit("verified", case=name, code=code, output=digest(frozen), peak=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    probe.identity()
    require(triton.knobs.amd.use_buffer_ops and attention.attention is parity, "Stock parity only")
    args.out.mkdir()
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in reversed(CASES) if args.reverse else CASES:
            pages, case = CASES[name]
            torch.cuda.reset_peak_memory_stats()
            width = max(m for _, m in case)
            data = probe.fixture(case, name.startswith("shared"), heads=12, pages_per_row=pages, width=width)
            splits = attention.plan_target_decode_attention(False, len(case), width, 12, 4, 1024)
            require(splits == 52 // len(case), "Expected MI210 split plan")
            run = Rank({}, data, splits)
            run.meta.update(max_query_len=width, num_actual_tokens=sum(m for _, m in case))
            compare(run, name, case, args.out)
            del run, data
    emit("complete", reverse=args.reverse)


if __name__ == "__main__":
    main()
