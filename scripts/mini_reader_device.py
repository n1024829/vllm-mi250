"""One MI210, synthetic target-only Mini attention. No serving dispatch or fallback."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from itertools import accumulate, combinations
from pathlib import Path

import numpy as np
import torch

from scripts.mini_reader_lab import ARMS, STAGES, compile_lab, delta, load, metadata, rounding
from tests.helpers.mini_reader_gate import CHECKS, PAIRS, REPLAYS
from vllm_cdna2.runtime import check_version, rocm_build, site_hash


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), allow_nan=False), flush=True)


def require(ok, what):
    if not ok:
        raise ValueError(what)


def identity():
    import triton

    require(
        os.environ.get("TRITON_INTERPRET", "0") == "0" and torch.cuda.device_count() == 1, "Expected one GPU"
    )
    gpu = torch.cuda.get_device_properties(0)
    require(
        "MI210" in gpu.name
        and gpu.gcnArchName.split(":")[0] == "gfx90a"
        and gpu.total_memory >= 63 * 1024**3,
        "MI210",
    )
    require(
        version("torch") == "2.13.0+rocm10.1.0"
        and torch.version.hip == "7.16.26385"
        and check_version() == rocm_build()
        and version("triton") == "3.8.0+git669b31ac.rocm10.1.0"
        and triton.__version__ == "3.8.0",
        "runtime",
    )
    emit(
        "identity",
        device=gpu.name,
        arch=gpu.gcnArchName,
        cus=gpu.multi_processor_count,
        bytes=gpu.total_memory,
        hip=torch.version.hip,
        torch=version("torch"),
        triton=version("triton"),
        amd_buffer_ops=triton.knobs.amd.use_buffer_ops,
        vllm=check_version(),
        site=site_hash(),
    )


def record(out, obj, name):
    info = metadata(obj)
    require(info["name"] == name, "Wrong dispatch")
    if name.startswith(("_reader_", "_trace_")):
        if name.endswith("control"):
            shape, count = "32x32x8", 48
        elif "kq32" in name:
            shape, count = "32x32x8", 24
        else:
            shape, count = "16x16x16", 32 if "kq16" in name else 48
        mfma = {op: n for op, n in info["ops"].items() if op.startswith("v_mfma")}
        require(mfma == {f"v_mfma_f32_{shape}bf16_1k": count}, "Unexpected MFMA")
    path = out / info["sha256"]
    if not path.exists():
        path.mkdir()
        (path / "kernel.hsaco").write_bytes(obj.asm["hsaco"])
        for fmt in ("ttgir", "llir", "amdgcn"):
            (path / fmt).write_text(obj.asm[fmt])
        emit("code", **info)
    return info


def dispatch(arm):
    base, *variants = arm.split("+")
    return base + "_near" if "near" in variants else base


def split_count(arm, splits):
    # Four requests x four KV heads per slice x 26 splits = 416 workgroups.
    if "+balanced" in arm:
        require(splits == 128 and "+near" in arm, "Expected adjacent C4 grid")
        return 26
    return splits * (2 if "+split" in arm else 1)


def matched_arms(study, four):
    """Match the physical grid across orientations before changing it again."""
    grid = "+near" if four else "+split"
    if study == "mfma":
        return ["control", "kq16_fma" + grid + "+suffix", "kq32_fma" + grid + "+suffix"]
    require(study == "schedule", "Unknown comparison")
    variants = [grid, grid + "+suffix"]
    if four:
        variants.append(grid + "+balanced+suffix")
    return ["control", *(arm + v for v in variants for arm in ("q8", "kq16_fma"))]


class Run:
    """One reusable scratch slice. C4 writes through two views into full-width raw output."""

    def __init__(self, ns, data, width, splits):
        self.ns = ns
        self.q, self.bias, self.gate, self.sink, self.kv, self.table, self.cu, self.seq = data
        self.n, self.nt, self.h, self.splits = len(self.seq), len(self.q), width, splits
        self.tiles = (self.table.size(1) + 1) // 2
        t, h = self.nt, width
        require(self.tiles * t * h * 129 * 4 <= 2**30, "Scratch cap")

        def empty(*shape):
            return torch.empty(shape, device=self.q.device)

        self.parts = empty(self.tiles, t, h, 128)
        self.mass = empty(h, self.tiles, t)
        self.raw = empty(t, 24, 128)
        self.lse = empty(24, t)
        self.y = torch.empty_like(self.q)
        self.trace = self.operands = None

    def reset(self, arm="control"):
        obj = None
        if arm.endswith("+suffix"):
            from scripts.mini_reader_clear import clear

            obj = clear(self.parts, self.cu, self.seq)
        else:
            self.parts.zero_()
        self.mass.fill_(-torch.inf)
        return obj

    def read(self, arm, offset, capture=False):
        splits = split_count(arm, self.splits)
        arm = dispatch(arm)
        h, t = self.h, self.nt
        k = self.kv[:, offset:]
        heads = slice(3 * offset, 3 * offset + h)
        extra = ()
        if capture:
            require(h == 12 and self.tiles == 3, "Only reduced captures")
            self.trace = self.parts.new_full((3, t, h, len(STAGES), 128), torch.nan)
            self.operands = self.parts.new_full((t * h * 128 + self.n * 3 * 4 * 64 * 256,), torch.nan)
            extra = (self.trace, self.operands)
        name = ("_trace_" if capture else "_reader_") + arm
        grid = (splits, h // 3, self.n)
        if arm.endswith("_near"):
            grid = grid[::-1]
        return self.ns[name][grid](
            *extra,
            self.q[:, heads],
            k[:, :, :, :128],
            k[:, :, :, 128:],
            self.bias[:, heads],
            self.parts,
            self.mass,
            self.table,
            self.seq,
            self.cu,
            float(128**-0.5 * np.log2(np.e)),
            splits,
            t,
            3072,
            128,
            65536,
            256,
            8192,
            65536,
            256,
            8192,
            30720,
            1280,
            h * 128,
            128,
            self.tiles * t,
            self.table.size(1),
            GROUP=3,
            D=128,
            PAGE=32,
            E_PAD=1280,
            WINDOW=-1,
            DRAFT=False,
            SPLIT=True,
            BLOCK_Q=16 if arm == "control" else 8,
            BLOCK_H=4,
            BLOCK_N=64,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=True,
            **({} if arm == "control" else {"matrix_instr_nonkdim": 32 if arm.startswith("kq32") else 16}),
        )

    def merge(self, offset, raw):
        h, t = self.h, self.nt
        heads = slice(offset * 3, offset * 3 + h)
        gate, sink, y = (
            (self.lse[heads], self.lse, self.raw[:, heads]) if raw else (self.gate, self.sink, self.y)
        )
        return self.ns["_split_combine_kernel"][(t, h)](
            self.parts,
            self.mass,
            gate,
            sink,
            y,
            self.cu,
            self.n,
            self.tiles,
            t,
            self.tiles * t,
            gate.stride(0),
            3072 if raw else sink.stride(0),
            H=h,
            D=128,
            BLOCK_S=64,
            RAW=raw,
            GATED=not raw,
            num_warps=1,
            enable_fp_fusion=False,
        )

    def finish(self):
        self.ns["_gate_sink_kernel"][(self.nt, 6)](
            self.raw,
            self.gate,
            self.lse,
            self.sink,
            self.y,
            3072,
            self.gate.stride(0),
            1,
            self.nt,
            self.sink.stride(0),
            24,
            128,
            512,
            enable_fp_fusion=False,
        )
        self.y.masked_fill_((torch.arange(self.nt, device=self.y.device) >= self.cu[-1:])[:, None, None], 0)

    def invoke(self, arm):
        for offset in range(0, 8, self.h // 3):
            self.reset(arm)
            self.read(arm, offset)
            self.merge(offset, self.h == 12)
        if self.h == 12:
            self.finish()


def reduced(run, arm, offset, capture, out):
    run.reset()
    run.raw.fill_(torch.nan)
    run.lse.fill_(torch.nan)
    run.y.fill_(42)
    obj = run.read(arm, offset, capture)
    info = record(out, obj, ("_trace_" if capture else "_reader_") + arm) if out else {}
    run.merge(offset, True)
    # Gate separately for sliced output. Padding must be zeros.
    run.finish()
    heads = slice(3 * offset, 3 * offset + 12)
    live = int(run.cu[-1])
    require(torch.isnan(run.raw[live:]).all() and not run.y[live:].any(), "Padding")

    def host(x):
        return x.float().cpu().numpy().copy()

    result = {}
    if capture:
        for i, key in enumerate(STAGES):
            x = run.trace[:, :live, :, i]
            result[key] = host(x[..., 0] if key in ("peak", "sum") else x if key == "pv" else x[..., :64])
    result.update(
        partial=host(run.parts),
        mass=host(run.mass.permute(1, 2, 0)),
        merged=host(run.raw[:live, heads]),
        lse=host(run.lse[heads, :live].T),
        gated=host(run.y[:, heads]),
    )
    return info, result


def compare(a, b):
    return {k: d for k in a if (d := delta(a[k], b[k]))}


def verify_trace(replay, data, run, offset, stages):
    q, bias, _, _, kv, table, cu, seq = data
    live = int(cu[-1])
    ops = run.operands.cpu().numpy()
    width = run.nt * 12 * 128
    np.testing.assert_array_equal(
        ops[:width].reshape(-1, 12, 128)[:live], q[:live, 3 * offset : 3 * offset + 12]
    )
    loaded = ops[width:].reshape(len(seq), 3, 4, 64, 256)
    for r, size in enumerate(seq):
        start, end = cu[r : r + 2]
        if start == end:
            continue
        physical = kv[table[r], offset : offset + 4].transpose(1, 0, 2, 3).reshape(4, 192, 256).copy()
        physical[:, size:] = 0
        np.testing.assert_array_equal(loaded[r].transpose(1, 0, 2, 3).reshape(4, 192, 256), physical)
        for head in range(4):
            h = slice(head * 3, head * 3 + 3)

            def take(x):
                return x[:, start:end, h].reshape(3, (end - start) * 3, -1)

            score = take(stages["score"])
            replay.oracle(
                data,
                r,
                head + offset,
                dict(score=score, merged=stages["merged"][start:end, h].reshape(-1, 128)),
            )
            token = np.repeat(np.arange(start, end), 3)
            j = np.arange(192).reshape(3, 1, 64)
            valid = j <= (size - end + token)[None, :, None]
            np.testing.assert_array_equal(take(stages["valid"]), valid)
            group = np.tile(np.arange(3), (end - start)) + 3 * (head + offset)
            b = bias[token[:, None], group[:, None], j + 1280 - ((size + 127) // 128) * 128]
            np.testing.assert_array_equal(take(stages["bias"]), np.where(valid, b, 0))
            keys, values = np.split(physical[head].reshape(3, 64, 256).astype(float), 2, axis=-1)
            np.testing.assert_allclose(
                take(stages["dot"]), q[token, group] @ keys.transpose(0, 2, 1), rtol=1e-5, atol=2e-5
            )
            pv = take(stages["rounded"]) @ values
            np.testing.assert_allclose(take(stages["pv"]), pv, rtol=1e-5, atol=2e-5)
    score = stages["score"]
    peak = score.max(-1)
    np.testing.assert_array_equal(stages["peak"], peak)
    p = np.exp2(score - np.where(np.isfinite(peak), peak, 0)[..., None])
    np.testing.assert_allclose(stages["p"], p, rtol=2e-6, atol=0)
    np.testing.assert_array_equal(stages["rounded"], replay.bf(stages["p"]))
    z = stages["sum"]
    np.testing.assert_allclose(z, stages["p"].sum(-1, dtype=float), rtol=2e-6, atol=0)
    denom = np.where(z > 0, z, 1)
    np.testing.assert_array_equal(stages["partial"][:, :live], stages["pv"] / denom[..., None])
    np.testing.assert_allclose(stages["mass"][:, :live], peak + np.log2(denom), atol=2e-6, rtol=2e-6)
    require(
        not stages["partial"][:, live:].any() and np.isneginf(stages["mass"][:, live:]).all(),
        "Padded scratch",
    )
    return [
        int(np.count_nonzero(np.where(stages["valid"], pred, -np.inf) != score))
        for pred in rounding(stages["dot"], stages["bias"])
    ]


def small(ns, replay, arms, out):
    for case in replay.CASES:
        data = replay.inputs(*case)
        run = Run(
            ns,
            [
                torch.tensor(x, device="cuda", dtype=torch.bfloat16 if i < 5 else torch.int32)
                for i, x in enumerate(data)
            ],
            12,
            2,
        )
        original = int(data[5][0, 1])
        for offset in (0, 4):
            initial = {}
            for page in (original, len(data[4]) - 1, original):
                data[5][0, 1] = page
                run.table[0, 1] = page
                changed = page != original
                for arm in arms:
                    normal, plain = reduced(run, arm, offset, False, out)
                    if not changed and arm in initial:
                        require(not compare(initial[arm], plain), "Failed rollback")
                        continue
                    trace, result = reduced(run, arm, offset, True, out)
                    require(not compare(plain, result), "Instrumentation drift")
                    require(trace["layouts"] == normal["layouts"], "MFMA layout change")
                    errors = verify_trace(replay, data, run, offset, result)
                    if arm == "control":
                        ref = result
                    diff = compare(ref, result)
                    emit(
                        "reduced",
                        case=case,
                        offset=offset,
                        changed=changed,
                        arm=arm,
                        score_mismatches=errors,
                        diff=diff,
                    )
                    require(errors[int(arm == "kq16")] == 0, "Unexplained score")
                    if arm != "kq16":
                        require(not diff, "Unexplained drift")
                    else:
                        require(not {"dot", "valid", "bias"} & diff.keys(), "Changed operands")
                        _, opposite = reduced(run, "q8_fma", offset, False, out)
                        require(not compare(opposite, result), "Order swap failed")
                    if not changed:
                        initial[arm] = plain
                    else:
                        split = data[6][1]
                        for key in ("partial", "mass", "gated"):
                            axis = 0 if key == "gated" else 1
                            x, y = (np.moveaxis(d[key], axis, 0) for d in (initial[arm], plain))
                            require(
                                delta(x[:split], y[:split]) and not delta(x[split:], y[split:]),
                                "Stale page or leakage",
                            )
    emit("small_pass")


def fixture(case, shared):
    """Match the archived gate's full strides even on short prompts."""
    n = len(case)
    t = n * 8
    lengths = [p + m for p, m in case]
    pages = (max(lengths) + 31) // 32
    torch.cuda.manual_seed(1219)

    def bf(*shape):
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_(std=0.5)

    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    table = torch.full((n, 8217), -1, device="cuda", dtype=torch.int32)
    table[:, :pages] = torch.randperm(n * pages, dtype=torch.int32, device="cuda").view(n, pages)
    if shared:
        table[:, :8192] = table[0, :8192].clone()
    kv = bf(n * pages + 1, 8, 32, 256)
    for row, size in zip(table, lengths, strict=True):
        if size % 32:
            kv[row[size // 32], :, size % 32 :] = torch.nan
        row[(size + 31) // 32 :] = -1
    cu = list(accumulate((m for _, m in case), initial=0))
    q, bias = bf(t, 24, 128), bf(t + 128, 24, 1280)
    _, _, gate, sink = bf(t, 6552).split([3072, 384, 3072, 24], dim=1)
    for x in (q, bias, gate, sink):
        x[cu[-1] :] = torch.nan
    return q, bias, gate, sink, kv, table, ids(cu), ids(lengths)


def capture(call):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        call()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def graph_checks(run, arm, case):
    """Graph replay must observe replacement, reject an obsolete result and restore all rows."""
    run.invoke(arm)
    expected = run.y.clone()
    graph = capture(lambda: run.invoke(arm))
    live = sum(m for _, m in case)
    require(torch.isfinite(expected).all() and not expected[live:].any() and expected[:live].any(), "Output")

    def replay():
        run.mass.fill_(torch.nan)
        run.parts.fill_(torch.nan)
        run.y.fill_(torch.nan)
        graph.replay()
        return run.y.view(torch.int16)

    frozen = expected.view(torch.int16)
    require(torch.equal(frozen, replay()), "Eager/graph mismatch")
    original = int(run.table[0, 1])
    first = case[0][1]
    # Two distinct injected faults. Aliasing page zero models a wrong table.
    # After replacing page one the original frozen result models stale replay.
    for replacement in (int(run.table[0, 0]), len(run.kv) - 1):
        run.table[0, 1] = replacement
        y = replay()
        require(
            torch.isfinite(run.y).all()
            and not torch.equal(y[:first], frozen[:first])
            and torch.equal(y[first:], frozen[first:]),
            "Missed page change or leaked across owners",
        )
        actual = y.clone()
        run.invoke(arm)
        require(torch.equal(actual, run.y.view(torch.int16)), "Stale replay")
    run.table[0, 1] = original
    if "+" in arm:
        # Keep the buffers and graph, shrink to one query and leave all other lanes empty.
        # The previous full batch would hide stale slots unless we inspect scratch.
        cu, seq = run.cu.clone(), run.seq.clone()
        run.cu[1:].fill_(1)
        run.seq.fill_(1)
        run.seq[0] = 65
        shrunk = replay().clone()
        require(
            not shrunk[1:].any()
            and not run.parts[2:].any()
            and not run.parts[:2, 1:].any()
            and torch.isneginf(run.mass[:, 2:]).all()
            and torch.isneginf(run.mass[:, :2, 1:]).all(),
            "Stale scratch after shrink",
        )
        run.invoke("control")
        require(torch.equal(run.y.view(torch.int16), shrunk), "Shrunk replay drift")
        run.cu.copy_(cu)
        run.seq.copy_(seq)
    require(torch.equal(frozen, replay()), "Rollback")
    return graph, expected


def check_case(ns, out, name, case, arms):
    torch.cuda.reset_peak_memory_stats()
    split = len(case) == 4
    run = Run(ns, fixture(case, name == "shared4"), 12 if split else 24, 128 if split else 26 // len(case))
    positions = [past + i for past, m in case for i in range(m)]
    positions += [-1] * (run.nt - len(positions))
    limit = torch.tensor(positions, device="cuda") // 64
    active = torch.arange(run.tiles, device="cuda")[:, None] <= limit
    # Compare one head slice at a time. Only the final bias extent can differ under the FMA hypothesis.
    tail = max(0, (min(p + m for p, m in case) - 1280) // 64)
    for offset in (0, 4) if split else (0,):
        for arm in arms:
            run.parts.fill_(torch.nan)
            clear_obj = run.reset(arm)
            if clear_obj is not None:
                record(out, clear_obj, "_clear_suffix")
            info = record(out, run.read(arm, offset), "_reader_" + dispatch(arm))
            record(out, run.merge(offset, True), "_split_combine_kernel")
            if not split:
                record(out, run.merge(offset, False), "_split_combine_kernel")
            require(
                not (
                    info["vgpr_spill_count"]
                    or info["private_segment_fixed_size"]
                    or (arm != "control" and info["sgpr_spill_count"])
                ),
                "Spill",
            )
            require(
                torch.equal(torch.isfinite(run.mass), active.expand_as(run.mass))
                and torch.equal(torch.isneginf(run.mass), (~active).expand_as(run.mass)),
                "Mass mask",
            )
            require(
                torch.isfinite(run.parts).all() and not run.parts[~active].any(), "Poison or stale partial"
            )
            h = slice(offset * 3, offset * 3 + run.h)
            live = sum(m for _, m in case)
            values = dict(
                partial=run.parts,
                mass=run.mass.permute(1, 2, 0),
                merged=run.raw[:live, h],
                lse=run.lse[h, :live].T,
            )
            if arm == "control":
                ref = {k: v.clone() for k, v in values.items()}
            diff = {}
            for key, x in values.items():
                a = ref[key]
                if not torch.equal(a.view(torch.int32), x.view(torch.int32)):
                    begin = tail if key in ("partial", "mass") else 0
                    require(
                        torch.equal(a[:begin].view(torch.int32), x[:begin].view(torch.int32)),
                        "Drift outside bias extent",
                    )
                    diff[key] = dict(start=begin, **delta(a[begin:].cpu().numpy(), x[begin:].cpu().numpy()))
            emit("slice", case=name, arm=arm, offset=offset, code=info["sha256"], diff=diff)
            require(not diff or arm == "kq16", "Unexplained drift")
            if arm == "kq16":
                # Reverse intervention on the other orientation. Match every partial, not just the tail.
                expected_parts = run.parts.clone()
                expected_mass = run.mass.clone()
                run.reset()
                record(out, run.read("q8_fma", offset), "_reader_q8_fma")
                require(
                    torch.equal(expected_parts.view(torch.int32), run.parts.view(torch.int32))
                    and torch.equal(expected_mass.view(torch.int32), run.mass.view(torch.int32)),
                    "Order swap failed",
                )
                del expected_parts, expected_mass
        del ref
    graphs, expected = {}, {}
    for arm in arms:
        graphs[arm], expected[arm] = graph_checks(run, arm, case)
        diff = delta(expected["control"].float().cpu().numpy(), expected[arm].float().cpu().numpy())
        emit(
            "replay",
            case=name,
            arm=arm,
            diff=diff,
            digest=hashlib.sha256(expected[arm].view(torch.int16).cpu().numpy().tobytes()).hexdigest(),
        )
        require(not diff or arm == "kq16", "Unexplained gate")
    run.invoke("control")
    require(
        torch.equal(run.y.view(torch.int16), expected["control"].view(torch.int16)), "Reference restoration"
    )
    emit(
        "checked",
        case=name,
        splits={a: split_count(a, run.splits) for a in arms},
        heads=run.h,
        peak=torch.cuda.max_memory_allocated(),
        scratch=run.nt * run.h * 129 * 4 * run.tiles,
    )
    return run, graphs, expected


def elapsed(graph):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / REPLAYS
    require(np.isfinite(ms) and ms > 0, "Invalid device time")
    return ms


def measure(name, run, total, expected):
    """Time the exact graphs that passed the page replacement and rollback tests."""
    torch.cuda.reset_peak_memory_stats()
    offsets = range(0, 8, run.h // 3)

    def readers(arm):
        for offset in offsets:
            run.read(arm, offset)

    # A single scalar fill graph bounds timer and replay overhead. Do not subtract it.
    marker = run.y.new_empty(1)
    ping = capture(lambda: marker.zero_())
    emit("launch", case=name, ms=[elapsed(ping) for _ in range(PAIRS)])
    # The merger is common. Feed it the corresponding control partials,
    # one slice at a time, keeping the 1 GiB working scratch bound.
    for offset in offsets:
        run.reset()
        run.read("control", offset)
        graph = capture(lambda: run.merge(offset, run.h == 12))
        emit("merge", case=name, offset=offset, ms=[elapsed(graph) for _ in range(PAIRS)])
    if run.h == 12:
        graph = capture(run.finish)
        emit("gate", case=name, ms=[elapsed(graph) for _ in range(PAIRS)])
    require(
        torch.equal(run.y.view(torch.int16), next(iter(expected.values())).view(torch.int16)),
        "Isolated merge",
    )

    reader = {arm: capture(lambda arm=arm: readers(arm)) for arm in total}
    for phase, graphs in (("reader", reader), ("total", total)):
        for graph in graphs.values():
            elapsed(graph)
        for a, b in combinations(graphs, 2):
            pairs = []
            for i in range(PAIRS):
                order = (a, b) if i % 2 == 0 else (b, a)
                pairs.append({k: elapsed(graphs[k]) for k in order})
            emit("timing", case=name, phase=phase, a=a, b=b, pairs=pairs, ratios=[p[b] / p[a] for p in pairs])
    for arm in reversed(total):
        total[arm].replay()
        require(torch.equal(run.y.view(torch.int16), expected[arm].view(torch.int16)), "Timed replay")
    run.invoke("control")
    require(
        torch.equal(run.y.view(torch.int16), next(iter(expected.values())).view(torch.int16)),
        "Post-timing rollback",
    )
    emit(
        "memory", case=name, peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=("small", "check", "diagnostic"), default="small")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matched", choices=("schedule", "mfma"), help="Compare exact arms on matched grids")
    mode.add_argument(
        "--schedule", choices=("q8", "kq16_fma"), help="Compare exact scheduling variants against this reader"
    )
    mode.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    require(args.arms[0] == "control" and len(set(args.arms)) == len(args.arms), "Control first")
    require("kq16" not in args.arms or "kq16_fma" in args.arms, "Require intervention")
    if args.schedule:
        args.arms = ["control", args.schedule]
    if args.matched:
        args.arms = (
            ["control", "q8", "kq16_fma"]
            if args.matched == "schedule"
            else ["control", "kq16_fma", "kq32_fma"]
        )
    identity()
    build, replay, kernels = load(args.inputs)
    adjacent = args.arms[1:] if args.schedule or args.matched else ()
    ns = compile_lab(build, kernels, args.arms, adjacent)
    args.out.mkdir()
    with torch.cuda.stream(torch.cuda.Stream()):
        small(ns, replay, args.arms, args.out)
        if args.stage != "small":
            cases = {**CHECKS, "private4": CHECKS["burst"] * 2, "shared4": CHECKS["burst"] * 2}

            def checked(name):
                arms = matched_arms(args.matched, len(cases[name]) == 4) if args.matched else list(args.arms)
                if args.schedule:
                    arms.append(args.schedule + "+suffix")
                    if len(cases[name]) < 4:
                        arms.append(args.schedule + "+split")
                    else:
                        arms.append(args.schedule + "+near")
                run, graphs, expected = check_case(ns, args.out, name, cases[name], arms)
                if args.schedule:
                    del graphs["control"], expected["control"]
                return run, graphs, expected

            for name in cases:
                checked(name)
            if args.stage == "diagnostic":
                for name in cases if args.schedule else ("solo", "burst", "private4", "shared4"):
                    measure(name, *checked(name))
    torch.cuda.synchronize()
    emit("complete", stage=args.stage)


if __name__ == "__main__":
    main()
