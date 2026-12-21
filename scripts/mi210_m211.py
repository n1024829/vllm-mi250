"""Isolated M2.11 synthetic screen. No controller, checkpoint or network dependencies."""

import argparse
import hashlib
import json
import math
import os
import signal
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

M28 = "9bffd7073a09b2d53e704193f1ddf0b7b280866d3659422ed7acf72007af6a2c"
SHA = "401ac0a2a4a06247f7868540f20e1884d08f95918e177d8650301261f5ee0e30"
FLAGS = {"conv_silu": "VLLM_CDNA2_NANO_CONV_SILU", "gated_rms": "VLLM_CDNA2_NANO_GATED_RMS"}
ROWS = (512, 504, 1)
BUDGET = 255
RESERVE = 440


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def admit(session, remaining):
    require(740 <= remaining <= 7200, "Skip M2.11 outside the available time")
    require(isinstance(session, dict), "Malformed M2.8 session")
    require(
        session["campaign"] == "qualify-combined"
        and session["status"] == "complete"
        and session["active"] is None
        and session["production_enabled"] is False
        and session["attempted_order"] == session["order"] == ["nano"],
        "M2.8 did not finish cleanly",
    )
    nano = session["nano"]
    require(isinstance(nano, dict), "Malformed M2.8 result")
    require(
        nano["manifest"] == M28
        and nano["status"] == "complete"
        and nano["campaign"] == "qualify-combined"
        and nano["target_checks"] == "passed"
        and nano["boundary_stats"],
        "Missing frozen M2.8 qualification",
    )


def check_deadline(start, stop):
    require(time.monotonic() - start < BUDGET and time.time() < stop - RESERVE, "Deadline")


def unpack(folder):
    (wheel,) = Path(__file__).resolve().parent.glob("*.whl")
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == SHA, "Wrong wheel")
    require("vllm_cdna2" not in sys.modules, "Inherited plugin")
    with zipfile.ZipFile(wheel) as package:
        package.extractall(folder)
    sys.path.insert(0, str(folder))


def gate_probe(G, Table, Y):
    pos = tl.program_id(0) * 64 + tl.arange(0, 64)
    tl.store(Y + pos, fusion._gate(G, Table, pos))


def load():
    global torch, tl, fusion, candidate, ordered_fp32, vector_silu
    import torch
    import triton
    import triton.language as tl

    from vllm_cdna2.models.mistral5_nano import candidate, ordered_fp32
    from vllm_cdna2.models.mistral5_nano import ordered_fusion as fusion
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_silu

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    require(torch.backends.cpu.get_cpu_capability() == "AVX2", "Expected AVX2 oracle")
    return triton.jit(gate_probe)


def fixtures():
    gen = torch.Generator().manual_seed(211)

    def bf(*shape):
        return torch.randn(*shape, generator=gen).bfloat16()

    stream = bf(3 + sum(ROWS), 16896)
    taps = bf(16896, 4)
    taps[0] = 1
    taps[1:5] = torch.tensor([0, 0, 0, 1])
    stream[:4, 0] = torch.tensor([2.0**26, 1.0, -(2.0**26), 1.0])
    stream[3, 1:5] = torch.tensor([-105, -80, 80, 105])
    weight = bf(24, 64)
    start = 3
    for rows in ROWS:
        x = bf(rows, 24, 64)
        x[0, 0] = 0
        logits = bf(rows, 1536)
        logits[0, :4] = torch.tensor([-0.0, 0.0, -8.0, 8.0])
        yield "conv_silu", rows, (stream[start - 3 : start], stream[start : start + rows], taps)
        yield "gated_rms", rows, (x, logits, weight)
        start += rows


def oracle(stage, data, check):
    if stage == "conv_silu":
        past, raw, taps = data
        h = torch.cat((past, raw))
        pieces = []
        for i in range(0, len(raw), 32):
            check()
            a, b, c, d = (h[i : i + 35].unfold(0, 4, 1).float() * taps.float()).unbind(-1)
            pieces.append(vector_silu(a + b + c + d).bfloat16())
        return torch.cat(pieces), h[1:]
    x, logits, weight = data
    grid = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).float()
    gate = torch.nn.functional.silu(grid)[logits.view(torch.int16).int() & 65535]
    gated = x.float() * gate.view_as(x)
    total = ordered_fp32.rms_sum(gated)
    root = (total / 64 + 1e-5).double().sqrt().float()
    scale = root.double().reciprocal().float()
    return (gated * scale[..., None] * weight.float()).bfloat16(), gate


def select(tables, stage, enabled):
    require(stage in FLAGS and enabled in (0, 1), "Bad switch")
    for name in FLAGS.values():
        os.environ[name] = "0"
    os.environ[FLAGS[stage]] = str(enabled)
    tables.fuse_conv, tables.fuse_rms = (candidate.fusion_enabled(name) for name in FLAGS.values())
    actual = (tables.fuse_conv, tables.fuse_rms)
    require(actual == tuple(bool(enabled) and stage == key for key in FLAGS), "Switch isolation")
    return tables._mix if stage == "conv_silu" else tables._readout


def counts(tables):
    return tables.conv_count, tables.rms_count


def dispatch(tables, before, stage, n):
    delta = tuple(a - b for a, b in zip(counts(tables), before, strict=True))
    require(delta == tuple(n if stage == key else 0 for key in FLAGS), "Wrong dispatch")
    return delta


def exact(actual, expected, label):
    require(actual.dtype == expected.dtype and actual.shape == expected.shape, label + " shape or dtype")
    words = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
    require(torch.isfinite(expected).all(), label + " nonfinite oracle")
    require(torch.equal(actual.cpu().view(words), expected.view(words)), label + " word mismatch")


def parity(tables, probe, stage, data, expected, check):
    evidence = []
    for enabled in (0, 1, 0):
        check()
        fn = select(tables, stage, enabled)
        before = counts(tables)
        result = fn(*data)
        if stage == "conv_silu":
            actual, history = result
            exact(actual, expected[0], "activation")
            exact(history, expected[1], "projected history")
            exact(history[-3:], expected[1][-3:], "retained rows")
        else:
            logits = data[1]
            if enabled:
                gate = torch.empty_like(logits, dtype=torch.float32)
                probe[(logits.numel() // 64,)](logits.view(torch.uint16), tables.gate, gate, **fusion.OPTS)
            else:
                gate = tables.gate[logits.view(torch.int16).int() & 65535]
            exact(gate, expected[1], "FP32 gate")
            exact(result, expected[0], "normalised output")
        evidence.append(dispatch(tables, before, stage, enabled))
    return evidence


def timings(tables, stage, rows, data, check):
    for order in ("01", "10"):
        for flag in order:
            check()
            enabled = int(flag)
            fn = select(tables, stage, enabled)
            before = counts(tables)
            for _ in range(3):
                check()
                fn(*data)
            torch.cuda.synchronize()
            trials = []
            for _ in range(9):
                check()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                fn(*data)
                end.record()
                end.synchronize()
                trials.append(begin.elapsed_time(end))
            delta = dispatch(tables, before, stage, enabled * 12)
            require(all(math.isfinite(t) and t > 0 for t in trials), "Invalid timed sample")
            emit(
                stage=stage,
                rows=rows,
                order=order,
                enabled=enabled,
                dispatches=delta,
                samples_ms=trials,
                median_ms=statistics.median(trials),
                range_ms=[min(trials), max(trials)],
            )
            select(tables, stage, 0)


def run(check, *, manifest=M28):
    probe = load()
    check()
    require(torch.version.hip and torch.cuda.device_count() == 1, "Expected one ROCm device")
    gpu = torch.cuda.get_device_properties(0)
    require("MI210" in gpu.name and gpu.gcnArchName.split(":")[0] == "gfx90a", "Expected gfx90a MI210")
    emit(wheel=SHA, gpu=gpu.name, arch=gpu.gcnArchName, torch=torch.__version__, manifest=manifest)
    os.environ["VLLM_CDNA2_NANO_4K"] = "1"
    try:
        tables = candidate.Tables({"device": torch.empty(0, device="cuda")}, convolution="vector")
        cases = []
        for stage, rows, host in fixtures():
            check()
            expected = oracle(stage, host, check)
            data = tuple(t.to("cuda") for t in host)
            evidence = parity(tables, probe, stage, data, expected, check)
            emit(stage=stage, rows=rows, parity="passed", dispatches=evidence)
            cases.append((stage, rows, data, expected))
        for stage, rows, data, _ in cases:
            timings(tables, stage, rows, data, check)
        for stage, rows, data, expected in cases:
            check()
            fn = select(tables, stage, 0)
            before = counts(tables)
            result = fn(*data)
            if stage == "conv_silu":
                exact(result[1], expected[1], "rollback history")
                result = result[0]
            exact(result, expected[0], "rollback output")
            emit(stage=stage, rows=rows, rollback="passed", dispatches=dispatch(tables, before, stage, 0))
        torch.cuda.synchronize()
        check()
    finally:
        for name in (*FLAGS.values(), "VLLM_CDNA2_NANO_4K"):
            os.environ[name] = "0"


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("session", type=Path)
    parser.add_argument("stop_epoch", type=int)
    parser.add_argument("--approved-m211", required=True, action="store_true")
    args = parser.parse_args()
    session = json.loads(args.session.read_bytes())
    remaining = args.stop_epoch - time.time()
    admit(session, remaining)
    require(session.get("stop_epoch", args.stop_epoch) == args.stop_epoch, "Cutoff mismatch")
    check_deadline(start, args.stop_epoch)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, BUDGET - (time.monotonic() - start)))
    require(not any(k.startswith("VLLM_CDNA2_NANO") for k in os.environ), "Inherited Nano flags")
    require(os.getenv("TRITON_INTERPRET", "0") == "0", "Interpreter active")
    os.environ.update(
        ATEN_CPU_CAPABILITY="avx2",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="2",
        TRITON_BUILD_NUM_THREADS="2",
    )

    def check():
        check_deadline(start, args.stop_epoch)

    emit(admitted=True, stop_epoch=args.stop_epoch, remaining_s=remaining, internal_cap_s=BUDGET)
    with tempfile.TemporaryDirectory() as folder:
        unpack(folder)
        check()
        run(check)
    check()
    emit(status="complete", scope="synthetic M2.11 only", elapsed_s=time.monotonic() - start)


if __name__ == "__main__":
    main()
