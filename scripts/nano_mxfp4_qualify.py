"""M2.49/M2.59 synthetic Nano MXFP4 component qualification and offline review.

No model checklist or serving path is needed. ``run`` executes only on one
allocated MI210 gfx90a die; ``review`` is offline and fails closed.
"""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

STREAM = "VLLM_CDNA2_NANO_MXFP4_STREAM"
GROUP = "VLLM_CDNA2_NANO_MXFP4_GROUP"
FLAGS = (STREAM, GROUP)
ROWS = (1, 2, 3, 4, 17, 32, 504, 512)
PATTERNS = ("recorded", "skewed", "disjoint")
PREFILL_ROWS = (8, 17, 32, 64, 128, 256, 512)
WARM, TRIALS = 2, 5
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def emit(handle, **data):
    line = json.dumps(data, allow_nan=False)
    print(line, flush=True)
    if handle is not None:
        handle.write(line)
        handle.write("\n")
        handle.flush()


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def summary(values):
    require(
        isinstance(values, list) and len(values) == TRIALS and all(positive(v) for v in values),
        "Invalid timing samples",
    )
    return dict(
        samples_ms=values,
        median_ms=statistics.median(values),
        range_ms=[min(values), max(values)],
    )


def route_ids(torch, rows, pattern):
    ten = torch.arange(10, dtype=torch.int32)
    if pattern == "recorded":
        return torch.stack([ten.roll(i) for i in range(rows)])
    if pattern == "skewed":
        return torch.stack([torch.cat((ten[:5], 5 + (ten[5:] + 5 * i) % 165)) for i in range(rows)])
    if pattern == "disjoint":
        return torch.arange(rows * 10, dtype=torch.int32).reshape(rows, 10) * 17 % 170
    raise ValueError(f"Unknown route pattern: {pattern}")


def route_summary(torch, ids):
    owners = ids.flatten().sort().values
    counts = torch.bincount(owners.to(torch.int64), minlength=170)
    return dict(
        slots=int(ids.numel()),
        distinct=int((counts > 0).sum()),
        max_run=int(counts.max()),
        repeated_pairs=int((owners[::2] == owners[1::2]).sum()) if len(owners) % 2 == 0 else 0,
    )


def banks(torch, device, latent=768, hidden=4096):
    from vllm_cdna2.models.mistral5.mistral5_fast import activation_table

    generator = torch.Generator(device=device).manual_seed(212)

    def matrix(n, k):
        raw = torch.empty((512, n, k // 2), dtype=torch.uint8, device=device)
        scales = torch.empty((512, n, k // 32), dtype=torch.uint8, device=device)
        raw[:170].random_(0, 256, generator=generator)
        scales[:170].random_(118, 125, generator=generator)
        return raw, scales

    return matrix(hidden, latent), matrix(latent, hidden), activation_table(routed=True).to(device)


def fixture_tensors(torch, rows, k, device):
    """Generate deterministic CPU fixture tensors before moving them to the device."""
    gen = torch.Generator().manual_seed(212 + rows)
    x = torch.randn(rows, k, generator=gen).bfloat16().to(device)
    gains = torch.rand(rows, 10, generator=gen)
    gains[::2, 3] = 0
    gains = (3.16 * gains / gains.sum(1, keepdim=True)).to(device)
    return x, gains


def fixture(torch, bank, rows, pattern):
    up, down, table = bank
    device = table.device
    n, k = up[0].size(1), down[0].size(1)
    ids = route_ids(torch, rows, pattern)
    require(ids.min() >= 0 and ids.max() < 170, "Uninitialised expert")
    x, gains = fixture_tensors(torch, rows, k, device)
    scratch = (
        torch.empty_like(x),
        x.new_empty((10 * rows, n)),
        x.new_empty((10 * rows, n)),
        x.new_empty((10 * rows, k)),
    )
    return SimpleNamespace(
        rows=rows,
        pattern=pattern,
        matches=route_summary(torch, ids),
        ids=ids.to(device),
        gains=gains,
        x=x,
        bank=bank,
        scratch=scratch,
        out=torch.empty_like(x),
    )


def configure(torch, stream, groups):
    from vllm_cdna2.models.mistral5_nano.candidate import (
        Ordered,
        mxfp4_layout,
        mxfp4_options,
    )
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    os.environ[STREAM] = "1" if stream else "0"
    os.environ[GROUP] = "1" if groups else "0"
    require(mxfp4_options() == (stream, groups), "Wrong MXFP4 switches")
    require(
        mxfp4_layout((0, 0), None, 16, False, fusion=(False, False)) == (stream, groups),
        "Default layout was rejected",
    )
    target = object.__new__(Ordered)
    target.expert_reuse = False
    target.expert_dispatch = Counter()
    target.petit_dispatch = Counter()
    if stream or groups:
        target.expert_stream = stream
        target.expert_groups = groups
    target.project = projector(
        experts=True,
        panels=True,
        four=True,
        max_rows=512,
        expert_dispatch=target.expert_dispatch,
        stream=stream,
        groups=groups,
    )
    return target


def execute(target, data):
    from vllm_cdna2.models.mistral5.mistral5_launch import expert_block

    routes = target.expert_routes(data.ids)
    expert_block(
        data.x,
        data.ids,
        data.gains,
        *data.bank,
        data.scratch,
        data.out,
        routing=routes,
        projector=target.project,
    )


def snapshot_outputs(torch, data):
    outputs = (*data.scratch, data.out)
    require(
        all(bool(torch.isfinite(t).all()) and bool(t.any()) for t in outputs),
        "Non-finite or empty expert output",
    )
    return [t.clone() for t in outputs]


def words_equal(torch, left, right):
    return all(
        torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(left, right, strict=True)
    )


def check_inputs(torch, data, ids, gains, x):
    require(torch.equal(data.ids, ids), "Route IDs mutated")
    require(torch.equal(data.gains, gains), "Gains mutated")
    require(torch.equal(data.x, x), "Activation mutated")


def expected_dispatch(rows, stream, groups, count=1):
    if stream and rows == 1:
        return {"stream": 2 * count}
    if groups and rows > 1:
        return {"sort": count, "groups": 2 * count}
    return {"tile16": 2 * count}


def run_once(torch, data, *, stream=False, groups=False, expect=None):
    target = configure(torch, stream, groups)
    for tensor in (*data.scratch, data.out):
        tensor.fill_(float("nan"))
    execute(target, data)
    if expect is not None:
        require(target.expert_dispatch == expect, f"Unexpected dispatch {target.expert_dispatch} != {expect}")
    return snapshot_outputs(torch, data), dict(target.expert_dispatch)


def parity_outputs(torch, data, *, stream=False, groups=False):
    original = outputs = None
    dispatch = []
    for enabled in (False, True, False):
        if original is None:
            original = (data.ids.clone(), data.gains.clone(), data.x.clone())
        expect = expected_dispatch(data.rows, stream, groups) if enabled else {"tile16": 2}
        outputs, counts = run_once(
            torch, data, stream=enabled and stream, groups=enabled and groups, expect=expect
        )
        check_inputs(torch, data, *original)
        if not dispatch:
            reference = outputs
        else:
            require(words_equal(torch, reference, outputs), "Ordered parity or rollback failed")
        dispatch.append(counts)
    return reference, dispatch


def changed_restored(torch, data, reference, *, stream=False, groups=False):
    ids, gains, x = data.ids.clone(), data.gains.clone(), data.x.clone()
    before = data.ids.clone()
    rotated = torch.roll(before, 1, dims=1)
    require(not torch.equal(rotated, before), "Changed route fixture did not change")
    dispatch = {}
    data.ids.copy_(rotated)
    changed_off, dispatch["changed_off"] = run_once(torch, data, expect={"tile16": 2})
    check_inputs(torch, data, rotated, gains, x)
    changed_on, dispatch["changed_on"] = run_once(
        torch,
        data,
        stream=stream,
        groups=groups,
        expect=expected_dispatch(data.rows, stream, groups),
    )
    check_inputs(torch, data, rotated, gains, x)
    require(words_equal(torch, changed_off, changed_on), "Changed route parity failed")
    require(not words_equal(torch, reference, changed_off), "Changed routes did not change output")
    data.ids.copy_(before)
    restored_off, dispatch["restored_off"] = run_once(torch, data, expect={"tile16": 2})
    check_inputs(torch, data, ids, gains, x)
    restored_on, dispatch["restored_on"] = run_once(
        torch,
        data,
        stream=stream,
        groups=groups,
        expect=expected_dispatch(data.rows, stream, groups),
    )
    check_inputs(torch, data, ids, gains, x)
    require(words_equal(torch, restored_off, restored_on), "Restored route parity failed")
    require(words_equal(torch, reference, restored_off), "Route restore failed")
    return dict(
        changed_differs=True,
        changed_exact=True,
        restored_equal=True,
        nonmutation=True,
        dispatch=dispatch,
    )


def timed_arm(torch, data, *, stream, groups, order):
    ids, gains, x = data.ids.clone(), data.gains.clone(), data.x.clone()
    samples = {}
    dispatch = {}
    for flag in order:
        enabled = flag == "1"
        arm = "on" if enabled else "off"
        target = configure(torch, enabled and stream, enabled and groups)
        for _ in range(WARM):
            execute(target, data)
        torch.cuda.synchronize()
        times = []
        for _ in range(TRIALS):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            execute(target, data)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        require(all(positive(t) for t in times), "Bad event time")
        expect = (
            expected_dispatch(data.rows, stream, groups, WARM + TRIALS)
            if enabled
            else {"tile16": 2 * (WARM + TRIALS)}
        )
        require(target.expert_dispatch == expect, f"Unexpected timed dispatch {target.expert_dispatch}")
        check_inputs(torch, data, ids, gains, x)
        samples[arm] = times
        dispatch[arm] = dict(target.expert_dispatch)
    return samples, dispatch


def decode_coverage(torch, raw, scales):
    """Count distinct E2M1 nibble values and E8M0 scale codes without uint8 GPU bitwise ops."""
    raw_i32 = raw.to(torch.int32)
    codes = torch.stack((raw_i32 & 15, raw_i32 >> 4), dim=-1)
    return int(torch.unique(codes).numel()), int(torch.unique(scales.to(torch.int32)).numel())


def subnormal_word_count(torch, decoded):
    """Count BF16 subnormal words using int32 bit operations supported on CUDA."""
    words = decoded.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    mask = torch.logical_and((words & 0x7F80) == 0, (words & 0x007F) != 0)
    return int(mask.to(torch.int32).sum())


def decode_checks(torch, bank, device):
    from vllm_cdna2.models.mistral5 import mistral5_fast as fast
    from vllm_cdna2.models.mistral5_nano import mxfp4_probe

    # All 256 raw bytes (all E2M1 nibble pairs), all 256 E8M0 codes, subnormals and NaN.
    k = 512
    raw = torch.empty((256, k // 2), dtype=torch.uint8)
    codes = torch.arange(256, dtype=torch.int32)
    for row in range(256):
        raw[row] = torch.roll(codes.to(torch.uint8), row)
    scales = torch.empty((256, k // 32), dtype=torch.uint8)
    for row in range(256):
        for group in range(k // 32):
            scales[row, group] = (row + group * 17) % 256
    codes_checked, scale_codes_checked = decode_coverage(torch, raw, scales)
    raw_cpu, scales_cpu = raw, scales
    raw, scales = raw.to(device), scales.to(device)
    out32 = mxfp4_probe.decode_words(raw, scales, 32)
    out128 = mxfp4_probe.decode_words(raw, scales, 128)
    mismatch = int((out128.view(torch.int16) != out32.view(torch.int16)).to(torch.int32).sum())
    require(mismatch == 0, "BK=128 decode differs from four BK=32 decodes")
    safe = torch.where(scales_cpu == 255, torch.tensor(127, dtype=torch.uint8), scales_cpu)
    oracle = fast._decode_pairs(raw_cpu, safe).to(device)
    non255 = (scales_cpu != 255).repeat_interleave(32, dim=1).to(device)
    is_255 = (scales_cpu == 255).repeat_interleave(32, dim=1).to(device)
    cpu_mismatch = int(
        (out128[non255].view(torch.int16) != oracle[non255].view(torch.int16)).to(torch.int32).sum()
    )
    require(cpu_mismatch == 0, "Decode differs from CPU oracle")
    require(bool(out128[is_255].isnan().all()), "Scale code 255 did not decode to NaN")
    subnormal_words = subnormal_word_count(torch, out128)
    require(subnormal_words > 0, "No subnormal decoded words")
    # A tail K with five 32-value groups exercises the non-128 tail path.
    tail_raw_cpu = torch.arange(80, dtype=torch.uint8).reshape(1, 80).expand(16, 80).contiguous()
    tail_scales_cpu = (
        torch.tensor([0, 1, 2, 127, 254], dtype=torch.uint8).reshape(1, 5).expand(16, 5).contiguous()
    )
    tail_raw = tail_raw_cpu.to(device)
    tail_scales = tail_scales_cpu.to(device)
    tail_out = mxfp4_probe.decode_words(tail_raw, tail_scales, 32)
    tail_oracle = fast._decode_pairs(tail_raw_cpu, tail_scales_cpu).to(device)
    require(
        torch.equal(tail_out.view(torch.int16), tail_oracle.view(torch.int16)),
        "Tail decode mismatch",
    )

    def full_shape(name, raw_bank, scale_bank, shape):
        raw_slice = raw_bank[0].contiguous()
        scale_slice = scale_bank[0].contiguous()
        a = mxfp4_probe.decode_words(raw_slice, scale_slice, 32)
        b = mxfp4_probe.decode_words(raw_slice, scale_slice, 128)
        mismatches = int((a.view(torch.int16) != b.view(torch.int16)).to(torch.int32).sum())
        require(mismatches == 0, f"{name} full-shape decode mismatch")
        require(list(shape) == [raw_slice.size(0), raw_slice.size(1) * 2], f"{name} shape mismatch")
        return mismatches

    up, down, _ = bank
    w1_mismatch = full_shape("w1", up[0], up[1], (4096, 768))
    w2_mismatch = full_shape("w2", down[0], down[1], (768, 4096))
    require(codes_checked == 16 and scale_codes_checked == 256, "Incomplete decode coverage")
    return dict(
        all_e2m1_codes=True,
        codes_checked=codes_checked,
        scale_codes_checked=scale_codes_checked,
        subnormal_scale_codes=[0, 1, 2],
        subnormal_words=subnormal_words,
        nan_code_255=True,
        tail_k=160,
        tail_words=int(tail_out.numel()),
        bk32_vs_bk128_mismatch_words=mismatch,
        cpu_mismatch_words=cpu_mismatch,
        w1_shape=[4096, 768],
        w2_shape=[768, 4096],
        w1_full_mismatch_words=w1_mismatch,
        w2_full_mismatch_words=w2_mismatch,
    )


def small_fallback(torch, device, table):
    generator = torch.Generator().manual_seed(367)
    raw = torch.randint(0, 256, (512, 32, 48), dtype=torch.uint8, generator=generator).to(device)
    scales = torch.randint(121, 128, (512, 32, 3), dtype=torch.uint8, generator=generator).to(device)
    down_raw = torch.randint(0, 256, (512, 96, 16), dtype=torch.uint8, generator=generator).to(device)
    down_scales = torch.randint(121, 128, (512, 96, 1), dtype=torch.uint8, generator=generator).to(device)
    bank = ((raw, scales), (down_raw, down_scales), table)
    ids = torch.arange(10, dtype=torch.int32, device=device)[None]
    x = torch.randn(1, 96, generator=torch.Generator().manual_seed(368)).bfloat16().to(device)
    gains = torch.full((1, 10), 0.316, dtype=torch.float32, device=device)
    scratch = (
        torch.empty_like(x),
        torch.empty((10, 32), dtype=torch.bfloat16, device=device),
        torch.empty((10, 32), dtype=torch.bfloat16, device=device),
        torch.empty((10, 96), dtype=torch.bfloat16, device=device),
    )
    data = SimpleNamespace(
        rows=1,
        pattern="tail",
        matches=route_summary(torch, ids.cpu()),
        ids=ids,
        gains=gains,
        x=x,
        bank=bank,
        scratch=scratch,
        out=torch.empty_like(x),
    )
    dispatch = parity_fallback(torch, data)
    return dict(k=96, rows=1, dispatch=dispatch, exact=True)


def parity_fallback(torch, data):
    ids, gains, x = data.ids.clone(), data.gains.clone(), data.x.clone()
    reference = None
    dispatch = []
    for enabled in (False, True, False):
        outputs, counts = run_once(
            torch,
            data,
            stream=enabled,
            groups=False,
            expect={"tile16": 2},
        )
        check_inputs(torch, data, ids, gains, x)
        dispatch.append(counts)
        if reference is None:
            reference = outputs
        else:
            require(words_equal(torch, reference, outputs), "Fallback parity failed")
    return dispatch


def diff_stats(torch, actual, expected):
    a = actual.contiguous().view(torch.int16)
    b = expected.contiguous().view(torch.int16)
    mismatch = a != b
    mismatch_i32 = mismatch.to(torch.int32)
    count = int(mismatch_i32.sum())
    first = int(mismatch_i32.flatten().nonzero()[0]) if count else None
    finite = torch.logical_and(torch.isfinite(actual), torch.isfinite(expected))
    delta = (actual.float() - expected.float()).abs()
    max_abs = float(torch.where(finite, delta, torch.zeros_like(delta)).max()) if bool(finite.any()) else None
    nonfinite = int(torch.logical_and(mismatch, torch.logical_not(finite)).to(torch.int32).sum())
    return dict(
        mismatch_words=count,
        total_words=int(actual.numel()),
        first_mismatch_index=first,
        max_abs_error=max_abs,
        nonfinite_mismatch=nonfinite,
    )


def grouped_prefill_diagnostic(torch, bank):
    from vllm_cdna2.models.mistral5 import mistral5 as m5
    from vllm_cdna2.models.mistral5.mistral5_launch import expert_block

    records = []
    for rows in PREFILL_ROWS:
        data = fixture(torch, bank, rows, "recorded")
        bm = 32 if rows >= 256 else 16
        slots, owners, end = m5.route_tiles(data.ids.flatten().tolist(), 512, bm)
        routing = (
            torch.tensor(slots, dtype=torch.int32, device=data.ids.device),
            torch.tensor(owners, dtype=torch.int32, device=data.ids.device),
            torch.tensor(end, dtype=torch.int32, device=data.ids.device),
        )
        n, k = data.bank[0][0].size(1), data.bank[1][0].size(1)
        ordered_scratch = (
            torch.empty_like(data.x),
            data.x.new_empty((rows * 10, n)),
            data.x.new_empty((rows * 10, n)),
            data.x.new_empty((rows * 10, k)),
        )
        common_scratch = (
            torch.empty_like(data.x),
            data.x.new_empty((rows * 10, n)),
            data.x.new_empty((rows * 10, n)),
            data.x.new_empty((rows * 10, k)),
        )
        ordered_out = torch.empty_like(data.x)
        common_out = torch.empty_like(data.x)
        ids, gains, x = data.ids.clone(), data.gains.clone(), data.x.clone()
        ordered = configure(torch, False, False)
        expert_block(
            data.x,
            data.ids,
            data.gains,
            *data.bank,
            ordered_scratch,
            ordered_out,
            routing=None,
            projector=ordered.project,
        )
        check_inputs(torch, data, ids, gains, x)
        expert_block(
            data.x,
            data.ids,
            data.gains,
            *data.bank,
            common_scratch,
            common_out,
            routing=routing,
            projector=None,
        )
        check_inputs(torch, data, ids, gains, x)
        routing_bytes = sum(t.numel() * t.element_size() for t in routing)
        stats = dict(
            w1=diff_stats(torch, common_scratch[1], ordered_scratch[1]),
            w2=diff_stats(torch, common_scratch[3], ordered_scratch[3]),
            combined=diff_stats(torch, common_out, ordered_out),
        )
        records.append(
            dict(
                rows=rows,
                pattern=data.pattern,
                bm=bm,
                path="prefill",
                dispatch=dict(ordered.expert_dispatch),
                routing_bytes=routing_bytes,
                common_scratch_bytes=sum(t.numel() * t.element_size() for t in common_scratch),
                ordered_scratch_bytes=sum(t.numel() * t.element_size() for t in ordered_scratch),
                **stats,
            )
        )
        del data, ordered_scratch, common_scratch, ordered_out, common_out
    for record in records:
        record["production_candidate"] = False
        record["wrapper_removed"] = True
        record["ordered_preserved"] = True
    return records


def verify_identity():
    require(os.getenv("SLURM_JOB_ID", "").isdigit(), "Missing Slurm job")
    require(os.getenv("SLURM_JOB_PARTITION") == "MI210", "Expected MI210 partition")
    require(HEX40.fullmatch(os.getenv("HEAD_SHA", "")), "Missing HEAD_SHA")
    require(HEX64.fullmatch(os.getenv("SIF_SHA256", "")), "Missing SIF_SHA256")
    require(HEX64.fullmatch(os.getenv("WHEEL_SHA256", "")), "Missing WHEEL_SHA256")
    require(os.environ.get("TRITON_INTERPRET", "0") == "0", "Interpreter forbidden")
    require(
        not any(k.startswith("VLLM_CDNA2_NANO_") and v not in ("", "0") for k, v in os.environ.items()),
        "Inherited Nano experiments",
    )
    root = Path(__file__).resolve().parents[1]
    import shutil

    if shutil.which("git") and (root / ".git").exists():
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        require(head == os.environ["HEAD_SHA"], "Checkout HEAD differs from HEAD_SHA")
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
        ).stdout
        require(not status.strip(), "Use a clean checkout")
    else:
        require(os.environ.get("GIT_CLEAN") == "1", "Missing clean checkout verification")
    wheel = Path(os.environ.get("WHEEL", ""))
    require(wheel.is_file(), "Missing WHEEL")
    import hashlib

    wheel_sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    require(wheel_sha == os.environ["WHEEL_SHA256"], "Wheel digest mismatch")
    import vllm_cdna2

    package = Path(vllm_cdna2.__file__).resolve().parent
    with zipfile.ZipFile(wheel) as archive:
        members = {
            name for name in archive.namelist() if name.startswith("vllm_cdna2/") and not name.endswith("/")
        }
        require("vllm_cdna2/models/mistral5_nano/run_4k.py" in members, "Wrong wheel")
        for name in members:
            require(
                (package.parent / name).read_bytes() == archive.read(name),
                f"Installed wheel differs at {name}",
            )
    return dict(
        job=os.environ["SLURM_JOB_ID"],
        partition=os.environ["SLURM_JOB_PARTITION"],
        commit=os.environ["HEAD_SHA"],
        sif_sha256=os.environ["SIF_SHA256"],
        wheel=dict(name=wheel.name, sha256=wheel_sha),
    )


def run_gpu(outdir):
    from vllm_cdna2.models.mistral5_nano.candidate import mxfp4_options

    identity = verify_identity()
    import torch

    from vllm_cdna2 import runtime
    from vllm_cdna2.plugin import capability

    devices = capability(torch)
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    require(
        len(devices) == 1
        and devices[0].get("supported")
        and "MI210" in devices[0].get("name", "")
        and props is not None
        and props.gcnArchName.split(":")[0] == "gfx90a"
        and torch.cuda.device_count() == 1
        and runtime.check_version() == runtime.rocm_build(),
        "Expected one pinned MI210 gfx90a device",
    )
    site = runtime.site_hash()
    require(HEX64.fullmatch(site), "Missing site identity")
    torch.set_num_threads(2)
    out = Path(outdir)
    require(not out.exists(), "Evidence directory already exists")
    out.mkdir(parents=True)
    started = time.monotonic()
    result = dict(
        status="running",
        scope="synthetic component only",
        identity=identity,
        site_sha256=site,
        device=devices[0],
        torch=torch.__version__,
        hip=torch.version.hip,
        warnings=[],
    )
    events = (out / "events.jsonl").open("x", encoding="utf8")

    def emit_event(**data):
        emit(events, **data)

    try:
        emit_event(
            event="start",
            **identity,
            site_sha256=site,
            device=devices[0],
            torch=torch.__version__,
            hip=torch.version.hip,
        )
        device = torch.device("cuda")
        bank = banks(torch, device)
        result["decode"] = decode_checks(torch, bank, device)
        emit_event(event="decode", **result["decode"])

        # M2.49 single-token stream parity, rollback, fallback and timings.
        stream_data = fixture(torch, bank, 1, "recorded")
        stream_ref, stream_parity = parity_outputs(torch, stream_data, stream=True)
        stream_changed = changed_restored(torch, stream_data, stream_ref, stream=True)
        stream_fallback = small_fallback(torch, device, bank[2])
        stream_scratch = sum(t.numel() * t.element_size() for t in (*stream_data.scratch, stream_data.out))
        torch.cuda.reset_peak_memory_stats()
        stream_timings = []
        for order in ("01", "10"):
            samples, dispatch = timed_arm(torch, stream_data, stream=True, groups=False, order=order)
            stream_timings.append(
                dict(
                    workload="block",
                    order=order,
                    off=summary(samples["off"]),
                    stream=summary(samples["on"]),
                    dispatch=dispatch,
                )
            )
        result["stream"] = dict(
            rows=1,
            parity=dict(off_on_off=stream_parity, exact=True, nonmutation=True),
            changed_restored_routes=stream_changed,
            fallback=stream_fallback,
            timings=stream_timings,
            peak_bytes=torch.cuda.max_memory_allocated(),
            scratch_bytes=stream_scratch,
        )
        emit_event(event="stream", **result["stream"])
        del stream_data

        # M2.59 repeated-expert groups sweep across rows, route shapes and rollback.
        group_cases = []
        for rows in ROWS:
            for pattern in PATTERNS:
                data = fixture(torch, bank, rows, pattern)
                torch.cuda.reset_peak_memory_stats()
                ref, dispatch = parity_outputs(torch, data, groups=True)
                changed = changed_restored(torch, data, ref, groups=True)
                routing_bytes = data.rows * 10 * (4 + 8)
                scratch_bytes = (
                    sum(t.numel() * t.element_size() for t in (*data.scratch, data.out)) + routing_bytes
                )
                timings = []
                for order in ("01", "10"):
                    samples, tdisp = timed_arm(torch, data, stream=False, groups=True, order=order)
                    timings.append(
                        dict(
                            order=order,
                            off=summary(samples["off"]),
                            on=summary(samples["on"]),
                            dispatch=tdisp,
                        )
                    )
                case = dict(
                    rows=rows,
                    pattern=pattern,
                    matches=data.matches,
                    parity=dict(off_on_off=dispatch, exact=True, nonmutation=True),
                    changed_restored_routes=changed,
                    sort_count=1 if rows > 1 else 0,
                    routing_bytes=routing_bytes,
                    scratch_bytes=scratch_bytes,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    timings=timings,
                )
                group_cases.append(case)
                emit_event(event="group_case", **case)
                del data
        result["groups"] = dict(
            cases=group_cases,
            peak_bytes=max(case["peak_bytes"] for case in group_cases),
        )

        # Diagnostic only: existing common grouped BF16 prefill versus ordered.
        grouped = grouped_prefill_diagnostic(torch, bank)
        result["grouped_prefill"] = dict(
            rows=[record["rows"] for record in grouped],
            records=grouped,
            production_candidate=False,
            wrapper_removed=True,
            ordered_preserved=True,
            decision="rejected-for-production",
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        emit_event(event="grouped_prefill", **result["grouped_prefill"])

        # Final ordered control and switch rollback.
        final_data = fixture(torch, bank, 1, "recorded")
        final_ref, final_dispatch = parity_outputs(torch, final_data, stream=False, groups=False)
        require(final_dispatch == [{"tile16": 2}] * 3, "Ordered final dispatch changed")
        require(mxfp4_options() == (False, False), "Switches did not roll back")
        result["rollback"] = dict(
            status="passed",
            flags={STREAM: "0", GROUP: "0"},
            defaults_retained=True,
            ordered_dispatch=final_dispatch,
            exact=True,
        )
        result["status"] = "complete"
        result["elapsed_s"] = time.monotonic() - started
        emit_event(event="complete", status="complete", elapsed_s=result["elapsed_s"])
    except BaseException as exc:
        result["status"] = "failed"
        result["failure"] = f"{type(exc).__name__}: {exc}"
        emit_event(event="failed", failure=result["failure"])
        raise
    finally:
        (out / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
        )
        events.close()
        for name in FLAGS:
            os.environ[name] = "0"
    return result


def validate_timing(entry, expected_dispatch_off, expected_dispatch_on, label, *, on_key="on"):
    require(isinstance(entry, dict), f"Missing timing record: {label}")
    for side, key, expected in (
        ("off", "off", expected_dispatch_off),
        ("on", on_key, expected_dispatch_on),
    ):
        stats = entry.get(key)
        require(isinstance(stats, dict), f"Missing timing arm: {label}/{side}")
        values = stats.get("samples_ms")
        require(
            isinstance(values, list) and len(values) == TRIALS and all(positive(v) for v in values),
            f"Invalid timing samples: {label}/{side}",
        )
        require(stats.get("median_ms") == statistics.median(values), f"Wrong median: {label}/{side}")
        require(stats.get("range_ms") == [min(values), max(values)], f"Wrong range: {label}/{side}")
    dispatch = entry.get("dispatch")
    require(
        isinstance(dispatch, dict) and set(dispatch) == {"off", "on"}, f"Missing timing dispatch: {label}"
    )
    require(dispatch["off"] == expected_dispatch_off, f"Wrong off timing dispatch: {label}")
    require(dispatch["on"] == expected_dispatch_on, f"Wrong on timing dispatch: {label}")


def validate_decode(decode):
    require(isinstance(decode, dict), "Missing decode evidence")
    require(
        decode.get("all_e2m1_codes") is True and decode.get("codes_checked") == 16, "Incomplete E2M1 coverage"
    )
    require(decode.get("scale_codes_checked") == 256, "Incomplete E8M0 coverage")
    require(decode.get("subnormal_scale_codes") == [0, 1, 2], "Missing subnormal scales")
    require(type(decode.get("subnormal_words")) is int and decode["subnormal_words"] > 0, "No subnormals")
    require(decode.get("nan_code_255") is True, "Missing NaN scale check")
    require(decode.get("tail_k") == 160 and type(decode.get("tail_words")) is int, "Missing tail check")
    for key in (
        "bk32_vs_bk128_mismatch_words",
        "cpu_mismatch_words",
        "w1_full_mismatch_words",
        "w2_full_mismatch_words",
    ):
        require(decode.get(key) == 0, f"Decode mismatch: {key}")
    require(decode.get("w1_shape") == [4096, 768] and decode.get("w2_shape") == [768, 4096], "Wrong shapes")


def validate_stream(stream):
    require(isinstance(stream, dict) and stream.get("rows") == 1, "Missing stream evidence")
    parity = stream.get("parity")
    require(isinstance(parity, dict) and parity.get("exact") is True, "Stream parity failed")
    require(parity.get("nonmutation") is True, "Stream input mutation")
    require(
        parity.get("off_on_off") == [{"tile16": 2}, {"stream": 2}, {"tile16": 2}],
        "Wrong stream parity dispatch",
    )
    changed = stream.get("changed_restored_routes")
    require(isinstance(changed, dict), "Missing stream changed route evidence")
    require(
        changed.get("changed_differs") is True
        and changed.get("changed_exact") is True
        and changed.get("restored_equal") is True
        and changed.get("nonmutation") is True,
        "Stream route rollback failed",
    )
    require(
        changed.get("dispatch")
        == {
            "changed_off": {"tile16": 2},
            "changed_on": {"stream": 2},
            "restored_off": {"tile16": 2},
            "restored_on": {"stream": 2},
        },
        "Wrong stream changed dispatch",
    )
    fallback = stream.get("fallback")
    require(
        isinstance(fallback, dict)
        and fallback.get("k") == 96
        and fallback.get("rows") == 1
        and fallback.get("exact") is True
        and fallback.get("dispatch") == [{"tile16": 2}] * 3,
        "Invalid stream fallback evidence",
    )
    timings = stream.get("timings")
    require(isinstance(timings, list) and len(timings) == 2, "Missing stream timings")
    require({record.get("order") for record in timings} == {"01", "10"}, "Wrong stream timing orders")
    count = WARM + TRIALS
    for record in timings:
        require(record.get("workload") == "block", "Wrong stream workload")
        validate_timing(
            record,
            {"tile16": 2 * count},
            {"stream": 2 * count},
            f"stream/{record.get('order')}",
            on_key="stream",
        )
    require(type(stream.get("peak_bytes")) is int and stream["peak_bytes"] > 0, "Missing stream peak memory")
    require(
        type(stream.get("scratch_bytes")) is int and stream["scratch_bytes"] > 0, "Missing stream scratch"
    )


def validate_groups(groups):
    require(isinstance(groups, dict), "Missing grouped evidence")
    cases = groups.get("cases")
    require(isinstance(cases, list), "Missing grouped cases")
    seen = set()
    for case in cases:
        require(isinstance(case, dict), "Invalid grouped case")
        rows, pattern = case.get("rows"), case.get("pattern")
        key = (rows, pattern)
        require(rows in ROWS and pattern in PATTERNS, f"Unknown grouped case: {key}")
        require(key not in seen, f"Duplicate grouped case: {key}")
        seen.add(key)
        matches = case.get("matches")
        require(
            isinstance(matches, dict)
            and all(type(matches.get(k)) is int for k in ("slots", "distinct", "max_run")),
            f"Missing route summary: {key}",
        )
        parity = case.get("parity")
        on_dispatch = expected_dispatch(rows, False, True)
        require(
            isinstance(parity, dict)
            and parity.get("exact") is True
            and parity.get("nonmutation") is True
            and parity.get("off_on_off") == [{"tile16": 2}, on_dispatch, {"tile16": 2}],
            f"Grouped parity failed: {key}",
        )
        changed = case.get("changed_restored_routes")
        require(
            isinstance(changed, dict)
            and changed.get("changed_differs") is True
            and changed.get("changed_exact") is True
            and changed.get("restored_equal") is True
            and changed.get("nonmutation") is True
            and changed.get("dispatch")
            == {
                "changed_off": {"tile16": 2},
                "changed_on": on_dispatch,
                "restored_off": {"tile16": 2},
                "restored_on": on_dispatch,
            },
            f"Grouped route rollback failed: {key}",
        )
        expected_sort = 1 if rows > 1 else 0
        require(case.get("sort_count") == expected_sort, f"Wrong sort count: {key}")
        require(
            case.get("routing_bytes") == rows * 10 * 12
            and type(case.get("scratch_bytes")) is int
            and case["scratch_bytes"] > case["routing_bytes"],
            f"Invalid grouped scratch: {key}",
        )
        require(type(case.get("peak_bytes")) is int and case["peak_bytes"] > 0, f"Missing peak: {key}")
        timings = case.get("timings")
        require(isinstance(timings, list) and len(timings) == 2, f"Missing grouped timings: {key}")
        require({entry.get("order") for entry in timings} == {"01", "10"}, f"Wrong timing orders: {key}")
        count = WARM + TRIALS
        off_expected = {"tile16": 2 * count}
        if rows > 1:
            on_expected = {"sort": count, "groups": 2 * count}
        else:
            on_expected = {"tile16": 2 * count}
        for entry in timings:
            validate_timing(entry, off_expected, on_expected, f"groups/{rows}/{pattern}/{entry.get('order')}")
    require(seen == {(rows, pattern) for rows in ROWS for pattern in PATTERNS}, "Incomplete grouped sweep")
    require(type(groups.get("peak_bytes")) is int and groups["peak_bytes"] > 0, "Missing grouped peak")


def validate_prefill(grouped):
    require(isinstance(grouped, dict), "Missing grouped prefill diagnostic")
    require(grouped.get("production_candidate") is False, "Grouped prefill candidate must be rejected")
    require(grouped.get("wrapper_removed") is True, "Temporary grouped prefill wrapper remains")
    require(grouped.get("ordered_preserved") is True, "Ordered prefill is not preserved")
    records = grouped.get("records")
    require(isinstance(records, list), "Missing grouped prefill records")
    rows = [record.get("rows") for record in records]
    require(rows == list(PREFILL_ROWS), "Unexpected grouped prefill row sweep")
    require(grouped.get("rows") == rows, "Prefill row list mismatch")
    for record in records:
        require(record.get("path") == "prefill", "Expected common grouped prefill path")
        require(record.get("pattern") == "recorded", "Unexpected prefill route pattern")
        require(record.get("dispatch") == {"tile16": 2}, "Unexpected ordered prefill dispatch")
        require(
            record.get("production_candidate") is False and record.get("wrapper_removed") is True,
            "Bad prefill flag",
        )
        require(
            type(record.get("bm")) is int
            and record["bm"] == (32 if record["rows"] >= 256 else 16)
            and type(record.get("routing_bytes")) is int
            and record["routing_bytes"] > 0
            and type(record.get("common_scratch_bytes")) is int
            and record["common_scratch_bytes"] > 0
            and type(record.get("ordered_scratch_bytes")) is int
            and record["ordered_scratch_bytes"] > 0,
            "Missing grouped prefill scratch",
        )
        for field in ("w1", "w2", "combined"):
            stats = record.get(field)
            require(
                isinstance(stats, dict)
                and type(stats.get("mismatch_words")) is int
                and stats["mismatch_words"] >= 0
                and type(stats.get("total_words")) is int
                and stats["total_words"] > 0
                and (stats.get("first_mismatch_index") is None) == (stats["mismatch_words"] == 0)
                and (stats.get("max_abs_error") is None or number(stats["max_abs_error"]))
                and type(stats.get("nonfinite_mismatch")) is int,
                f"Bad grouped prefill stats: {record['rows']}/{field}",
            )
    require(type(grouped.get("peak_bytes")) is int and grouped["peak_bytes"] > 0, "Missing prefill peak")


def validate_rollback(rollback):
    require(isinstance(rollback, dict), "Missing rollback evidence")
    require(rollback.get("status") == "passed", "Rollback did not pass")
    require(rollback.get("defaults_retained") is True, "Defaults were not retained")
    require(
        rollback.get("flags") == {STREAM: "0", GROUP: "0"},
        "New switches not restored to default zero",
    )
    require(rollback.get("exact") is True, "Rollback parity failed")
    require(rollback.get("ordered_dispatch") == [{"tile16": 2}] * 3, "Rollback dispatch changed")


def review(outdir):
    """Fail closed on incomplete, tampered or unreviewable component evidence."""
    outdir = Path(outdir)
    require(outdir.is_dir(), "Missing evidence directory")
    path = outdir / "result.json"
    require(path.is_file(), "Missing component result")
    try:
        result = json.loads(path.read_text(encoding="utf8"))
    except Exception as exc:
        raise ValueError("Malformed component result") from exc
    require(isinstance(result, dict), "Invalid component result")
    require(result.get("status") == "complete", "Component run incomplete")
    require(result.get("scope") == "synthetic component only", "Wrong component scope")
    identity = result.get("identity")
    require(isinstance(identity, dict), "Missing identity")
    require(identity.get("partition") == "MI210", "Expected MI210 partition")
    require(isinstance(identity.get("job"), str) and identity["job"].isdigit(), "Missing job identity")
    require(HEX40.fullmatch(identity.get("commit", "")) is not None, "Invalid commit identity")
    require(HEX64.fullmatch(identity.get("sif_sha256", "")) is not None, "Invalid SIF identity")
    wheel = identity.get("wheel")
    require(
        isinstance(wheel, dict)
        and isinstance(wheel.get("name"), str)
        and wheel["name"].endswith(".whl")
        and HEX64.fullmatch(wheel.get("sha256", "")) is not None,
        "Invalid wheel identity",
    )
    require(HEX64.fullmatch(result.get("site_sha256", "")) is not None, "Invalid site identity")
    device = result.get("device")
    require(
        isinstance(device, dict)
        and "MI210" in str(device.get("name", ""))
        and device.get("supported") is True,
        "Expected one MI210 gfx90a device",
    )
    require(isinstance(result.get("torch"), str) and result["torch"], "Missing torch identity")
    events_path = outdir / "events.jsonl"
    require(events_path.is_file(), "Missing events log")
    events = []
    for line in events_path.read_text(encoding="utf8").splitlines():
        try:
            events.append(json.loads(line))
        except Exception as exc:
            raise ValueError("Malformed event line") from exc
    require(events and events[0].get("event") == "start", "Missing start event")
    require(
        events[-1].get("event") == "complete" and events[-1].get("status") == "complete",
        "Missing complete event",
    )
    validate_decode(result.get("decode"))
    validate_stream(result.get("stream"))
    validate_groups(result.get("groups"))
    validate_prefill(result.get("grouped_prefill"))
    validate_rollback(result.get("rollback"))
    # Derive the measured crossover independently from raw medians.
    crossover = []
    for case in result["groups"]["cases"]:
        orders = {entry["order"]: entry for entry in case["timings"]}
        off = [orders[order]["off"]["median_ms"] for order in ("01", "10")]
        on = [orders[order]["on"]["median_ms"] for order in ("01", "10")]
        crossover.append(
            dict(
                rows=case["rows"],
                pattern=case["pattern"],
                off_median_ms=statistics.median(off),
                on_median_ms=statistics.median(on),
                ratio=statistics.median(on) / statistics.median(off),
                on_faster_both_orders=all(a < b for a, b in zip(on, off, strict=True)),
            )
        )
    return dict(
        status="passed",
        action="component-evidence-valid",
        commit=identity["commit"],
        wheel=wheel,
        summary=dict(
            stream_orders=[entry["order"] for entry in result["stream"]["timings"]],
            group_cases=len(result["groups"]["cases"]),
            prefill_rows=result["grouped_prefill"]["rows"],
            prefill_rejected=True,
            defaults_retained=True,
            crossover=crossover,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("outdir", type=Path)
    review_parser = commands.add_parser("review")
    review_parser.add_argument("outdir", type=Path)
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in ("run", "review"):
        raw = ["run", *raw]
    args = parser.parse_args(raw)
    if args.command == "run":
        result = run_gpu(args.outdir)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(json.dumps(review(args.outdir), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
