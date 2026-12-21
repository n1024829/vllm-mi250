"""Isolated M2.9 comparison of ordered GDP and both wave64 specializations. No checkpoint or serving."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

M28 = "9bffd7073a09b2d53e704193f1ddf0b7b280866d3659422ed7acf72007af6a2c"
SHA = "fb30d59d02dedf0cfa742da4210c2048f1f3825cd3b3f3b23eb6f7b2d23e173a"
ARMS = ("ordered", "original", "reload80")
ORDERS = tuple(itertools.permutations(ARMS))
WARMUPS, TRIALS, REPEATS = 3, 9, 8
STEPS = ((1, False), (1, False), (2, True), (1, True), (2, False))


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def admit(session, remaining):
    require(740 <= remaining <= 7200, "Skip M2.9 outside the available time")
    require(
        session["campaign"] == "qualify-combined"
        and session["status"] == "complete"
        and session["active"] is None
        and session["production_enabled"] is False
        and session["attempted_order"] == session["order"] == ["nano"],
        "M2.8 did not finish cleanly",
    )
    nano = session["nano"]
    require(
        nano["manifest"] == M28
        and nano["status"] == "complete"
        and nano["campaign"] == "qualify-combined"
        and nano["target_checks"] == "passed"
        and nano["http"] == "passed"
        and nano["boundary_stats"],
        "Missing frozen M2.8 qualification",
    )


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def fixtures(torch, normalize, device):
    gen = torch.Generator().manual_seed(290)

    def sample(*shape):
        return torch.randn(*shape, generator=gen)

    initial = sample(3, 24, 64, 128).to(device)
    data = []
    for _ in STEPS:
        q, k = sample(24, 128).bfloat16(), sample(24, 3, 128).bfloat16()
        q[0].zero_()
        k[1, 1].zero_()
        v = sample(24, 3, 64).bfloat16()
        beta, decay = sample(24, 3).sigmoid(), sample(24).sigmoid()
        data.append(tuple(t.contiguous().to(device) for t in (normalize(q), normalize(k), v, beta, decay)))
    return initial, data


def stats(kernels, arm):
    require(len(kernels) == (4 if arm == "ordered" else 1), "Unexpected launch count")
    hashes = []
    info = []
    for kernel in kernels:
        asm = kernel.asm["amdgcn"]
        name = "_step" if arm == "ordered" else "_chunk"
        require(re.search(r"\.globl\s+" + name + r"\b", asm), "Unexpected kernel")
        fields = {
            key: int(re.search(r"\." + key + r":\s*(\d+)", asm).group(1))
            for key in (
                "sgpr_count",
                "vgpr_count",
                "sgpr_spill_count",
                "vgpr_spill_count",
                "private_segment_fixed_size",
            )
        }
        if arm != "ordered":
            expect = 60 if arm == "original" else 0
            require(fields["sgpr_spill_count"] == expect, "Unexpected scalar spills")
            require(
                fields["vgpr_spill_count"] == fields["private_segment_fixed_size"] == 0,
                "Vector spill or scratch",
            )
            for op in ("v_readlane_b32", "v_writelane_b32"):
                require(asm.count(op) == expect, "Unexpected lane transfers")
        info.append(fields)
        hashes.append(hashlib.sha256(kernel.asm["hsaco"]).hexdigest())
    return dict(hsaco=hashes, metadata=info)


def buffers(torch, state):
    y = torch.empty((24, 64), device=state.device, dtype=torch.bfloat16)
    final = torch.empty_like(state)
    scratch = tuple(torch.empty_like(state) for _ in range(3))
    return y, final, scratch


def launch(torch, ordered, prefill, arm, state, args, outputs, check=None):
    # Same normalized tensors, state, output and final addresses for all timed arms.
    y, final, scratch = outputs
    if arm == "ordered":
        q, k, v, beta, decay = args
        torch.mul(state, decay[:, None, None], out=scratch[0])
        kernels = []
        for j, dst in enumerate((scratch[1], scratch[2], final)):
            if check:
                check()
            kernels.append(ordered._step[(24, 4)](scratch[j], k, v, beta, dst, j, False, **ordered.OPTS))
        if check:
            check()
        kernels.append(ordered._step[(24, 4)](final, q, v, beta, y, 3, True, **ordered.OPTS))
        return kernels
    require(arm in ARMS, "Unknown comparison arm")
    return [prefill._chunk[(24,)](state, *args, y, final, 1, RELOAD=arm == "reload80", **ordered.OPTS)]


def poison(outputs):
    y, final, scratch = outputs
    for t in (y, final, *scratch):
        t.fill_(float("nan"))


def parity(torch, ordered, prefill, initial, data, check, codes, reference, phase):
    for position, arm in enumerate((*ARMS, "ordered")):
        # Full trajectories before timing. Recheck the timed input on rollback and after timing.
        steps = len(STEPS) if phase == "before" and position < 3 else 1
        pool = initial.clone()
        outputs = buffers(torch, pool[1])
        y, final, _ = outputs
        for i in range(steps):
            check()
            slot, reset = STEPS[i]
            if reset:
                pool[slot].zero_()
            before = pool.clone()
            poison(outputs)
            kernels = launch(torch, ordered, prefill, arm, pool[slot], data[i], outputs, check)
            check()
            info = stats(kernels, arm)
            require(codes.setdefault(arm, info) == info, "Code changed")
            require(torch.equal(before.view(torch.int32), pool.view(torch.int32)), "Premature write")
            require(
                torch.isfinite(y).all() and torch.isfinite(final).all() and y.any() and final.any(),
                "Bad result",
            )
            pool[slot].copy_(final)
            words = y.view(torch.int16), pool.view(torch.int32)
            if phase == "before" and position == 0:
                reference.append(tuple(t.clone() for t in words))
            else:
                for actual, ref in zip(words, reference[i], strict=True):
                    require(torch.equal(actual, ref), f"Mismatch at step {i} for {arm}")
        emit(phase=phase, arm=arm, steps=steps, rollback=position == 3, parity="passed", **info)
    require(codes["original"]["hsaco"] != codes["reload80"]["hsaco"], "Identical wave64 dispatch")


def timings(torch, ordered, prefill, initial, data, check, codes, ref):
    state = initial[1].clone()
    outputs = buffers(torch, state)
    y, final, _ = outputs
    records = []
    for order in ORDERS:
        for arm in order:
            check()

            def once():
                return launch(torch, ordered, prefill, arm, state, data[0], outputs)

            for _ in range(WARMUPS):
                compiled = once()
            torch.cuda.synchronize()
            require(stats(compiled, arm) == codes[arm], "Wrong warmup dispatch")
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            samples = []
            for _ in range(TRIALS):
                check()
                poison(outputs)
                begin.record()
                for _ in range(REPEATS):
                    compiled = once()
                end.record()
                end.synchronize()
                check()
                us = 1000 * begin.elapsed_time(end) / REPEATS
                require(math.isfinite(us) and us > 0, "Invalid event timing")
                require(stats(compiled, arm) == codes[arm], "Wrong timed dispatch")
                require(
                    torch.equal(state.view(torch.int32), initial[1].view(torch.int32)), "Timing mutated input"
                )
                require(
                    torch.equal(y.view(torch.int16), ref[0])
                    and torch.equal(final.view(torch.int32), ref[1][1]),
                    "Timed result mismatch",
                )
                samples.append(us)
            records.append(
                dict(
                    phase="timing",
                    order=list(order),
                    arm=arm,
                    warmups=WARMUPS,
                    steps_per_trial=REPEATS,
                    samples_us=samples,
                    median_us=statistics.median(samples),
                    range_us=[min(samples), max(samples)],
                    hsaco=codes[arm]["hsaco"],
                )
            )
    return records


def compare(torch, ordered, prefill, initial, data, check):
    codes, reference = {}, []
    inputs = [(t, t.clone()) for row in data for t in row]

    def immutable():
        for t, prior in inputs:
            require(torch.equal(t.view(torch.uint8), prior.view(torch.uint8)), "Fixture changed")

    parity(torch, ordered, prefill, initial, data, check, codes, reference, "before")
    immutable()
    records = timings(torch, ordered, prefill, initial, data, check, codes, reference[0])
    immutable()
    parity(torch, ordered, prefill, initial, data, check, codes, reference, "after")
    immutable()
    check()
    require(len(records) == 18, "Incomplete timing")
    for record in records:
        emit(**record)


def run(check, folder, *, manifest=M28):
    import torch
    import triton

    from vllm_cdna2.models.mistral5_nano import ordered_device, ordered_fp32, prefill

    for module in (ordered_fp32, ordered_device, prefill):
        require(Path(module.__file__).resolve().is_relative_to(folder), "Foreign implementation")
    check()
    require(triton.__version__ == "3.8.0", "Unexpected Triton version")
    require(torch.version.hip and torch.cuda.device_count() == 1, "Expected one ROCm device")
    gpu = torch.cuda.get_device_properties(0)
    require("MI210" in gpu.name and gpu.gcnArchName.split(":")[0] == "gfx90a", "Expected gfx90a MI210")
    emit(
        wheel=SHA,
        manifest=manifest,
        gpu=gpu.name,
        arch=gpu.gcnArchName,
        torch=torch.__version__,
        triton=triton.__version__,
        scope="three-way, pre-normalized T=1, 24 heads, decay through readout",
    )
    initial, data = fixtures(torch, ordered_fp32.normalize, "cuda")
    compare(torch, ordered_device, prefill, initial, data, check)
    torch.cuda.synchronize()
    check()


def main():
    start = time.monotonic()
    wall = time.time()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("session", type=Path)
    parser.add_argument("stop_epoch", type=int)
    parser.add_argument("--setup-epoch", type=int, required=True)
    parser.add_argument("--approved-m29-three", required=True, action="store_true")
    args = parser.parse_args()
    age = wall - args.setup_epoch
    require(0 <= age < 240, "Invalid or expired setup time")
    require(args.session.is_file(), "Missing proof")
    session = json.loads(args.session.read_bytes())
    admit(session, args.stop_epoch - time.time())
    require(session.get("stop_epoch", args.stop_epoch) == args.stop_epoch, "Cutoff mismatch")
    require(os.getenv("STOP_EPOCH", str(args.stop_epoch)) == str(args.stop_epoch), "Wrong STOP_EPOCH")
    require(os.getenv("TRITON_INTERPRET", "0") == "0", "Interpreter active")
    require(not any(k.startswith("VLLM_CDNA2_NANO") for k in os.environ), "Inherited Nano flags")

    def check():
        require(
            time.monotonic() - start + age < 240
            and time.time() < min(args.setup_epoch + 240, args.stop_epoch - 440),
            "Deadline",
        )

    require(os.getenv("VLLM_CDNA2_ENABLE", "0") == "0", "Plugin enabled")
    check()
    (wheel,) = Path(__file__).parent.glob("*.whl")
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == SHA, "Wrong wheel")
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MAX_JOBS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "2"
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(wheel) as package:
            package.extractall(folder)
        sys.path.insert(0, folder)
        check()
        run(check, folder)
    check()
    emit(
        status="complete",
        scope="M2.9 ordered vs original vs reload80",
        orders=len(ORDERS),
        records=len(ORDERS) * 3,
        elapsed_from_setup_s=time.monotonic() - start + age,
    )


if __name__ == "__main__":
    main()
