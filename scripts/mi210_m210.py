"""Standalone M2.10 microbenchmark. Never part of the M2.8 controller or kit."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

M28 = "9bffd7073a09b2d53e704193f1ddf0b7b280866d3659422ed7acf72007af6a2c"
SHA = "2fbf377909c8771c1bb89f09886920ba3d80d1f51c3b85557773f2c733d191ec"
FLAG = "VLLM_CDNA2_NANO_ORDERED_SOFTMAX"
WIDTHS = (16, 32, 64, 128, 256, 512, 1024, 2048)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def admit(session, remaining):
    require(1040 <= remaining <= 7200, "Skip M2.10 outside the available time")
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


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def fixture(torch, width, device):
    counts = [n for n in (1, 7, 8, 9, 255, 256, 257, 2048) if n <= width]
    if width not in counts:
        counts.append(width)
    lengths = torch.tensor(counts, dtype=torch.int32)
    live = torch.arange(width)[None, :] < lengths[:, None]
    gen = torch.Generator().manual_seed(210 + width)
    score = torch.randn(len(counts), 16, width, generator=gen) * 2
    score[:, 1] = 0
    score[:, 2] = -1e30
    score[:, 2, :8] = torch.tensor([0.0, -86.0, -88.0, -100.0, -103.0, -104.0, -105.0, -1e30])
    score[:, 3, :2] = torch.tensor([3e38, -3e38])
    score.masked_fill_(~live[:, None, :], torch.nan)
    rows = torch.randn(len(counts), width, 512, generator=gen)
    # The first query models padding after gather (one zero row).
    rows[0].zero_()
    score[0, :, 0] = 0
    return [t.to(device) for t in (score, live, rows, lengths)]


class WordMismatch(RuntimeError):
    """An exact mismatch after verifying that the original path still works."""


def differences(reference, observed, lengths, width, flag):
    records = []
    for name, ref, actual in zip(("probability", "mixture"), reference, observed, strict=True):
        mismatch = ref != actual
        if not mismatch.any():
            continue
        index = tuple(mismatch.nonzero()[0].tolist())
        bits = ref.element_size() * 8
        mask = (1 << bits) - 1
        records.append(
            dict(
                tensor=name,
                width=width,
                seed=210 + width,
                flag=flag,
                index=list(index),
                live=int(lengths[index[0]].item()),
                bits=bits,
                expected=int(ref[index].item()) & mask,
                observed=int(actual[index].item()) & mask,
                count=int(mismatch.sum().item()),
            )
        )
    return records


def parity(torch, ordered, mix, opts, data):
    scores, live, rows, lengths = data
    results = []
    candidate_errors = []
    for flag in ("0", "1", "0"):
        os.environ[FLAG] = flag
        before = ordered.softmax_dispatches
        prob = ordered.vector_softmax(scores, live)
        require(ordered.softmax_dispatches - before == int(flag), "Wrong parity dispatch")
        y = prob.new_empty((len(scores), 16, 256), dtype=torch.bfloat16)
        mix[(len(scores), 16)](prob, rows, y, lengths, scores.size(-1), **opts)
        require(torch.isfinite(prob).all() and torch.isfinite(y).all(), "Nonfinite values")
        require(not prob.masked_select(~live[:, None, :]).any() and not y[0].any(), "Padding")
        words = (prob.view(torch.int32), y.view(torch.int16))
        if results:
            errors = differences(results[0], words, lengths, scores.size(-1), flag)
            for error in errors:
                emit(difference=error)
            if flag == "1":
                candidate_errors = errors
            else:
                require(not errors, "Control failed to recover")
                if candidate_errors:
                    raise WordMismatch(f"Word mismatch, width {scores.size(-1)}, flag 1")
        results.append(words)


def timings(torch, ordered, scores, live, check):
    for order in ("01", "10"):
        for flag in order:
            check()
            os.environ[FLAG] = flag
            before = ordered.softmax_dispatches
            for _ in range(3):
                ordered.vector_softmax(scores, live)
            torch.cuda.synchronize()
            trials = []
            for _ in range(9):
                check()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                ordered.vector_softmax(scores, live)
                end.record()
                end.synchronize()
                trials.append(begin.elapsed_time(end))
            delta = ordered.softmax_dispatches - before
            require(delta == 12 * int(flag) and min(trials) > 0, "Invalid timed sample")
            emit(
                order=order,
                enabled=int(flag),
                width=scores.size(-1),
                queries=len(scores),
                dispatches=delta,
                samples_ms=trials,
                median_ms=statistics.median(trials),
                range_ms=[min(trials), max(trials)],
            )


def run(check):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_sigmoid as ordered
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix
    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS

    require(torch.version.hip and torch.cuda.device_count() == 1, "Expected one ROCm device")
    gpu = torch.cuda.get_device_properties(0)
    require("MI210" in gpu.name and gpu.gcnArchName.split(":")[0] == "gfx90a", "Expected gfx90a MI210")
    emit(wheel=SHA, gpu=gpu.name, arch=gpu.gcnArchName, torch=torch.__version__)
    os.environ["VLLM_CDNA2_NANO_4K"] = "1"
    try:
        for width in WIDTHS:
            check()
            parity(torch, ordered, _mix, OPTS, fixture(torch, width, "cuda"))
            emit(parity="passed", width=width)
        for width in WIDTHS:
            scores, live, _, _ = fixture(torch, width, "cuda")
            timings(torch, ordered, scores[-1:], live[-1:], check)
            timings(torch, ordered, scores, live, check)
        check()
        parity(torch, ordered, _mix, OPTS, fixture(torch, 2048, "cuda"))
        check()
        emit(status="complete", scope="synthetic softmax only")
    finally:
        os.environ[FLAG] = "0"


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("session", type=Path)
    parser.add_argument("stop_epoch", type=int)
    parser.add_argument("--approved-m210", required=True, action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    session = json.loads(args.session.read_bytes())
    admit(session, args.stop_epoch - time.time())
    require(session.get("stop_epoch", args.stop_epoch) == args.stop_epoch, "Cutoff mismatch")
    require(os.getenv("TRITON_INTERPRET", "0") == "0", "Interpreter active")
    require(not any(k.startswith("VLLM_CDNA2_NANO") for k in os.environ), "Inherited Nano flags")

    def check():
        require(time.monotonic() - started < 570 and time.time() < args.stop_epoch - 440, "Deadline")

    (wheel,) = Path(__file__).parent.glob("*.whl")
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == SHA, "Wrong wheel")
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(wheel) as package:
            package.extractall(folder)
        sys.path.insert(0, folder)
        check()
        run(check)


if __name__ == "__main__":
    main()
