"""Isolated Nano ordered-attention FP8 expansion. CPU unless explicitly selected."""

import argparse
import json
import os
import re
import time
from statistics import median


def baseline(rows, lut):
    # Match ordered_attention.attend_rows immediately before _score.
    import torch

    scales = rows[:, :, 512:].contiguous().view(torch.float32)
    return lut[rows[:, :, :512].long()] * scales.repeat_interleave(128, -1)


class Workspace:
    """Single-owner scratch. Consume the returned view before the next call."""

    def __init__(self, lut, capacity):
        import torch

        if (
            lut.shape != (256,)
            or lut.dtype != torch.float32
            or not lut.is_contiguous()
            or lut.requires_grad
            or type(capacity) is not int
            or not 1 <= capacity <= 8 * 2048
        ):
            raise ValueError("Invalid Nano lookup or workspace capacity")
        self.lut = lut
        self.stream = torch.cuda.current_stream(lut.device) if lut.is_cuda else None
        self.index = torch.empty((capacity, 512), dtype=torch.int32, device=lut.device)
        self.values = torch.empty_like(self.index, dtype=torch.float32)

    def expand(self, rows):
        import torch

        if (
            rows.ndim != 3
            or rows.shape[2] != 528
            or not 1 <= rows.shape[0] <= 8
            or not 1 <= rows.shape[1] <= 2048
            or rows.device != self.lut.device
            or rows.dtype != torch.uint8
            or not rows.is_contiguous()
            or rows.storage_offset() % 4
            or (rows.is_cuda and self.stream != torch.cuda.current_stream(rows.device))
        ):
            raise ValueError("Expected contiguous packed target KV on the owner stream")
        n, width, _ = rows.shape
        size = n * width
        if size > len(self.index):
            raise ValueError("Insufficient Nano KV scratch")
        index = self.index[:size]
        values = self.values[:size]
        index.copy_(rows.view(size, 528)[:, :512])
        torch.index_select(self.lut, 0, index.view(-1), out=values.view(-1))
        scales = rows[:, :, 512:].view(torch.float32)
        values.view(n, width, 4, 128).mul_(scales[..., None])
        return values.view(n, width, 512)


def fixture(n, width, device):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

    rng = torch.Generator().manual_seed(40)
    # Sample finite FP8 magnitudes with signed values and independent
    # power-of-two scales. Include a zero row as in masked padding.
    rows = torch.randint(0, 256, (n, width, 528), dtype=torch.uint8, generator=rng)
    codes = rows[:, :, :512]
    codes.masked_fill_((codes & 127) == 127, 0)
    scales = torch.randint(-8, 8, (n, width, 4), generator=rng).float().exp2()
    rows[:, :, 512:] = scales.view(torch.uint8)
    rows[0, 0].zero_()
    lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float()
    return rows.to(device), lut.to(device)


def verify(rows, lut):
    import torch

    workspace = Workspace(lut, rows.shape[0] * rows.shape[1])
    for data in (rows, rows.flip(1)):
        ref = baseline(data, lut)
        result = workspace.expand(data)
        if not torch.isfinite(ref).all() or not torch.equal(ref.view(torch.int32), result.view(torch.int32)):
            raise ValueError("Nonfinite or different FP32 expansion")


def measure(rows, lut, name, repeats, expected):
    import torch

    device = rows.device

    def sync():
        if rows.is_cuda:
            torch.cuda.synchronize(device)

    sync()
    if rows.is_cuda:
        initial = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    if name == "scratch":
        workspace = Workspace(lut, rows.shape[0] * rows.shape[1])
        run = workspace.expand
    elif name == "control":

        def run(data):
            return baseline(data, lut)
    else:
        raise ValueError("Unknown expansion arm")

    # A separate validation workspace cannot prove this instance warmed
    # correctly. Keep the frozen oracle on the host, outside device peaks.
    if not torch.equal(run(rows).view(torch.int32).cpu(), expected):
        raise ValueError("Warmup expansion mismatch")
    sync()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        output = run(rows)
        sync()
        samples.append(time.perf_counter_ns() - start)
        # Release the control allocation before the next sample. Compare
        # the actual timed result instead of running an extra expansion.
        if not torch.equal(output.view(torch.int32).cpu(), expected):
            raise ValueError("Timed expansion mismatch")
        del output
    result = dict(
        arm=name, count=repeats, median_ns=median(samples), min_ns=min(samples), max_ns=max(samples)
    )
    if rows.is_cuda:
        result["peak_increment_bytes"] = torch.cuda.max_memory_allocated(device) - initial
    return result


def screen(rows, lut, repeats=7):
    import torch

    if type(repeats) is not int or repeats < 3:
        raise ValueError("Use at least three trials per arm")
    saved_rows = rows.to("cpu", copy=True)
    saved_lut = lut.to("cpu", copy=True)
    ref = baseline(saved_rows, saved_lut)
    if not torch.isfinite(ref).all():
        raise ValueError("Nonfinite FP32 reference")
    verify(rows, lut)
    orders = []
    for order in (("control", "scratch"), ("scratch", "control")):
        results = []
        for arm in order:
            results.append(measure(rows, lut, arm, repeats, ref.view(torch.int32)))
            if not torch.equal(rows.cpu(), saved_rows) or not torch.equal(
                lut.view(torch.int32).cpu(), saved_lut.view(torch.int32)
            ):
                raise ValueError("Modified Nano expansion fixture")
        orders.append(results)
    return orders


def check_allocation(env, partition):
    # Physical zero only until the site can attest cgroup-local remapping.
    masks = ("SLURM_STEP_GPUS", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
    if not (
        re.fullmatch(r"[1-9][0-9]*", env.get("SLURM_JOB_ID", ""))
        and env.get("SLURM_JOB_PARTITION") == partition
        and env.get("SLURM_JOB_NUM_NODES") == "1"
        and env.get("SLURM_GPUS_ON_NODE") == "1"
        and env.get("SLURM_JOB_GPUS") == env.get("ROCR_VISIBLE_DEVICES") == "0"
        and all(env.get(key, "0") == "0" for key in masks)
    ):
        raise RuntimeError("Expected one allocated device with unambiguous visibility")


def check_device(torch, partition):
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single allocated ROCm device")
    props = torch.cuda.get_device_properties(0)
    model = r"\bMI210\b" if partition == "MI210" else r"\bMI250X?\b"
    if not re.search(model, props.name) or props.gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("Unexpected device or architecture")
    if torch.cuda.mem_get_info(0)[0] < 4 * 2**30:
        raise RuntimeError("Insufficient free device memory")
    if partition == "MI210":
        torch.cuda.set_per_process_memory_fraction(0.03125, 0)


def parity_only(host_rows, host_lut, device):
    import torch

    rows = host_rows.to(device, copy=True)
    lut = host_lut.to(device, copy=True)
    workspace = Workspace(lut, rows.shape[0] * rows.shape[1])
    for data in (host_rows, host_rows.flip(1)):
        rows.copy_(data)
        expected = baseline(data, host_lut)
        if not torch.isfinite(expected).all():
            raise ValueError("Nonfinite FP32 reference")
        for run in (lambda x: baseline(x, lut), workspace.expand):
            if not torch.equal(run(rows).view(torch.int32).cpu(), expected.view(torch.int32)):
                raise ValueError("Diagnostic expansion mismatch")
            if not torch.equal(rows.cpu(), data) or not torch.equal(
                lut.view(torch.int32).cpu(), host_lut.view(torch.int32)
            ):
                raise ValueError("Modified Nano expansion fixture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--slurm-gfx90a", action="store_true", help="MI250 timing screen")
    modes.add_argument("--mi210-parity", action="store_true", help="MI210 diagnostic without timing")
    args = parser.parse_args()
    partition = "MI210" if args.mi210_parity else "MI250"
    if args.mi210_parity or args.slurm_gfx90a:
        check_allocation(os.environ, partition)
    import torch

    device = "cpu"
    if args.mi210_parity or args.slurm_gfx90a:
        check_device(torch, partition)
        device = "cuda:0"
    with torch.inference_mode():
        for n in (1, 4, 8):
            for width in (128, 2048):
                if args.mi210_parity:
                    parity_only(*fixture(n, width, "cpu"), device)
                    print(json.dumps(dict(diagnostic="MI210", rows=n, width=width, parity=True)))
                    continue
                report = screen(*fixture(n, width, device))
                print(json.dumps(dict(device=device, rows=n, width=width, orders=report)))


if __name__ == "__main__":
    main()
