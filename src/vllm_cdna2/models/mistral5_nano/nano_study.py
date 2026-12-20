"""Isolated Nano component checks after Mini. Rehearsal never imports Triton."""
import argparse
from importlib.metadata import version
import math
import os
from pathlib import Path
import statistics
import time

from cdna2 import components, mistral5
from cdna2.io import atomic, read, save, sha
from cdna2.models import DATA
from cdna2.runtime import check_version, runtime
from scripts.mi210.component_study import RESERVE, parent_status, timer

INPUTS = "8cb783ceda376aa7d0efcaf8bf017c5726e1e7264f3cd52820a660e38e034182"
LIMITS = {"mxfp8": 240, "experts": 420, "recurrent": 240, "vocabulary": 300}
TOTAL = 30 * 60
WINNERS = [1321, 3365, 1321]
ROCM_TRITON = ("3.8.0", "3.8.0+git669b31ac.rocm10.1.0")


def check_triton():
    """Pin the stock ROCm distribution separately from the offline compiler."""
    import triton
    pair = triton.__version__, version("triton")
    if pair != ROCM_TRITON:
        raise ValueError(f"Unexpected ROCm Triton build {pair}")
    return dict(triton=pair[0], triton_distribution=pair[1])


def deadline(start, end, now):
    """The supervisor stamps start before the first transfer, including setup."""
    if (not all(math.isfinite(x) for x in (start, end, now)) or start > now
            or start + TOTAL >= end - RESERVE):
        raise ValueError("Insufficient time for Nano and the shutdown reserve")
    cutoff = start + TOTAL
    if now + sum(LIMITS.values()) >= cutoff:
        raise ValueError("Insufficient time for all four Nano jobs")
    return cutoff


def load_inputs(torch, folder, head):
    pin = read(DATA/"mistral5-nano-full.lock.json")
    if sha(folder/"inputs.json") != INPUTS:
        raise ValueError("Changed Nano input manifest")
    meta = read(folder/"inputs.json")
    path = folder/"vectors.npz"
    if (meta["revision"] != pin["revision"] or meta["model"] != pin["model"]
            or meta["head"] != pin["sha256"][6] or head.stat().st_size != 262144*3072*2
            or sha(path) != meta["vectors"] or sha(head) != meta["head"]):
        raise ValueError("Changed Nano fixture or output head")
    import numpy as np
    with np.load(path, allow_pickle=False) as arrays:
        t = {key: torch.from_numpy(arrays[key]) for key in arrays.files}
    for key, a in t.items():
        if a.dtype == torch.uint16:
            t[key] = a.view(torch.bfloat16)
    if int(t["scales"].min()) < 10 or int(t["scales"].max()) > 246 or ((t["raw"] & 127) == 127).any():
        raise ValueError("Signed MXFP8 decoder is ineligible")
    t["head"] = torch.from_file(str(head), size=262144*3072, dtype=torch.bfloat16).view(-1, 3072)
    return t, meta


def compare(torch, actual, expected, *, relative=.005, absolute=.02):
    a, b = actual.cpu().float(), expected.float()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Non-finite output or shape mismatch")
    error = (a-b).abs()
    maximum = float(error.max())
    ratio = float((error.norm(dim=-1)/b.norm(dim=-1).clamp_min(1.e-12)).max())
    if ratio > relative or maximum > absolute*float(b.abs().max()):
        raise ValueError(f"Error at flat index {int(error.argmax())}, max={maximum}, relative L2={ratio}")
    return dict(max_abs=maximum, relative_l2=ratio, words=a.numel())


def recurrence(torch, t):
    from cdna2.mistral5_cpu import gdp_step
    state = t["initial"]
    snapshots, ys = [], []
    for i in range(4):
        y, state = gdp_step(state, *(t[k][i] for k in ("q", "k", "v", "beta", "decay")))
        snapshots.append(state)
        ys.append(y)
    return torch.stack(snapshots), torch.stack(ys)


def host_checks(torch, t):
    from cdna2 import mistral5_cpu as cpu
    x = cpu.mx_input(t["mx"])
    compare(torch, x, t["quantized"], relative=0, absolute=0)
    scale = (t["scales"].int() << 23).view(torch.float32)
    w = t["raw"].view(cpu.FP8).float()*scale.repeat_interleave(32, -1)
    project = (x.float() @ w.T).to(cpu.BF)
    ids = torch.arange(10, dtype=torch.int32)[None]
    slots = cpu.expert_slots(t["a"], ids, list(range(10)), (t["up"], t["us"]), (t["down"], t["ds"]), 16.)
    mixed = (slots.float()*t["gains"][..., None]).sum(1).to(cpu.BF)
    snapshots, y = recurrence(torch, t)
    scores, winners = [], []
    for hidden in t["hidden"]:
        row = torch.cat([chunk.float() @ hidden.float() for chunk in t["head"].split(2048)])
        scores.append(row.max())
        winners.append(int(row.argmax()))
    if winners != WINNERS:
        raise ValueError("Changed CPU vocabulary winners")
    return dict(mxfp8=compare(torch, project, t["projection"]),
                experts=[compare(torch, slots, t["slots"]), compare(torch, mixed, t["mixed"])],
                recurrent=[compare(torch, snapshots, t["snapshots"]), compare(torch, y, t["outputs"])],
                vocabulary=dict(winners=winners, scores=compare(torch, torch.stack(scores), t["scores"])))


def measure(torch, launch, check):
    launch()
    torch.cuda.synchronize()
    metrics = check()
    samples = components.timed(torch, launch)
    if len(samples) != 7 or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError("Invalid device timers")
    if check() != metrics:
        raise ValueError("Changed result after timing")
    return dict(check=metrics, event_ms=samples, median_ms=statistics.median(samples))


def mxfp8(torch, t):
    from cdna2 import mistral5_launch as kernels
    x, w, scales = [t[k].cuda() for k in ("mx", "raw", "scales")]
    scratch, out = torch.empty_like(x), torch.empty_like(t["projection"], device="cuda")
    results = {}
    for mode in ("lookup", "trunc_signed"):
        def launch():
            kernels.linear(x, w, scales, out, mode, scratch=scratch)

        def check():
            compare(torch, scratch, t["quantized"], relative=0, absolute=0)
            return compare(torch, out, t["projection"])

        results[mode] = measure(torch, launch, check)
        if mode == "lookup":
            control = out.clone()
        elif not torch.equal(control, out):
            raise ValueError("MXFP8 decoder disagreement")
    return results


def experts(torch, t):
    from cdna2 import mistral5_launch as kernels
    up, us, down, ds, table = [t[k].cuda() for k in ("up", "us", "down", "ds", "table")]
    results = {}
    for rows in (1, 2, 4, 16, 256):
        # Repeated rows test each dispatch with a fixed, known route and output.
        host_ids = torch.arange(10, dtype=torch.int32).repeat(rows, 1)
        ids = host_ids.cuda()
        x, gains = [t[k].repeat(rows, 1).cuda() for k in ("a", "gains")]
        routing = None
        if rows > 4:
            bm = mistral5.schedule(4096, 768, "packed", rows, experts=10, repeat=10)["BM"]
            routing = tuple(torch.tensor(v, dtype=torch.int32, device="cuda")
                            for v in mistral5.route_tiles(host_ids.flatten().tolist(), 10, bm))
        scratch = [torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
                   for n, k in ((rows, 768), (10*rows, 4096), (10*rows, 4096), (10*rows, 768))]
        out = torch.empty_like(x)

        def launch():
            kernels.expert_block(x, ids, gains, (up, us), (down, ds), table, scratch, out, routing=routing)

        def check():
            return [compare(torch, scratch[-1].view(rows, 10, 768), t["slots"].expand(rows, -1, -1)),
                    compare(torch, out, t["mixed"].expand(rows, -1))]

        results[str(rows)] = measure(torch, launch, check)
    return results


def recurrent(torch, t):
    from cdna2 import mistral5_launch as kernels
    inputs = [t[key].cuda() for key in ("q", "k", "v", "beta", "decay")]
    state = t["initial"].cuda()
    history, y = [torch.empty_like(t[key], device="cuda") for key in ("snapshots", "outputs")]
    results = {}
    for width in (1, 2, 4):
        def launch():
            kernels.recurrent(*(a[:width] for a in inputs), state, history[:width], y[:width])

        def check():
            torch.testing.assert_close(history[:width].cpu(), t["snapshots"][:width], rtol=1.e-5, atol=2.e-6)
            return [compare(torch, history[:width], t["snapshots"][:width]),
                    compare(torch, y[:width], t["outputs"][:width])]

        results[str(width)] = measure(torch, launch, check)
    return results


def vocabulary(torch, t):
    from cdna2 import mistral5_vocab_ops as head
    x, w = t["hidden"].cuda(), t["head"].cuda()
    buffers = [(torch.empty((3, n), dtype=torch.float32, device="cuda"),
                torch.empty((3, n), dtype=torch.int32, device="cuda")) for n in (16384, 64, 1)]

    def launch():
        head.launch(x, w, 0, buffers)

    def check():
        scores, ids = buffers[-1]
        if ids.flatten().tolist() != WINNERS:
            raise ValueError("Full-vocabulary token disagreement")
        torch.testing.assert_close(scores.flatten().cpu(), t["scores"], rtol=1.e-4, atol=1.e-4)
        return dict(winners=WINNERS, scores=compare(torch, scores.flatten(), t["scores"]))

    return measure(torch, launch, check)


def audit(output):
    """Only the four complete device receipts can advance the hardware plan."""
    path = output/"summary.json"
    if (output/"summary.sha256").read_text().strip() != sha(path)+"  summary.json":
        raise ValueError("Changed Nano results")
    result = read(path)
    jobs = result.get("jobs", {})
    if (result.get("status") != "complete" or result.get("device_execution") is not True
            or (result.get("triton"), result.get("triton_distribution")) != ROCM_TRITON
            or result.get("image") != runtime()["stock_image"]
            or result.get("inputs") != INPUTS or result.get("acceptance_measured") is not False
            or result.get("revision") != read(DATA/"mistral5-nano-full.lock.json")["revision"]
            or set(jobs) != set(LIMITS) or set(jobs["experts"]) != {"1", "2", "4", "16", "256"}
            or set(jobs["mxfp8"]) != {"lookup", "trunc_signed"} or set(jobs["recurrent"]) != {"1", "2", "4"}
            or jobs["vocabulary"].get("check", {}).get("winners") != WINNERS):
        raise ValueError("Require complete Nano device evidence")
    for record in [*jobs["experts"].values(), *jobs["recurrent"].values(),
                   *jobs["mxfp8"].values(), jobs["vocabulary"]]:
        samples = record.get("event_ms", [])
        if (not record.get("check") or len(samples) != 7 or not all(math.isfinite(x) and x > 0 for x in samples)
                or record.get("median_ms") != statistics.median(samples)):
            raise ValueError("Incomplete Nano measurement")
    return result


def run(args):
    live = args.mode == "device"
    report = dict(device_execution=live, inputs=INPUTS, status="running", jobs={}, serving=False,
                  acceptance_measured=False, image=runtime()["stock_image"])
    if live:
        if (os.name != "posix" or os.environ.get("ROCR_VISIBLE_DEVICES") != "0"
                or os.environ.get("TRITON_INTERPRET", "0") != "0" or os.environ.get("HF_HUB_OFFLINE") != "1"):
            raise ValueError("Expected the offline single-device environment")
        cutoff = deadline(args.start, args.end, time.time())
        report["mini_status"] = parent_status(args)
        torch, devices = components.gpu()
        if len(devices) != 1 or "MI210" not in devices[0]["name"]:
            raise ValueError("Expected one MI210")
        report.update(device=devices[0], mini_summary_sha256=args.summary_sha256, start=args.start, end=args.end,
                      vllm=check_version(), **check_triton())
    else:
        import torch
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    summary = args.output/"summary.json"
    try:
        with torch.inference_mode():
            t, meta = load_inputs(torch, args.inputs, args.head)
            report.update(revision=meta["revision"], torch=torch.__version__)
            if not live:
                report["jobs"] = host_checks(torch, t)
            else:
                deadline(args.start, args.end, time.time())
                torch.cuda.reset_peak_memory_stats()
                for job, fn in (("mxfp8", mxfp8), ("experts", experts), ("recurrent", recurrent),
                                ("vocabulary", vocabulary)):
                    report["current"] = job
                    save(summary, report)
                    start = time.time()
                    if start+LIMITS[job] >= cutoff:
                        raise TimeoutError("Insufficient remaining time")
                    with timer(LIMITS[job]):
                        result = fn(torch, t)
                        torch.cuda.synchronize()
                    if time.time() >= start+LIMITS[job]:
                        raise TimeoutError("Late device result")
                    report["jobs"][job] = result
                report.pop("current")
                report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["status"] = "complete" if live else "rehearsed"
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        save(summary, report)
        atomic(args.output/"summary.sha256", sha(summary)+"  summary.json\n")
    if live:
        audit(args.output)
    print(report["status"], list(report["jobs"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("rehearse", "device"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("inputs", type=Path)
        cmd.add_argument("head", type=Path)
        cmd.add_argument("output", type=Path)
        if mode == "device":
            cmd.add_argument("--start", type=float, required=True)
            cmd.add_argument("--end", type=float, required=True)
            cmd.add_argument("--mini", type=Path, required=True)
            cmd.add_argument("--summary-sha256", required=True)
            cmd.add_argument("--independent-after-mini-failure", action="store_true")
    run(cli.parse_args())
