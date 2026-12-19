"""Optional Small and Ergo checks after Mini. No provisioning or serving."""
import argparse
from contextlib import contextmanager, nullcontext
import math
import os
import re
from pathlib import Path
import signal
import time
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from cdna2 import components, expert_gpu, packed_probe
from cdna2.io import atomic, read, rows, save, sha
from cdna2.layouts import ERGO, SMALL
from cdna2.models import ROOT
from cdna2.plan import make_queue
from cdna2.runtime import check_version, runtime, verified_site
from cdna2.sample_checks import prefixes
from cdna2.stage import check_tree
from scripts.mi210 import component_tiny


FORMATS = {"small-nvfp4": (SMALL, "nvfp4"), "small-mxfp8": (SMALL, "mxfp8"),
           "ergo-mxfp4": (ERGO, "mxfp4")}
LIMITS = {**dict.fromkeys(FORMATS, 480), "tiny-ergo": 360}
RESERVE = 75 * 60
SAMPLE_BYTES = 2290984
MINI_MANIFESTS = {
    "fdd53ed1a110bf4ede2bb98a3c08a23ff1babe57c50b56bc6ae5dc8b9f9aa368":
        "6c064aef2ce3f2e8b6df2268b4d398a10707e974faba1cefd09d5b53c80b24a3",
    # Approved file identities map to the corresponding plan digest. These
    # pins do not authorize a launch or replace the supervisor's full audit.
    "e30bd54a862db66e33fd31832346061400cc14cca916c4432b58c22af67d6e64":
        "6c064aef2ce3f2e8b6df2268b4d398a10707e974faba1cefd09d5b53c80b24a3",
    "9d9618848bdc60a41a0298ec679b561e7a98ff2edf118d7c9cc98dba458725bb":
        "d8eee294f4cf795494ed85198f3687ac9528e61413e3a8ad0d738a45a6e89cd8",
    "049c4c326bbba411aa42ac3d32b8f8c8e7c7aa8450510ecf1aa5ef09581fe05a":
        "67c9cdc3ce9ffcb4b8447111c0b34ad4cac2cb7984c165c6c4d7a31b32c6866b",
    "608bd0166be86fe021c1fbd71bad4e8da19a1194b8d5e8ef4d00525ae15e2467":
        "6a431e59672fc93f990d7eba4dacebf82a1db577a723d7c52b4475d504e81174",
    "400d21b2eb49706045a3af1f767032473e9f40a7751d8916ceaf128a45f46632":
        "6c064aef2ce3f2e8b6df2268b4d398a10707e974faba1cefd09d5b53c80b24a3",
}


def freeze(stock, output):
    """Ship only the stock build and these two entry points. Inputs stay separate."""
    site = stock/"site"
    site_id = verified_site(site)
    check_tree(site/"cdna2_inkling", "stock")
    build = read(stock/"build.json")
    files = {"stock/build.json": stock/"build.json", "stock/"+build["wheel"]: stock/build["wheel"]}
    for path in site.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            files["stock/site/"+path.relative_to(site).as_posix()] = path
    for path in (Path(__file__), Path(component_tiny.__file__)):
        files["scripts/mi210/"+path.name] = path
    output.mkdir(parents=True)
    archive = output/"components.zip"
    with ZipFile(archive, "x") as z:
        for name, path in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    checksum = sha(archive)
    atomic(output/"components.zip.sha256", checksum+"  components.zip\n")
    print("archive", checksum, "site", site_id, "image", runtime()["stock_image"])


def mini_ready(summary, expected):
    if sha(summary) != expected:
        raise ValueError("Changed Mini summary")
    result = read(summary)
    manifest = result.get("manifest_sha256")
    sampler = result.get("long", {}).get("sampler")
    winner = result.get("long", {}).get("winner")
    finalist = result.get("short", {}).get("config")
    passed = [(a.get("stage"), a.get("config")) for a in result.get("attempts", [])
              if a.get("status") == "passed" and re.fullmatch("[0-9a-f]{64}", a.get("result_sha256", ""))]
    required = [("screen", "bf16/greedy"), ("finalist", finalist), ("long", f"bf16/{sampler}")]
    if (result.get("synthetic") is not False or result.get("status") != "complete" or
            manifest not in MINI_MANIFESTS or MINI_MANIFESTS[manifest] != result.get("plan_sha256") or
            sampler not in ("greedy", "probabilistic") or winner not in ("bf16", "int8") or
            finalist not in (f"bf16/{sampler}", f"int8/{sampler}") or
            ("long", f"{winner}/{sampler}") not in passed or
            [pair for pair in passed if pair in required] != required):
        raise ValueError("Require the completed device study including BF16 256K")


def parent_status(args):
    """The supervisor may explicitly isolate an unsuccessful Mini study on a healthy host."""
    if not getattr(args, "independent_after_mini_failure", False):
        mini_ready(args.mini, args.summary_sha256)
        return "complete"
    if sha(args.mini) != args.summary_sha256:
        raise ValueError("Changed Mini failure record")
    record = read(args.mini)
    if (record.get("status") != "paused" or record.get("scope") != "mini"
            or record.get("host_healthy_idle") is not True or record.get("synthetic") is not False
            or not re.fullmatch("[0-9a-f]{64}", record.get("evidence_sha256", ""))):
        raise ValueError("Expected a reviewed Mini-specific failure")
    return "paused"


def check_projections(cases, model, fmt, device):
    variants = {"control", "direct", "lookup"} if device else {"torch"}
    if device and fmt == "nvfp4":
        variants.add("packed")
    if [case["down"] for case in cases] != [False, True]:
        raise ValueError("Missing up or down projection")
    dimensions = ((4096, 8192), (8192, 4096)) if model == ERGO else ((4608, 4608), (4608, 2304))
    for case, size in zip(cases, dimensions, strict=True):
        if ((case["model"], case["fmt"]) != (model, fmt) or set(case["checks"]) != variants
                or (case["n"], case["k"]) != size
                or any(r["different"] or r["values"] != 16 * case["n"] for r in case["checks"].values())):
            raise ValueError("Incomplete or mismatched packed projection")


def expert_job(torch, job, out, samples, device):
    model, fmt = FORMATS[job]
    trial, = [t for t in make_queue({"gpu_ids": [0]}) if t["kind"] == "experts"
              and (t["model"], t["format"]) == (model, fmt)]
    summary = dict(model=model, revision=trial["revision"], format=fmt)
    if device:
        grouped, official = out/"grouped", out/"official"
        grouped.mkdir()
        official.mkdir()
        expert_gpu.screen(torch, trial, grouped)
        checks = rows(grouped/"accuracy.jsonl")
        if len(checks) != (65 if model == ERGO else 35) or any(r["verdict"] != "pass" for r in checks):
            raise ValueError("Incomplete routed controls")
        summary["grouped_checks"] = len(checks)
        # The existing device screen uses the verified read-only /samples mount.
        result = components.official_components(torch, dict(trial, sample_cap_bytes=SAMPLE_BYTES), official)
        checks = rows(official/"accuracy.jsonl")
        if result["verdict"] != "provisional" or any(r["verdict"] != "pass" for r in checks):
            raise ValueError("Checkpoint row mismatch")
        records = [r["source"] for r in checks]
    else:
        records = [r for r in prefixes(samples, SAMPLE_BYTES)
                   if (r["model"], r["format"]) == (model, fmt)]
    if (len(records) != 2 or len({r["tensor"] for r in records}) != 2
            or any((r["model"], r["format"]) != (model, fmt) for r in records)
            or sum(r["rows"] for r in records) != {"nvfp4": 84, "mxfp8": 42, "mxfp4": 48}[fmt]):
        raise ValueError("Incomplete expert-zero checkpoint samples")
    summary["checkpoint_rows"] = sum(r["rows"] for r in records)
    cases = []
    for down in (False, True):
        cases.append(packed_probe.case(torch, model, fmt, down, "cuda:0" if device else "cpu"))
        save(out/"projections.json", cases)
    check_projections(cases, model, fmt, device)
    summary["sparse_values_per_variant"] = sum(16 * case["n"] for case in cases)
    summary["variants"] = sorted(cases[0]["checks"])
    return summary


@contextmanager
def timer(seconds):
    def expired(*_):
        raise TimeoutError("Component time limit exceeded")
    old = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def evidence(path):
    return {p.relative_to(path).as_posix(): sha(p) for p in path.rglob("*.json*")}


def audit(output):
    summary = output/"summary.json"
    if (output/"summary.sha256").read_text().strip() != sha(summary)+"  summary.json":
        raise ValueError("Changed component summary")
    report = read(summary)
    if report["status"] == "complete" and (set(report["jobs"]) != set(LIMITS)
            or any(r["status"] != "passed" for r in report["jobs"].values())):
        raise ValueError("Incomplete component results")
    for job, record in report["jobs"].items():
        if job not in LIMITS or evidence(output/job) != record.get("files", {}):
            raise ValueError("Changed component evidence")
    return report


def schedule(output, report, execute, end, clock=time.time):
    """Numerical failures stay local. Timeouts and runtime faults stop the extension."""
    output.mkdir(parents=True)
    report.update(status="running", jobs={})
    summary = output/"summary.json"
    try:
        for job, limit in LIMITS.items():
            start = clock()
            record = report["jobs"][job] = dict(limit_s=limit)
            if start + limit > end - RESERVE:
                record.update(status="skipped", reason="collection reserve")
                continue
            path = output/job
            path.mkdir()
            record.update(status="running")
            save(summary, report)
            try:
                details = execute(job, path, limit)
                if clock() >= start + limit:
                    raise TimeoutError("Late result")
                record.update(status="passed", details=details)
            except Exception as exc:
                save(path/"failure.json", dict(type=type(exc).__name__, reason=str(exc)))
                record.update(status="timeout" if isinstance(exc, TimeoutError) else "failed",
                              error=type(exc).__name__)
                if not isinstance(exc, ValueError):
                    raise
            finally:
                record["elapsed_s"] = clock() - start
                record["files"] = evidence(path)
                save(summary, report)
        report["status"] = ("complete" if all(r["status"] == "passed" for r in report["jobs"].values())
                            else "partial")
    finally:
        if report["status"] == "running":
            report["status"] = "stopped"
        save(summary, report)
        atomic(output/"summary.sha256", sha(summary)+"  summary.json\n")
    return audit(output)


def run(args):
    device = args.mode == "device"
    site = Path(__file__).resolve().parents[2]/"stock/site"
    if ROOT != site:
        raise ValueError("Use the extracted stock/site on PYTHONPATH")
    report = dict(device_execution=device, serving=False, stock_site=verified_site(site),
                  image=runtime()["stock_image"], qualified=False)
    if device:
        if (os.name != "posix" or os.environ.get("ROCR_VISIBLE_DEVICES") != "0"
                or os.environ.get("TRITON_INTERPRET", "0") != "0" or not math.isfinite(args.end)
                or args.end - time.time() < RESERVE + min(LIMITS.values())):
            raise ValueError("Invalid device environment or insufficient allowance")
        report["mini_status"] = parent_status(args)
        report.update(mini_summary_sha256=args.summary_sha256, vllm=check_version())
        torch, devices = components.gpu()
        if len(devices) != 1 or "MI210" not in devices[0]["name"]:
            raise ValueError("Expected one MI210")
        report["device"] = devices[0]
    else:
        import torch
    torch.set_num_threads(4)
    report["torch"] = torch.__version__

    def execute(job, path, limit):
        with timer(limit) if device else nullcontext(), torch.inference_mode():
            if job == "tiny-ergo":
                return component_tiny.replay(torch, args.tiny, path, device)
            return expert_job(torch, job, path, args.samples, device)

    result = schedule(args.output, report, execute, args.end if device else math.inf)
    print(result["status"], {job: row["status"] for job, row in result["jobs"].items()})
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    pack = commands.add_parser("freeze")
    pack.add_argument("stock", type=Path)
    pack.add_argument("output", type=Path)
    dry = commands.add_parser("rehearse")
    dry.add_argument("samples", type=Path)
    dry.add_argument("tiny", type=Path)
    dry.add_argument("output", type=Path)
    live = commands.add_parser("device")
    live.add_argument("output", type=Path)
    live.add_argument("--end", type=float, required=True, help="Authorised end, UTC epoch seconds")
    live.add_argument("--mini", type=Path, required=True, help="Audited Mini summary")
    live.add_argument("--summary-sha256", required=True)
    live.add_argument("--independent-after-mini-failure", action="store_true")
    live.set_defaults(samples=Path("/samples"), tiny=Path("/tiny/rows.npz"))
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.stock, args.output)
    else:
        run(args)
