"""Single-use standalone synthetic experiments for the follow-up, outside the frozen campaign."""

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

if __package__:
    from .mi210_followup import LIMIT, MODULES, RESERVE, require
else:
    from mi210_followup import LIMIT, MODULES, RESERVE, require


def admit(proof, child, job, stop, now, wheel, driver):
    require(job in MODULES and re.fullmatch(r"[a-z0-9-]{1,48}", child), "Unknown experiment")
    require(
        proof
        == dict(
            scope="standalone",
            child=child,
            job=job,
            start=stop - RESERVE - LIMIT[job],
            cutoff=stop,
            wheel=wheel,
            driver=driver,
        ),
        "Wrong admission",
    )
    require(proof["start"] <= now < stop - RESERVE - 30, "Outside experiment window")


def softmax(screen, check):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_sigmoid as ordered
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix
    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS

    require(torch.version.hip and torch.cuda.device_count() == 1, "Expected one ROCm device")
    gpu = torch.cuda.get_device_properties(0)
    require("MI210" in gpu.name and gpu.gcnArchName.split(":")[0] == "gfx90a", "Expected MI210")
    screen.emit(wheel=screen.SHA, gpu=gpu.name, arch=gpu.gcnArchName, torch=torch.__version__)
    os.environ["VLLM_CDNA2_NANO_4K"] = "1"
    try:
        for width in screen.WIDTHS:
            check()
            screen.parity(torch, ordered, _mix, OPTS, screen.fixture(torch, width, "cuda"))
            screen.emit(width=width, parity="passed")
        torch.cuda.synchronize()
    except screen.WordMismatch:
        torch.cuda.synchronize()
        screen.emit(status="rejected", job="softmax", rollback="passed")
        return False
    finally:
        os.environ["VLLM_CDNA2_NANO_4K"] = os.environ[screen.FLAG] = "0"
    return True


class YieldProbe(Exception):
    """Reached a cooperative checkpoint with too little time for more work."""


def checkpoint(start, deadline, end, now, monotonic):
    require(monotonic < end and start <= now < deadline, "Deadline")
    if min(deadline - now, end - monotonic) < 60:
        raise YieldProbe


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--approved-probe", required=True)
    parser.add_argument("job", choices=MODULES)
    parser.add_argument("cutoff", type=int)
    args = parser.parse_args()
    job = args.job
    require(
        not any(k.startswith("VLLM_CDNA2_NANO") for k in os.environ)
        and os.getenv("VLLM_CDNA2_ENABLE", "0") == "0"
        and os.getenv("TRITON_INTERPRET", "0") == "0"
        and "vllm_cdna2" not in sys.modules,
        "Inherited implementation or flags",
    )
    proof = json.loads(Path("/proof/admission.json").read_bytes())
    screen = importlib.import_module("mi210_" + MODULES[job])
    digest = hashlib.sha256(Path(screen.__file__).read_bytes()).hexdigest()
    admit(proof, args.approved_probe, job, args.cutoff, time.time(), screen.SHA, digest)
    deadline = args.cutoff - RESERVE - 30
    end = time.monotonic() + deadline - time.time()

    def check():
        checkpoint(proof["start"], deadline, end, time.time(), time.monotonic())

    (wheel,) = Path(screen.__file__).parent.glob("*.whl")
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == screen.SHA, "Wrong wheel")
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MAX_JOBS",
        "RAYON_NUM_THREADS",
        "TRITON_BUILD_NUM_THREADS",
    ):
        os.environ[key] = "2"
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(wheel) as package:
            package.extractall(folder)
        sys.path.insert(0, folder)
        manifest = hashlib.sha256(Path("/proof/admission.json").read_bytes()).hexdigest()
        try:
            check()
            if job == "softmax":
                if not softmax(screen, check):
                    return 1
            elif job == "convolution":
                screen.run(check, manifest=manifest)
            else:
                screen.run(check, folder, manifest=manifest)
        except YieldProbe:
            if "torch" in sys.modules:
                import torch

                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
            screen.emit(status="overrun", job=job, wheel=screen.SHA, at=int(time.time()))
            return 75
        require(time.monotonic() < end and time.time() < deadline, "Deadline")
    screen.emit(status="complete", job=job, scope="standalone", wheel=screen.SHA)
    return 0


if __name__ == "__main__":
    sys.exit(main())
