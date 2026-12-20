"""Independent parity-only job after a contained primary rejection. No timing."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from mi210_m210 import FLAG, M28, SHA, WIDTHS, emit, fixture, parity, require


def admit(proof, ticket, result, child, cutoff, now):
    require(cutoff - 1040 <= now < cutoff - 440, "Expired diagnostic")
    require(
        proof["run_id"] == child and proof["stop_epoch"] == cutoff and proof["job"] == "diagnostic",
        "Wrong job",
    )
    require(
        proof["ticket_sha256"] == hashlib.sha256(ticket).hexdigest()
        and proof["result_sha256"] == hashlib.sha256(result).hexdigest()
        and proof["released"] is True,
        "Unverified failure",
    )
    source = json.loads(ticket)
    require(
        source["manifest"] == M28 and source["run_id"] == proof["parent"] and child != source["run_id"],
        "Wrong parent",
    )
    # The live controller may announce failure.json before the final result is written.
    failure = json.loads(result)
    require(
        failure["stage"] == "rejected" and failure["arm"] == source["stage"] and failure["manifest"] == M28,
        "Unclassified failure",
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--approved-diagnostic", required=True)
    parser.add_argument("cutoff", type=int)
    args = parser.parse_args()
    proof = json.loads(Path("/proof/admission.json").read_bytes())
    ticket = Path("/proof/repair-request.json").read_bytes()
    result = Path("/proof/result.json").read_bytes()
    admit(proof, ticket, result, args.approved_diagnostic, args.cutoff, time.time())
    require(not any(k.startswith("VLLM_CDNA2_NANO") for k in os.environ), "Inherited Nano flags")
    require(
        os.getenv("TRITON_INTERPRET", "0") == "0" and "vllm_cdna2" not in sys.modules,
        "Inherited implementation",
    )
    (wheel,) = Path(__file__).parent.glob("*.whl")
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == SHA, "Wrong wheel")
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(wheel) as archive:
        archive.extractall(folder)
        sys.path.insert(0, folder)
        import torch

        from vllm_cdna2.models.mistral5_nano import ordered_sigmoid as ordered
        from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix
        from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS

        require(torch.version.hip and torch.cuda.device_count() == 1, "Expected one ROCm device")
        gpu = torch.cuda.get_device_properties(0)
        require("MI210" in gpu.name and gpu.gcnArchName.split(":")[0] == "gfx90a", "Unexpected device")
        os.environ["VLLM_CDNA2_NANO_4K"] = "1"
        try:
            for width in WIDTHS:
                admit(proof, ticket, result, args.approved_diagnostic, args.cutoff, time.time())
                parity(torch, ordered, _mix, OPTS, fixture(torch, width, "cuda"))
                emit(width=width, parity="passed")
            torch.cuda.synchronize()
            admit(proof, ticket, result, args.approved_diagnostic, args.cutoff, time.time())
            emit(status="complete", scope="independent parity only", wheel=SHA)
        finally:
            os.environ[FLAG] = "0"
            os.environ["VLLM_CDNA2_NANO_4K"] = "0"


if __name__ == "__main__":
    main()
