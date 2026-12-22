"""Untimed Nano writer parity screen for a supervised offline MI210 worker."""

import argparse
import json
import os
import time
from pathlib import Path

from vllm_cdna2.io import read, sha
from vllm_cdna2.models.mistral5_nano import fusion, offline_search


def validate(report):
    if (
        report["evidence"] != "compile_and_interpret"
        or report["target"] != "gfx90a"
        or report["device_execution"] is not False
        or report["sources"] != offline_search.screen()["sources"]
        or report["rejected"]
        or any(
            stats.get("variants") != 12 or stats.get("vgpr", 0) <= 0 for stats in report["resources"].values()
        )
        or set(report["resources"]) != set(fusion.WRITERS)
    ):
        raise ValueError("Require a complete matching CPU screen")
    for rows in (1, 4):
        ranked = offline_search.rank(rows, report["resources"])
        if report["shortlist"][f"c{rows}"] != [r["writer"] for r in ranked[:6]]:
            raise ValueError("Unexpected shortlist")


def fixture(torch, rows, expanded, dtype):
    # Round-to-nearest ties and cancellation with non-dyadic coefficients.
    # The Triton CPU interpreter truncates some stores, so compare the real
    # device with an independent CPU reference for this second fixture.
    index = torch.arange(rows * 3 * 3072).reshape(rows, 3, 3072)
    dense = ((index % 1031 - 516) / 37).bfloat16()
    dense[:, :, :4] = 1
    streams = dense[:, 0].contiguous()[:, None].expand_as(dense) if expanded else dense
    update = ((index[:, 0] % 997 - 500) / 41).to(dtype).contiguous()
    update[:, :4] = torch.tensor([1 / 256, 3 / 256, -1.0, -0.5], dtype=dtype)
    gains = torch.tensor([[1.0, 0.7, -0.325], [1.0, 0.7, 0.49]], dtype=torch.float32)
    return streams, update, gains


def compare(torch, launch, writer, rows, device):
    from vllm_cdna2.models.mistral5_nano.ordered_fp32 import write

    for expanded in (False, True):
        for dtype in (torch.bfloat16, torch.float32):
            streams, update, gains = fixture(torch, rows, expanded, dtype)
            expected = write(streams, update, gains)
            x = streams[:, 0].to(device)[:, None].expand_as(streams) if expanded else streams.to(device)
            u, g = update.to(device), gains.to(device)

            # Bracket each variant with the original unfused operations.
            def control():
                if not torch.equal(write(x, u, g).cpu().view(torch.int16), expected.view(torch.int16)):
                    raise ValueError("Unfused control mismatch")

            control()
            actual = launch(x, u, g, writer=writer).cpu()
            control()
            if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
                raise ValueError("Invalid writer output")
            changed = actual.view(torch.int16) != expected.view(torch.int16)
            if changed.any():
                return dict(
                    expanded=expanded,
                    dtype=str(dtype),
                    words=int(changed.sum()),
                    first=changed.nonzero()[0].tolist(),
                )
    return None


def run(report, wheel, end):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_writer, qualification_worker

    compiler = qualification_worker.check_environment(torch)
    if compiler != report["compiler"] or "MI210" not in torch.cuda.get_device_name(0):
        raise ValueError("Unexpected compiler or device")
    header = dict(scope="synthetic", job="writers", wheel=wheel)
    print(json.dumps(header), flush=True)
    deadline = time.monotonic() + end - time.time()
    for rows in (1, 4):
        for name, writer in fusion.WRITERS.items():
            if min(end - time.time(), deadline - time.monotonic()) < 90:
                print(json.dumps(dict(**header, status="overrun", at=time.time())))
                return 75
            difference = compare(torch, ordered_writer.launch, writer, rows, "cuda")
            print(
                json.dumps(dict(probe=f"c{rows}-{name}", difference=difference, rollback="passed")),
                flush=True,
            )
            if difference:
                print(json.dumps(dict(**header, status="rejected", at=time.time(), rollback="passed")))
                return 1
    print(json.dumps(dict(**header, status="complete", at=time.time(), rollback="passed")))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--approved-synthetic", action="store_true", required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--stop-epoch", type=int, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if (
        os.getenv("VLLM_CDNA2_ENABLE") != "0"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or os.getenv("TRITON_INTERPRET", "0") != "0"
        or not 0 < args.stop_epoch - time.time() <= 600
        or sha(args.wheel) != args.sha256
    ):
        raise ValueError("Require an isolated pinned writer session")
    report = read(args.screen)
    validate(report)
    return run(report, args.sha256, args.stop_epoch)


if __name__ == "__main__":
    raise SystemExit(main())
