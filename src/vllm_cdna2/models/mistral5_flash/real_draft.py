"""Private Flash MTP replay on verified target hidden rows. No target model execution."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5_flash import replay, verification


def inputs(root, history, manifest):
    report = history / "manifest.json"
    tensor = history / "history.safetensors"
    if sha(report) != manifest:
        raise ValueError("Changed Flash history manifest")
    trace = read(report)
    if sha(tensor) != trace["hidden_sha256"]:
        raise ValueError("Changed Flash hidden rows")
    hidden = load_file(str(tensor), device="cpu")["hidden"]
    cfg, weights, lock = store.load(root, "flash")
    _, target = fixtures.fixture("flash", draft=True)
    replay.validate(trace, hidden, cfg, weights, lock, target)
    return trace, hidden, weights, cfg, lock


def capture(data, output, manifest):
    trace, hidden, weights, cfg, _ = data
    checks = verification.Checks()
    result = verification.verify(trace, hidden, weights, cfg, checks)
    for d, actual in result["depths"].items():
        expected = replay.audit(trace["tokens"], hidden, len(trace["prompt_ids"]), cfg, weights, int(d))
        if any(actual[key] != value for key, value in expected.items()):
            raise ValueError(f"Independent CPU verification failed at depth {d}")
        print(f"Verified CPU depth {d}, rounds {actual['rounds']}", flush=True)
    metadata = {"manifest": manifest, "depths": digest(result["depths"])}
    save_file(checks.values, str(output), metadata=metadata)
    print("Draft reference SHA256", sha(output), flush=True)


def controls(path, expected, manifest):
    if not path or not expected or sha(path) != expected:
        raise ValueError("Expected verified CPU draft controls")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata()
        if not meta or meta.get("manifest") != manifest or not meta.get("depths"):
            raise ValueError("Flash draft controls belong to another history")
    return verification.Checks(load_file(str(path), device="cpu")), meta["depths"]


def run(data, checks, expected, mode):
    trace, hidden, weights, cfg, lock = data
    if mode == "mi210":
        from vllm_cdna2.models.mistral5_flash.ordered import backend

        # The independent draft capture uses the same fixed Linux arithmetic
        # as the target history, regardless of the compute host's BLAS.
        ops = backend("aligned")
        if torch.cuda.mem_get_info()[0] < lock["size"] + (8 << 30):
            raise ValueError("Insufficient Flash draft headroom")
        torch.cuda.reset_peak_memory_stats()
        result = verification.verify(trace, hidden, ops.transfer(weights), cfg, checks, ops=ops)
        report = ops.report()
        calls = report["dispatch"]
        proposed = sum(d["summary"]["proposed"] for d in result["depths"].values())
        if (
            calls["gate"] != proposed
            or calls["attention"] != proposed
            or calls["vocabulary"] != proposed + result["decisions"]
        ):
            raise ValueError("Incomplete real-history Flash dispatch")
        result.update(report)
    elif mode == "cpu":
        result = verification.verify(trace, hidden, weights, cfg, checks)
    else:
        raise ValueError("Unknown draft verification mode")
    if digest(result["depths"]) != expected:
        raise ValueError("Changed verification rounds or fallback counts")
    return dict(
        result,
        mode=mode,
        torch=str(torch.__version__),
        revision=lock["revision"],
        draft=digest(lock),
        frozen_target=True,
        target_execution=False,
        serving=False,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", choices=("capture", "cpu", "mi210"), required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh private output")
    if args.mode == "capture":
        return capture(inputs(args.root, args.history, args.manifest), args.output, args.manifest)
    checks, expected = controls(args.reference, args.sha256, args.manifest)
    data = inputs(args.root, args.history, args.manifest)
    result = run(data, checks, expected, args.mode)
    save(args.output, dict(result, manifest=args.manifest, reference=args.sha256))


if __name__ == "__main__":
    main()
