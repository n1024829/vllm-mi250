"""Isolate Mini teacher drift inside an externally supervised offline gfx90a container."""

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

from vllm_cdna2 import catalog, runtime, serve
from vllm_cdna2.io import digest, read, rows, save
from vllm_cdna2.models.inkling2_mini import layer_probe, parity_check
from vllm_cdna2.models.mistral5_nano import mini_4k

# Two orders bracket a single diagnostic change within the stock profile.
ARMS = (
    ("default", False),
    ("untuned", False),
    ("untuned", True),
    ("untuned", False),
    ("default", False),
)
PROFILE = "VLLM_CDNA2_PROFILE"


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def verify_partials(path, profile, unsplit):
    import torch

    counts = {}
    for prefix in ("split", "split5"):
        chunks = torch.load(path / f"{prefix}.pt", map_location="cpu", weights_only=True)
        count = chunks["partial"].shape[1]
        require(
            chunks["partial"].shape == (15, count, 24, 128) and chunks["log2_lse"].shape == (15, count, 24),
            "Invalid Mini split layout",
        )
        masses = chunks["log2_lse"]
        live = torch.isfinite(masses)
        require(
            (live | torch.isneginf(masses)).all()
            and live.any(dim=1).all()
            and torch.isfinite(chunks["partial"][live]).all(),
            "Invalid live Mini attention partials",
        )
        diff = path / f"{prefix}-differences.json"
        if profile == "default":
            require(read(diff) == {"partial": [0] * 15, "log2_lse": [0] * 15}, "Default partial drift")
        else:
            require(not diff.exists() and (count == 1 if unsplit else 1 < count <= 128), "Wrong stock reader")
        counts[prefix] = count
    history = parity_check.convolution_history(torch, path)
    require(
        not any(any(v) for v in history["cache_misses"].values())
        and not any(any(row["replay_misses"]) for row in history["positions"].values()),
        "Convolution replay mismatch",
    )
    return counts, history


def trace(model, path, profile, unsplit, teacher_tile=False):
    # serve.serving starts a fresh process, so neither cached settings nor
    # module bindings in this controller can select a worker's reader.
    previous = os.environ.get(PROFILE)
    os.environ[PROFILE] = profile
    try:
        trial = dict(mini_4k.trial(model), layer_diagnostic=True, unsplit=unsplit, **runtime.build_identity())
        if teacher_tile:
            trial["teacher_tile"] = True
        save(path / "config.json", trial)
        with serve.serving(trial, path) as dispatch:
            (worker,) = dispatch["workers"]
            require(
                worker["rank"] == 0
                and worker["site_sha256"] == trial["build_sha256"]
                and worker["mini_fusion"] is None
                and not worker["fusion_enabled"]
                and ("MI210" in worker["device_name"] or "MI250" in worker["device_name"]),
                "Unexpected Mini worker",
            )
            (path / "compare.ready").touch(exist_ok=False)
            result = serve.decode_consistency(path, list(range(2, 130)))
    finally:
        if previous is None:
            os.environ.pop(PROFILE, None)
        else:
            os.environ[PROFILE] = previous
    bad = parity_check.scores(result)
    require(result["stream_match"], "Mini stream mismatch")
    first = layer_probe.summarise(rows(path / "layers.jsonl"))
    save(path / "first.json", first)
    if teacher_tile:
        from vllm_cdna2.models.inkling2_mini.probe_detail import verify_teacher_tile

        verify_teacher_tile(rows(path / "detail.jsonl"))
    counts, history = verify_partials(path, profile, unsplit)
    return dict(
        profile=profile,
        unsplit=unsplit,
        teacher_tile=teacher_tile,
        bad=bad,
        gaps=[r["difference"] for r in result["checks"]],
        tokens=digest(result["generated"]["token_ids"]),
        checks=digest(result["checks"]),
        first={k: first[k] for k in ("2", "5", "6")},
        partials=counts,
        convolution=history,
    )


def fixed_input(op, torch, tensors, position, side, device, splits):
    """Compare exact bits to the live result AND to a same-input teacher kernel."""
    outputs = {}

    def capture(fn, key, *args, **kwargs):
        out = args[-1]
        out.fill_(float("nan"))
        fn(*args, **kwargs)
        require(torch.isfinite(out).all() and out.dtype == torch.bfloat16, "Invalid gated output")
        outputs[key] = out.view(torch.int16).clone()

    def decode(*args, **kwargs):
        capture(op.rel_decode_attention, kwargs["num_splits"], *args, **kwargs)
        # Include the actual physical split count even if it differs from the
        # three reference probes. Preserve the original replay output.
        if kwargs["num_splits"] == 1 and splits not in (1, 13, 17):
            capture(
                op.rel_decode_attention,
                splits,
                *args[:-1],
                torch.empty_like(args[-1]),
                **dict(kwargs, num_splits=splits),
            )

    # Separate teacher and decode outputs since both include a size of one.
    def teacher(*args, **kwargs):
        capture(op.gated_rel_attention, "teacher_" + str(kwargs["max_seqlen_q"]), *args, **kwargs)

    proxy = SimpleNamespace(gated_rel_attention=teacher, rel_decode_attention=decode)
    live = parity_check.replay(proxy, torch, tensors, position, side, device)
    observed = tensors["gated_output"][side][position - 2].to(device).view(torch.int16)
    live[f"decode_{splits}"] = int((outputs[splits][0] != observed).sum())
    ref = outputs["teacher_144"]
    changes = {str(k): int((v != ref).sum()) for k, v in outputs.items()}
    return dict(against_live=live, against_teacher=changes)


def replay(path):
    import torch

    from vllm_cdna2.kernels.common.attention import parity, untuned

    def load(filename):
        return torch.load(path / filename, map_location="cpu", weights_only=True)

    report = {}
    for layer, prefix in ((0, "split"), (5, "split5")):
        splits = load(prefix + ".pt")["partial"].shape[1]
        require(1 < splits <= 128, "Missing live stock split")
        tensors = {
            name: load(f"{layer}-0-{name}.pt")
            for name in ("q", "key", "value", "gate", "sinks", "relative_bias", "gated_output")
        }
        for side in ("decode", "teacher"):
            for pos in (2, 5, 6):
                report[f"{layer}-{side}-{pos}"] = dict(
                    live_splits=splits,
                    stock=fixed_input(untuned, torch, tensors, pos, side, "cuda", splits),
                    parity=fixed_input(parity, torch, tensors, pos, side, "cuda", splits),
                )
    return report


def run(model, out, work_end, *, teacher_tile=False):
    require(
        out.name == os.getenv("MINI_SESSION_ID")
        and not out.exists()
        and os.getenv("VLLM_CDNA2_ENABLE") == "0"
        and os.getenv("HF_HUB_OFFLINE") == "1"
        and os.getenv(PROFILE, "default") == "default"
        and not any(
            k.startswith("VLLM_CDNA2_") and k not in ("VLLM_CDNA2_ENABLE", PROFILE) for k in os.environ
        )
        and "VLLM_BATCH_INVARIANT" not in os.environ
        and os.getenv("TRITON_INTERPRET", "0") == "0",
        "Require a clean isolated Mini session",
    )
    schedule = ARMS
    if teacher_tile:
        from vllm_cdna2.models.inkling2_mini import probe_detail

        require(hasattr(probe_detail, "verify_teacher_tile"), "Teacher tile requires the R1.1 wheel")
        schedule = ARMS[:3] + (("untuned", True),) + ARMS[3:]
    remaining = work_end - time.time()
    require(0 < remaining <= 3600, "Invalid work window")
    deadline = time.monotonic() + remaining
    out.mkdir()
    arms = []

    def fits(name, reserve):
        now = time.time()
        left = min(work_end - now, deadline - time.monotonic())
        require(left > 0, "Work deadline reached")
        if left < reserve:
            save(out / "result.json", dict(stage="overrun", at=now, next_arm=name, arms=arms))
            return False
        return True

    if not fits("verify", 600):
        return 75
    from vllm_cdna2.models.inkling2_mini.components import gpu

    torch, devices = gpu()
    require(
        len(devices) == 1
        and ("MI210" in torch.cuda.get_device_name(0) or "MI250" in torch.cuda.get_device_name(0))
        and runtime.check_version() == runtime.rocm_build(),
        "Expected one MI210 or MI250 GCD and the locked vLLM build",
    )
    identity = mini_4k.check(model)
    for index, (profile, unsplit) in enumerate(schedule):
        name = f"{index}-{profile}"
        if not fits(name, 600):
            return 75
        save(out / "progress.json", dict(active=name, arms=arms))
        arm = trace(model, out / name, profile, unsplit, teacher_tile and index == 3)
        require(catalog.checkpoint_identity(model) == identity, "Mini checkpoint changed")
        if profile == "default":
            require(not arm["bad"] and (not arms or arm["checks"] == arms[0]["checks"]), "Control drift")
        arms.append(arm)
    if not fits("replay", 180):
        return 75
    save(out / "progress.json", dict(active="replay", arms=arms))
    fixed = replay(out / "1-untuned")
    fits("finish", 0)
    require(arms[1]["checks"] == arms[-2]["checks"], "Unstable untuned control")
    rejected = any(a["bad"] or a["tokens"] != arms[0]["tokens"] for a in arms)
    save(
        out / "result.json",
        dict(
            stage="rejected" if rejected else "complete",
            diagnostic=True,
            identity=identity,
            arms=arms,
            fixed=fixed,
        ),
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--approved-mini-diagnostic", action="store_true", required=True)
    parser.add_argument("--teacher-tile", action="store_true", help="Add R1.1 unsplit teacher geometry probe")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-end", type=int, required=True)
    args = parser.parse_args()
    return run(args.checkpoint, args.output, args.work_end, teacher_tile=args.teacher_tile)


if __name__ == "__main__":
    raise SystemExit(main())
