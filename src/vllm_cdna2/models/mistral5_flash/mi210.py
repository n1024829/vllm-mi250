"""Offline, single-MI210 Flash MTP screen. Synthetic states cannot measure acceptance."""

import argparse
from pathlib import Path

from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5 import mistral5_store as store


def _error(name, actual, reference):
    import torch

    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError(f"{name} layout mismatch")
    delta = actual.cpu().float() - reference.float()
    relative = float(delta.norm() / reference.float().norm().clamp_min(1e-12))
    peak = float(delta.abs().max())
    if not torch.isfinite(delta).all() or relative > 0.01 or (name == "logits" and peak > 0.1):
        raise ValueError(f"{name} mismatch: relative L2 {relative}, max absolute {peak}")
    return dict(relative_l2=relative, max_abs=peak)


def _feedback(cfg, cpu_weights, candidate, depth, *, ops=None):
    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5 import mistral5_draft as draft
    from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab

    device = candidate["output.weight"].device
    state_device = device if ops is None else ops.state
    head = vocab.logits if ops is None else ops.logits
    backend = cpu if ops is None else ops
    control = draft.inputs(cfg)
    trial = control[0], control[1].to(state_device), None
    results = []
    for position in range(depth):
        expected = draft.prepare(*control, cpu_weights, cfg)
        step = draft.prepare(*trial, candidate, cfg, ops=backend)
        if step[-1].device != state_device or step[-1].tolist() != expected[-1].tolist():
            raise ValueError(f"Draft route mismatch at {position}")
        if ops is not None:
            for name, actual, ref in zip(
                ("kv", "residual", "shared", "shortcut", "gains"), step[:-1], expected[:-1], strict=True
            ):
                delta = (actual.cpu().float() - ref.float()).abs()
                if delta.any():
                    print(
                        f"Draft step {position} {name} changed {int(delta.count_nonzero())} peak {float(delta.max())}",
                        flush=True,
                    )
        scores, hidden, cache = draft.finish(expected, cpu_weights, cfg, head=vocab.logits)
        logits, h, kv = draft.finish(step, candidate, cfg, head=head, ops=backend)
        if (
            logits.device != device
            or h.device != state_device
            or kv.device != state_device
            or len(kv) != position + 1
        ):
            raise ValueError("Unexpected draft device or cache length")
        token, proposed = int(scores.argmax()), int(logits.argmax())
        if proposed != token:
            raise ValueError(f"Draft token mismatch at {position}")
        print(f"Draft step {position}: ordered route and token matched", flush=True)
        results.append(
            dict(
                cache_rows=len(kv),
                routes=step[-1].numel(),
                token=proposed,
                kv=_error("kv", kv, cache),
                hidden=_error(f"hidden step {position}", h, hidden),
                logits=_error("logits", logits, scores),
            )
        )
        # Both paths consume their own predictions, hidden rows and cache.
        control, trial = (token, hidden, cache), (proposed, h, kv)
    return results


def _layers(root, device):
    """Two independent full-width target layers, with the original 512-way gate."""
    import torch

    from vllm_cdna2.models.mistral5 import mistral5 as fixtures
    from vllm_cdna2.models.mistral5 import mistral5_probe as probe
    from vllm_cdna2.models.mistral5 import mistral5_target as target
    from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory
    from vllm_cdna2.models.mistral5_flash import history

    model, lock = fixtures.fixture("flash")
    cfg = model["config"]
    samples = probe.load(root, lock)
    streams = torch.randn(1, 3, cfg["dim"], generator=torch.Generator().manual_seed(512)).bfloat16()
    result = {}
    for layer, kind, moe in ((0, "M", False), (5, "*", True)):
        tensors = probe.sub(samples, f"layers.{layer}.")
        core = {k: v for k, v in tensors.items() if not k.startswith("experts.")}
        experts = {k: v for k, v in tensors.items() if k.startswith("experts.")}
        state = SparseHistory(1, cfg["dsa"]) if moe else None

        def selected(ids, experts=experts):
            if ids != lock["experts"]:
                raise ValueError("Changed Flash target CPU route")
            return experts

        expected, _ = target.block(streams, core, cfg, kind, moe, state, selected)
        trial = {k: v.to(device) for k, v in core.items()}
        # _control verifies the independently computed route before reading
        # any expert weights. Unavailable experts cannot become substitutes.
        route = (lock["experts"], {k: v.to(device) for k, v in experts.items()}) if moe else None
        actual, _ = history._control(streams.to(device), trial, cfg, kind, moe, [] if moe else None, route)
        if actual.device != device:
            raise ValueError("Unexpected Flash layer device")
        result[str(layer)] = dict(
            experts=len(lock["experts"]) if moe else 0,
            bytes_loaded=sum(t.nbytes for t in tensors.values()),
            output=_error("target layer", actual, expected),
        )
    return result


def run(root, *, layers=False, mode="eager"):
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError("Expected one visible ROCm device")
    gpu = torch.cuda.get_device_properties(0)
    if "MI210" not in gpu.name or gpu.gcnArchName.split(":")[0] != "gfx90a":
        raise ValueError("Expected MI210")
    with torch.inference_mode():
        if layers:
            torch.cuda.reset_peak_memory_stats()
            results = _layers(root, torch.device("cuda:0"))
            return dict(
                device=gpu.name,
                torch=str(torch.__version__),
                hip=torch.version.hip,
                layers=results,
                synthetic_hidden=True,
                acceptance_measured=False,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
        cfg, weights, manifest = store.load(root, "flash")
        free, total = torch.cuda.mem_get_info()
        if free < manifest["size"] + (8 << 30):
            raise ValueError("Insufficient draft and temporary workspace")
        torch.cuda.reset_peak_memory_stats()
        ops = None
        if mode == "eager":
            candidate = {key: value.to("cuda:0") for key, value in weights.items()}
        else:
            from vllm_cdna2.models.mistral5_flash.ordered import backend

            ops = backend(mode)
            if mode == "aligned":
                ops.configure_draft()
            candidate = ops.transfer(weights)
        steps = _feedback(cfg, weights, candidate, cfg["mtp"]["depth"], ops=ops)
        # Full-vocabulary control from docs/research/2026-12-19-mistral-5.md.
        # The 1,024-row prefix fixture follows a different trajectory.
        if [step["token"] for step in steps] != [1380, 1110, 1061]:
            raise ValueError("Changed Flash full-vocabulary feedback")
        return dict(
            mode=mode,
            dispatch=ops.report()["dispatch"] if ops else {},
            model=manifest["model"],
            revision=manifest["revision"],
            draft=digest(manifest),
            device=gpu.name,
            torch=str(torch.__version__),
            hip=torch.version.hip,
            total_bytes=total,
            initial_free_bytes=free,
            weight_bytes=manifest["size"],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            vocabulary_rows=len(weights["output.weight"]),
            synthetic_hidden=True,
            acceptance_measured=False,
            steps=steps,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mi210", action="store_true", required=True)
    cli.add_argument(
        "--target-layers",
        action="store_true",
        help="Check isolated target layers 0 and 5 instead of the draft",
    )
    cli.add_argument("--mode", choices=("eager", "ordered", "assisted", "aligned"), default="eager")
    args = cli.parse_args()
    if args.target_layers and args.mode != "eager":
        cli.error("Use stream for ordered target checks")
    if args.output.exists():
        cli.error("Use a fresh private output")
    save(args.output, run(args.root, layers=args.target_layers, mode=args.mode))
