"""Single-device Mini dispatch and worker probes. Launch in a verified offline image."""

import argparse
import os
import time
from pathlib import Path
from unittest.mock import Mock, patch

if __package__:
    from .mi210_queue import require
else:
    from mi210_queue import require

OPS = (
    "rel_attention",
    "rel_decode_attention",
    "plan_decode_attention",
    "plan_target_decode_attention",
    "gated_rel_attention",
    "gate_sink",
    "block_decode_attention",
    "compute_log_scaling_tau",
)
ORDERS = (("default", "untuned"), ("untuned", "default"))


def exercise(torch, calls, tuned):
    def zeros(*shape):
        return torch.zeros(shape, device="cuda", dtype=torch.bfloat16)

    def index(x):
        return torch.tensor(x, device="cuda", dtype=torch.int32)

    # A single visible key with value one gives probability one and log mass zero.
    q = zeros(1, 24, 128)
    k = zeros(1, 16, 8, 128)
    v = torch.ones_like(k)
    bias = zeros(129, 24, 1280)
    gate, sink = zeros(1, 3072), zeros(1, 24)
    args = dict(block_table=index([[0]]), cache_seqlens=index([1]), cu_seqlens_q=index([0, 1]))
    raw = torch.full_like(q, torch.nan, dtype=torch.float32)
    lse = torch.full((24, 1), torch.nan, device="cuda")
    scale = 128**-0.5
    calls["rel_attention"](
        q, k, v, **args, sheared_bias=bias, softmax_scale=scale, window=-1, max_seqlen_q=1, out=raw, lse=lse
    )
    torch.testing.assert_close(raw, torch.ones_like(raw))
    torch.testing.assert_close(lse, torch.zeros_like(lse))
    splits = calls["plan_decode_attention"](False, 1, 1, 24, 8, 1024)
    require(splits > 0, "No decode plan")
    target = calls["plan_target_decode_attention"](False, 1, 1, 24, 8, 1024)
    require(target == (splits if tuned else 0), "Stale target attention plan")
    for name in ("gate_sink", "gated_rel_attention", "rel_decode_attention", "block_decode_attention"):
        y = torch.full_like(gate, torch.nan)
        if name == "gate_sink":
            calls[name](raw, gate, lse.T, sink, y)
        elif name == "block_decode_attention":
            calls[name](q, k, v, y, **args, block=1, window=-1, num_splits=1)
        else:
            options = (
                dict(max_seqlen_q=1, window=-1)
                if name == "gated_rel_attention"
                else dict(max_query_len=1, is_local=False, num_splits=splits)
            )
            calls[name](
                q, k, v, bias, gate, sink, y, **args, **options, softmax_scale=scale, num_actual_tokens=1
            )
        torch.testing.assert_close(y, torch.full_like(y, 1 if name == "block_decode_attention" else 0.25))
    tau = calls["compute_log_scaling_tau"](index([0, 1, 3]), 2, 0.5)
    torch.testing.assert_close(tau, 1 + 0.5 * torch.log(index([1, 1, 2]).float()))


def switches(torch, attention, runtime):
    calls = {key: getattr(attention, key) for key in OPS}
    for first, second in ORDERS:
        for profile in (first, second, first):
            os.environ["VLLM_CDNA2_PROFILE"] = profile
            tuned = profile == "default"
            require(
                runtime.linear_settings().get((0, 8600, 2304)) == ((32, 2, False) if tuned else None),
                "Stale linear settings",
            )
            reader = attention.attention
            require(reader.__name__.split(".")[-1] == ("parity" if tuned else "untuned"), "Stale reader")
            with patch.multiple(reader, **{name: Mock(wraps=getattr(reader, name)) for name in OPS}):
                exercise(torch, calls, tuned)
                require(all(getattr(reader, name).called for name in OPS), "Dispatch mismatch")
            print("Verified", profile, reader.__name__, len(calls), flush=True)


def arm_fits(work_end, now):
    if work_end is None:
        return True
    require(now < work_end, "Deadline")
    return work_end - now >= 420


def workers(model, out, work_end=None):
    from vllm_cdna2 import catalog, runtime
    from vllm_cdna2.io import save
    from vllm_cdna2.models.mistral5_nano import mini_4k

    out.mkdir()
    identity = mini_4k.check(model)
    results = []
    failures = []
    for i, order in enumerate(ORDERS):
        for name in order:
            now = int(time.time())
            if not arm_fits(work_end, now):
                save(
                    out / "result.json",
                    dict(stage="overrun", next_arm=f"{i}-{name}", at=now, failures=failures),
                )
                return 75
            os.environ["VLLM_CDNA2_PROFILE"] = name
            profile = runtime.profile()
            require(profile.tuned == (name == "default") and profile.fusion is None, "Wrong profile")
            path = out / f"{i}-{name}"
            try:
                result = mini_4k.probe(model, path)
            except ValueError as exc:
                if (
                    str(exc) not in ("Mini stream or teacher drift", "Mini batch or chunk drift")
                    or not (path / "result.json").is_file()
                ):
                    raise
                failures.append([path.name, str(exc)])
            else:
                results.append(result)
            require(catalog.checkpoint_identity(model) == identity, "Changed checkpoint")
            save(out / "progress.json", dict(arm=path.name, failures=failures))
    for index, result in enumerate(results[1:], 1):
        try:
            mini_4k.compare(results[0], result)
        except ValueError as exc:
            if str(exc) != "Mini default/untuned drift":
                raise
            failures.append([f"comparison-{index}", str(exc)])
    save(
        out / "result.json",
        dict(stage="rejected" if failures else "complete", failures=failures, identity=identity),
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--approved", required=True, choices=["switches", "workers"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--work-end", type=int)
    args = parser.parse_args()
    from vllm_cdna2 import runtime
    from vllm_cdna2.models.inkling2_mini.components import gpu

    runtime.check_version()
    torch, devices = gpu()
    require(len(devices) == 1 and "MI210" in torch.cuda.get_device_name(0), "Expected one MI210")
    if args.approved == "switches":
        from vllm_cdna2.kernels.common import attention

        switches(torch, attention, runtime)
    else:
        require(args.out and args.out.name == os.environ.get("MINI_SESSION_ID"), "Wrong session")
        return workers(Path("/models"), args.out, args.work_end)


if __name__ == "__main__":
    raise SystemExit(main())
