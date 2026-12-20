"""Check a Mini layer probe and replay matching fixed inputs on the same MI210."""

import argparse
import math
from pathlib import Path

from vllm_cdna2.cli import bench
from vllm_cdna2.io import read, rows, save
from vllm_cdna2.models.inkling2_mini import layer_probe


def scores(result):
    generated, stream = result["generated"], result["stream"]
    ids = generated["token_ids"]
    checks = result["checks"]
    if not (
        len(ids) == len(generated["logprobs"]) == len(checks) == 16
        and stream["status"] == "pass"
        and stream["output_token_ids"] == ids
        and generated["prompt_token_ids"] == stream["prompt_token_ids"] == list(range(2, 130))
    ):
        raise ValueError("Incomplete Mini trace or stream mismatch")
    bad = []
    for i, (token, lp, check) in enumerate(zip(ids, generated["logprobs"], checks, strict=True), 1):
        gap = abs(check["teacher_logprob"] - lp)
        if (
            check["position"] != i
            or check["token"] != token
            or check["decode_logprob"] != lp
            or not math.isfinite(gap)
            or gap != check["difference"]
        ):
            raise ValueError("Invalid Mini teacher comparison")
        if gap >= 0.02 or check["teacher_top"] != token:
            bad.append(i)
    return bad


def replay(op, torch, tensors, position, side, device):
    """Feed the same logical history to every launch, independent of upstream drift."""
    j = position - 2
    length = 129 + j
    heads, kv_heads, dim, page = 24, 8, 128, 64

    def get(name):
        return tensors[name][side][j].to(device)

    def cache(name):
        data = get(name).reshape(144, kv_heads, dim)
        padded = data.new_zeros(3, page, kv_heads, dim)
        padded.view(-1, kv_heads, dim)[:length] = data[:length]
        return padded

    def idx(data):
        return torch.tensor(data, dtype=torch.int32, device=device)

    q = get("q").reshape(1, heads, dim)
    gate = get("gate").reshape(1, heads * dim)
    sinks = get("sinks").reshape(1, heads)
    bias = q.new_zeros((129, heads, 1280))
    bias[0, :, 1024:1168] = get("relative_bias").reshape(heads, 144)
    common = (q, cache("key"), cache("value"), bias, gate, sinks)
    args = dict(
        block_table=idx([[0, 1, 2]]),
        cache_seqlens=idx([length]),
        cu_seqlens_q=idx([0, 1]),
        num_actual_tokens=1,
        softmax_scale=dim**-0.5,
    )
    ref = get("gated_output").view(torch.int16)
    changed = {}
    for size in (1, 144):
        out = torch.empty_like(gate)
        op.gated_rel_attention(*common, out, **args, max_seqlen_q=size, window=-1)
        changed[f"teacher_{size}"] = int((ref != out[0].view(torch.int16)).sum())
    for splits in (1, 13, 17):
        out = torch.empty_like(gate)
        op.rel_decode_attention(*common, out, **args, max_query_len=1, is_local=False, num_splits=splits)
        changed[f"decode_{splits}"] = int((ref != out[0].view(torch.int16)).sum())
    return changed


def convolution_history(torch, path):
    """Rebuild layer 5's static BF16 history and isolate each lag on fixed inputs."""

    def load(stage):
        return torch.load(path / f"5-0-{stage}.pt", map_location="cpu", weights_only=True)

    def changes(a, b):
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError("Invalid convolution comparison")
        return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())

    sides = ("decode", "teacher")
    x, taps, rounded = (load(name) for name in ("conv_x", "taps", "rounded"))
    width = x["decode"].shape[1]
    weights = taps["decode"][0].reshape(width, -1)
    count = weights.shape[1]
    if count != 4 or not all(torch.equal(weights.flatten().expand(15, -1), taps[s]) for s in sides):
        raise ValueError("Missing or changed Mini static taps")
    history = [load(f"history_{lag}") for lag in range(count)]
    misses = {
        s: [changes(h[s][lag:], x[s][: 15 - lag].bfloat16()) for lag, h in enumerate(history)] for s in sides
    }

    def replay(side, j, substitute=None):
        acc = torch.zeros(width, dtype=torch.float32)
        for i in range(count):
            lag = count - 1 - i
            source = "teacher" if lag == substitute else side
            acc = torch.addcmul(acc, history[lag][source][j].float(), weights[:, i])
        return ((acc + x[side][j].bfloat16().float()) * ((count + 1) ** -0.5)).bfloat16()

    positions = {}
    for position in (2, 5, 6):
        j = position - 2
        positions[str(position)] = dict(
            history=[changes(h["decode"][j], h["teacher"][j]) for h in history],
            replay_misses=[changes(replay(s, j), rounded[s][j]) for s in sides],
            substitution_residuals=[
                changes(replay("decode", j, lag), rounded["teacher"][j]) for lag in range(count)
            ],
        )
    return dict(cache_misses=misses, positions=positions)


def main():
    import torch

    from vllm_cdna2.kernels.common.attention import attention as op

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    path = parser.parse_args().trace
    config = read(path / "config.json")
    dispatch = read(path / "dispatch.json")
    if (
        not getattr(op, "MINI_PARITY", False)
        or config["build_sha256"] != bench.build_identity()["build_sha256"]
        or "MI210" not in torch.cuda.get_device_name()
        or torch.cuda.device_count() != 1
        or config["prefix_cache"]
        or config["tp"] != 1
        or not config["layer_diagnostic"]
        or (config["mode"] == "decode-graph" and not dispatch["graph_replay_verified"])
    ):
        raise ValueError("Need a matching Mini parity trace and one MI210")
    first = layer_probe.summarise(rows(path / "layers.jsonl"))
    bad = scores(read(path / "result.json"))
    fixed, partials = {}, {}
    for layer, prefix in ((0, "split"), (5, "split5")):
        diff = read(path / f"{prefix}-differences.json")
        if set(diff) != {"partial", "log2_lse"} or any(len(v) != 15 for v in diff.values()):
            raise ValueError("Incomplete split comparison")
        partials[layer] = diff
        tensors = {
            name: torch.load(path / f"{layer}-0-{name}.pt", map_location="cpu", weights_only=True)
            for name in ("q", "key", "value", "gate", "sinks", "relative_bias", "gated_output")
        }
        for side in ("decode", "teacher"):
            for position in (2, 5, 6):
                key = f"{layer}-{side}-{position}"
                fixed[key] = replay(op, torch, tensors, position, side, "cuda")
    history = convolution_history(torch, path)
    history_ok = not any(any(v) for v in history["cache_misses"].values()) and not any(
        any(r["replay_misses"]) for r in history["positions"].values()
    )
    matched = not any(any(row.values()) for row in fixed.values())
    exact = not any(any(values) for row in partials.values() for values in row.values())
    report = dict(
        diagnostic=True,
        build=config["build_sha256"],
        score_failures=bad,
        first=first,
        fixed_input_changes=fixed,
        fixed_input_match=matched,
        partial_changes=partials,
        exact_live_partials=exact,
        convolution_history=history,
        passed=not bad and matched and exact and history_ok,
    )
    save(path / "parity.json", report)
    if not report["passed"]:
        raise ValueError("Inspect parity.json, detail.jsonl and first.json before proceeding")


if __name__ == "__main__":
    main()
