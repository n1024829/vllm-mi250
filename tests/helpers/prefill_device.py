"""Local-only future MI210 component and serial jobs. No implicit execution."""

import argparse
import math
import re
import time
import urllib.request
import uuid
from hashlib import sha256
from pathlib import Path

from vllm_cdna2 import profile, serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.cli import bench
from vllm_cdna2.io import append, rows, save

WORK = ((511, 8), (512, 8), (513, 8), (1024, 128), (3840, 8))
SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")
SAMPLES = 20


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(t):
    import torch

    return sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def equal(torch, a, b, stage):
    require(a.keys() == b.keys(), "missing stage")
    for name in a:
        x, y = a[name], b[name]
        require(
            x.shape == y.shape
            and x.dtype == y.dtype
            and torch.isfinite(x).all()
            and torch.equal(x.view(torch.uint8), y.view(torch.uint8)),
            stage + " " + name,
        )


def compare(torch, call, mutate, fingerprint, solo):
    """Graph equality and timing include align, plan, both projections and epilogues."""
    before = call(False)
    equal(torch, before, call(True), "eager")
    solo(before)
    original = fingerprint()
    graphs, captured = {}, {}
    for arm in ("control", "candidate"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured[arm] = call(arm == "candidate")
        graphs[arm] = graph
    mutate()
    changed = fingerprint()
    require(all(a != b for a, b in zip(original, changed, strict=True)), "unchanged input")
    expected = call(False)
    equal(torch, expected, call(True), "changed eager")
    solo(expected)
    for arm, graph in graphs.items():
        for tensor in captured[arm].values():
            tensor.fill_(float("nan"))
        graph.replay()
        equal(torch, expected, captured[arm], "replay " + arm)
    stages = {k: digest(t) for k, t in expected.items()}
    require(any(digest(t) != stages[k] for k, t in before.items()), "unchanged output")
    times = {arm: [] for arm in graphs}
    for sample in range(SAMPLES):
        for arm in tuple(graphs)[:: 1 if sample % 2 == 0 else -1]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graphs[arm].replay()
            b.record()
            b.synchronize()
            times[arm].append(a.elapsed_time(b))
    return dict(
        initial=original,
        changed=changed,
        stages=stages,
        exact=True,
        isolated=True,
        changed_replay=True,
        samples_ms=times,
    )


def experts(torch, bank, layer, tokens):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from vllm_cdna2.models.inkling2.backend.ops import cdna2 as ops

    def tensors(name):
        key = f"model.llm.layers.{layer}.mlp.experts.{name}_weight"
        return tuple(
            bank.get_tensor(key + suffix).cuda() if layer == 0 or i < 2 else None
            for i, suffix in enumerate(("", "_scale", "_amax", "_outer_scale_denominator"))
        )

    w13, w2 = tensors("w13"), tensors("w2")
    mapping = torch.arange(128, device="cuda", dtype=torch.int32)
    x = torch.randn(tokens, 2304, device="cuda", dtype=torch.bfloat16)
    ids = torch.randn(tokens, 128, device="cuda").topk(8).indices.int().contiguous()
    gamma = torch.randn(tokens, 8, device="cuda").softmax(1) * 8

    def run(pair, n=tokens):
        route = moe_align_block_size(
            ids[:n], 16, 128, mapping, pad_sorted_ids=True, ignore_invalid_experts=True
        )
        width = ops.plan_pairs(route, n * 8) if pair else None
        pairs = ops.project(x[:n], *w13, route, n * 8, 8, widths=width)
        g, u = pairs[:, ::2].float(), pairs[:, 1::2].float()
        sig = g.sigmoid()
        activation = (
            (((4 * (g / 4).tanh()) * sig) * (25 * (u / 25).tanh())) * gamma[:n].reshape(-1, 1)
        ).bfloat16()
        down = ops.project(activation, *w2, route, n * 8, 1, widths=width)
        out = down.view(n, 8, 2304).sum(1, dtype=torch.float32).bfloat16()
        return dict(w13=pairs, activation=activation, w2=down, result=out)

    def mutate():
        x.neg_()
        scores = torch.randn(tokens, 128, device="cuda")
        ids[:, :4] = scores[:, :16].topk(4).indices.int()
        ids[:, 4:] = scores[:, 16:].topk(4).indices.int() + 16
        gamma.copy_(gamma.flip(1))

    def solo(result):
        one = run(False, 1)
        equal(torch, one, {k: result[k][: len(t)] for k, t in one.items()}, "solo")

    evidence = compare(torch, run, mutate, lambda: list(map(digest, (x, ids, gamma))), solo)
    return dict(layer=layer, tokens=tokens, **evidence)


def linear(torch, n, k):
    """Separate projection experiment, no changes to the expert or model arm."""
    from vllm_cdna2.models.inkling2.backend.ops.linear import _k_group_kernel, linear_k_groups

    m = 512
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

    def run(unsplit):
        if not unsplit:
            return dict(result=linear_k_groups(x, w, x.dtype))
        out = x.new_empty((m, n))
        _k_group_kernel[((n + 63) // 64, m // 32, 1)](
            x, w, out, m, n, k, 32, 64, False, num_warps=4, num_stages=1, enable_fp_fusion=False
        )
        return dict(result=out)

    def solo(result):
        equal(
            torch, dict(result=linear_k_groups(x[:1], w, x.dtype)), dict(result=result["result"][:1]), "solo"
        )

    return dict(n=n, k=k, **compare(torch, run, x.neg_, lambda: [digest(x)], solo))


def components(dest, job):
    from safetensors import safe_open

    from vllm_cdna2.models.inkling2_mini.components import gpu

    torch, devices = gpu()
    require(len(devices) == 1 and "MI210" in devices[0]["name"], "expected one MI210")
    torch.manual_seed(20261213)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    results = []
    with torch.cuda.stream(stream):
        if job == "linear":
            for n, k in ((8600, 2304), (6552, 2304), (2304, 3072)):
                results.append(linear(torch, n, k))
        else:
            (name,) = [
                f["name"]
                for f in models()[MINI]["files"]
                if f["name"].startswith("model-") and f["name"].endswith(".safetensors")
            ]
            with safe_open("/model/" + name, framework="pt", device="cpu") as bank:
                for n in (512,) if job == "screen" else (512, 511, 256):
                    for layer in (0, 20):
                        results.append(experts(torch, bank, layer, n))
                        save(dest / "partial.json", results)
    save(
        dest / "receipt.json",
        dict(site=bench.build_identity()["build_sha256"], job=job, device=devices[0], results=results),
    )


def counters(text):
    values = profile.phase_counters(text)
    for src in SOURCES:
        matches = re.findall(
            r'^vllm:prompt_tokens_by_source_total\{[^}]*\bsource="' + src + r'"[^}]*\}\s+(\S+)', text, re.M
        )
        require(len(matches) == 1, "missing or ambiguous prompt token counters")
        values[src] = float(matches[0])
    return values


def snapshot():
    with urllib.request.urlopen(serve.ADDRESS + "/metrics", timeout=10) as response:
        return counters(response.read().decode())


def validate(row, prompt, length):
    n = len(prompt)
    a, b = row["after"], row["before"]
    require([a[key] - b[key] for key in SOURCES] == [n, 0, 0], "cached or wrong fresh input")
    prefill = a["request_prefill_time_sum"] - b["request_prefill_time_sum"]
    require(
        a["request_prefill_time_count"] - b["request_prefill_time_count"] == 1 and 0 < prefill < math.inf,
        "invalid server prefill",
    )
    require(
        row["prompt_token_ids"] == prompt
        and row["input_tokens"] == n
        and row["output_tokens"] == len(row["output_token_ids"]) == length
        and all(type(i) is int and i >= 0 for i in prompt + row["output_token_ids"])
        and row["status"] == "pass"
        and row["error"] is None
        and row["done"] is True
        and row["finish_reason"] == "length"
        and row["first_event_tokens"] == 1
        and 2 <= row["token_events"] <= length
        and row["start"] < row["first"] < row["last"] <= row["end"] < math.inf
        and math.isclose(row["ttft_s"], row["first"] - row["start"])
        and math.isclose(row["tpot_s"] * (length - 1), row["last"] - row["first"]),
        "incomplete stream",
    )
    return prefill


def requests(engine, seed):
    for n, length in WORK:
        prompt = (seed * math.ceil(n / len(seed)))[:n]
        for block in range(-3, 5):
            yield prompt, length, block, f"{engine}-{n}-{block}"


def measure(out, engine, seed):
    for prompt, length, block, case in requests(engine, seed):
        before = snapshot()
        row = serve.stream_request(prompt, length, case)
        row.update(before=before, after=snapshot(), engine=engine, block=block)
        append(out / "streams.jsonl", row)
        validate(row, prompt, length)


def timing(dest, engine):
    trial = dict(
        runtime="plugin",
        tp=1,
        mode="decode-graph",
        prefix_cache=False,
        chunk_budget=512,
        checkpoint="/model",
        model=MINI,
        shape=model_shape(models()[MINI]),
        **bench.build_identity(),
    )
    save(dest / "config.json", trial)
    first = None
    if engine:
        previous = rows(dest.parent / "start0/accuracy.jsonl")
        first = next(r["expected"] for r in previous if r["case"] == "A-vs-AB")
    with serve.serving(trial, dest, engine=engine) as dispatch:
        bench.checks(dest, engine, first, True)
        log = dest / "logs/server.log"
        offset = log.stat().st_size
        seed = serve.prompt_tokens(bench.PROMPTS[engine])
        save(dest / "seed.json", seed)
        measure(dest, engine, seed)
        for _ in range(13):
            counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
            if counts.get("1", 0) >= 8 * sum(length - 1 for _, length in WORK):
                break
            time.sleep(1)
        else:
            raise ValueError("Missing FULL replay counts")
        dispatch.update(
            full_graph_counts=counts,
            graph_replay_verified=True,
            start_id=uuid.uuid4().hex,
            log_offset=offset,
            build_sha256=trial["build_sha256"],
        )
        save(dest / "dispatch.json", dispatch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-mi210", action="store_true", required=True)
    parser.add_argument("job", choices=["screen", "components", "linear", "start0", "start1"])
    args = parser.parse_args()
    output = Path("/results") / args.job
    output.mkdir()
    require(not checkpoint_check(Path("/model"), hash_weights=True), "changed checkpoint")
    if args.job.startswith("start"):
        timing(output, int(args.job[-1]))
    else:
        components(output, args.job)
