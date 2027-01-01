"""Measure one installed Nano TP1 arm after parity, using the pinned #91 request loop.

The caller supplies the original nano_profiling module from 27d3e5a and the
verified 64-decision controls. This only measures the two cases in issue #104.
Use a fresh worker per arm. No model or sampling functions are replaced.
"""

import math
import os
from statistics import median

from vllm_cdna2.io import digest, sha
from vllm_cdna2.models.mistral5_nano import layout, performance, qualification, qualification_worker
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano.nano_full import require

RUNNER = "95270a802cc6e5c628cf670a44e3f754d79087fb7129c0b4988b3b4baa3cb868"
PROMPTS = {
    "english": "dce399da7571a2a6912acf842e4b25e10961fe7d3da3e09b3ac1006b767f1128",
    "code": "c1b78c637f6b1e3a8ded3f8ba158805edc71a5f6e3d7a449182ea96a1c429947",
}


def fixture(runner, case):
    prompt, info = runner.workload_prompt("short-" + case)
    require(
        prompt == nf.CASES[case][1]
        and digest(prompt) == PROMPTS[case] == info["prompt_digest"]
        and info["prompt_length"] == len(prompt)
        and info["cap"] == 64
        and info["ignore_eos"] is False,
        "Changed short fixture",
    )
    return prompt


# The separate scored M worker from #104/#324. Keep measure() target-only.
NATIVE_ENV = {
    "VLLM_CDNA2_ENABLE": "1",
    "VLLM_CDNA2_PROFILE": "default",
    "VLLM_CDNA2_NANO": "1",
    "VLLM_CDNA2_NANO_4K": "1",
    "VLLM_CDNA2_NANO_INDEX": "scalar",
    "VLLM_CDNA2_NANO_GRAPH_4K": "0",
    "VLLM_CDNA2_NANO_PREFILL_4K": "0",
    "VLLM_CDNA2_NANO_MTP_GRAPH": "1",
    "VLLM_CDNA2_NANO_MTP_BATCH_GDP": "1",
}


def native_settings(model):
    """Call after checkpoint admission, before constructing the isolated M worker."""
    flags = {k: v for k, v in os.environ.items() if k.startswith("VLLM_CDNA2_")}
    require(flags == NATIVE_ENV, "Expected only the short native Nano profile")
    return qualification.settings(model, 1)


def native_request(engine, target, runner, case):
    """Admit one scored, greedy request. The caller owns an exclusive worker."""
    require(case in PROMPTS and sha(runner.__file__) == RUNNER, "Use the pinned short workload")
    cfg = engine.vllm_config
    model = cfg.model_config
    spec = cfg.speculative_config
    require(
        spec is not None
        and spec.method == "mtp"
        and spec.custom_method == "cdna2_nano_mtp"
        and spec.num_speculative_tokens == cfg.num_speculative_tokens == 1
        and spec.model == spec.draft_model_config.model == model.model
        and spec.draft_model_config.hf_config.architectures == [layout.DRAFT]
        and model.hf_config.architectures == [layout.TARGET]
        and spec.draft_lm_head_quantization is None,
        "Expected the checkpoint's own depth-one Nano MTP",
    )
    require(
        target.tp
        == cfg.parallel_config.tensor_parallel_size
        == spec.draft_parallel_config.tensor_parallel_size
        == 1
        and model.max_model_len == 4096
        and cfg.scheduler_config.max_num_seqs == 2
        and cfg.scheduler_config.max_num_batched_tokens == 512
        and cfg.scheduler_config.enable_chunked_prefill
        and not cfg.cache_config.enable_prefix_caching
        and not engine.has_unfinished_requests(),
        "Expected idle single-request Nano MTP worker",
    )
    graph = target.decode_graph
    ordered = target.model.ordered
    layers = cfg.compilation_config.static_forward_context.values()
    require(
        sum(bool(getattr(layer, "is_draft_layer", False)) for layer in layers) == 1
        and not target.draft
        and not target.prefill
        and target.vocab_head_mode == "off"
        and target.model.batch_mtp_gdp
        and target.model.serial_projections
        and ordered is not None
        and not getattr(ordered, "fusion", None)
        and not getattr(ordered, "experiments", None)
        and not getattr(target, "short_graph", None)
        and graph is not None
        and graph.rows == 2
        and not graph.failed
        and not graph.after_step,
        "Expected ordinary vocabulary and two-row Nano verification graph",
    )
    return fixture(runner, case), qualification_worker.sampling(64)


def rate(row):
    """Use last delivery, excluding any synchronization or cleanup after it."""
    first, last, elapsed = (row[k] for k in ("ttft", "last_token_time", "elapsed"))
    require(
        all(type(t) in (float, int) and math.isfinite(t) for t in (first, last, elapsed))
        and 0 < first < last <= elapsed
        and type(row["length"]) is int
        and row["length"] == 64
        and row["finish"] == "length",
        "Invalid short timing or stop",
    )
    result = (row["length"] - 1) / (last - first)
    require(math.isfinite(result), "Invalid decode rate")
    return result


def summarize(trials):
    require(len(trials) == 3, "Expected three timed requests")
    rates = [rate(row) for row in trials]
    return dict(minimum=min(rates), median=median(rates), maximum=max(rates))


def counters(target, candidate):
    ordered = target.model.ordered
    short = getattr(target, "short_graph", None)
    require(
        type(candidate) is bool
        and candidate == (short is not None)
        and short is getattr(ordered, "short_graph", None),
        "Wrong short graph binding",
    )
    result = {}
    for kind, guard, calls in (
        ("fusion", ordered.fusion, {"conv": 32, "rms": 32}),
        ("router", ordered.experiments, {"router": 28}),
    ):
        r = guard.receipt()
        require(
            not r["active"] and not r["failed"] and r["calls"] == r["expected"] == calls,
            "Invalid fusion receipt after parity",
        )
        result[kind] = (r["warmups"], r["captures"], r["replays"])
    if candidate:
        require(
            not short.active and short.calls == 32 and short.softmax_calls == 8,
            "Incomplete short graph after parity",
        )
        result["short"] = (short.warmups, short.captures, short.replays, short.prompts, short.prompt_rows)
    return result


def check_replays(before, after, *, prompt_length, warmup, candidate):
    # The first decode primes each stream. Capture replays once on the next step.
    head = 62 if warmup else 63
    extra = prompt_length if candidate and not warmup else 0
    body = head + extra
    expected = (int(warmup), int(warmup), body)
    require(before.keys() == after.keys(), "Changed graph bindings")
    for snapshot in (before, after):
        for values in snapshot.values():
            require(all(type(v) is int and v >= 0 for v in values), "Invalid replay counter")
    changes = {
        key: tuple(b - a for a, b in zip(before[key], values, strict=True)) for key, values in after.items()
    }
    wanted = {"fusion": expected, "router": expected}
    if candidate:
        wanted["short"] = (*expected, int(not warmup), extra)
    require(changes == wanted, "Wrong short replay or capture counts")
    return body, head


def measure(engine, target, runner, controls, *, candidate):
    """Run after scored parity. Return timings and receipts without private sequences."""
    import torch

    require(sha(runner.__file__) == RUNNER, "Use the pinned #91 runner")
    cfg = engine.vllm_config
    graph = target.decode_graph
    require(
        target.tp == 1
        and not target.draft
        and not cfg.num_speculative_tokens
        and not cfg.cache_config.enable_prefix_caching
        and cfg.scheduler_config.max_num_seqs == 2
        and cfg.scheduler_config.max_num_batched_tokens == 512
        and cfg.model_config.max_model_len == 4096
        and not graph.four
        and not graph.failed
        and not graph.after_step
        and not engine.has_unfinished_requests(),
        "Expected idle target-only two-slot graph",
    )
    report = {}
    for case in PROMPTS:
        prompt = fixture(runner, case)
        reference = controls[case]
        trials = []
        total_body = total_head = 0
        for i in range(4):
            warmup = i == 0
            require(nf.clear_state(engine, target) == 72, "Wrong target cache count")
            if warmup:
                graph.invalidate()
                require(graph.owner is None and graph.body is graph.head is None, "Stale graph")
            before = counters(target, candidate)
            offset = graph.replay_count
            params = qualification_worker.sampling(64, scored=warmup, ignore_eos=False)
            captures = []
            torch.cuda.reset_peak_memory_stats()
            with performance.capture_times(torch, captures):
                row = runner._request(
                    engine, prompt, f"short-{case}-{i}", params, scored=warmup, measure_events=not warmup
                )
            peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            after = counters(target, candidate)
            body, head = check_replays(
                before, after, prompt_length=len(prompt), warmup=warmup, candidate=candidate
            )
            total_body += body
            total_head += head
            require(
                graph.head.calls == total_head
                and graph.body.calls == total_body
                and len(captures) == (2 if warmup else 0)
                and graph is target.decode_graph
                and not graph.failed
                and not graph.pending_head
                and graph.inputs.limit == 128
                and graph.inputs.rows == 1
                and graph.head.graph is not None
                and graph.body.graph is not None
                and graph.replay_count - offset == body
                and 0 < peak <= reserved,
                "Wrong graph or memory evidence",
            )
            require(
                row["tokens"] == reference["tokens"]
                and row["length"] == len(row["tokens"]) == 64
                and row["finish"] == reference["finish"] == "length",
                "Changed target completion",
            )
            entry = {
                k: row[k] for k in ("length", "finish", "ttft", "last_token_time", "elapsed", "empty_steps")
            }
            entry.update(
                tokens=digest(row["tokens"]),
                before=before,
                after=after,
                body=body,
                head=head,
                captures=captures,
                peak_bytes=peak,
                reserved_bytes=reserved,
            )
            if warmup:
                qualification.check_pair(row, reference)
                entry["scores"] = digest(row["scores"])
                report[case] = dict(prompt=PROMPTS[case], warmup=entry, trials=trials)
            else:
                require(row["scores"] == [], "Timed request collected scores")
                entry["decode_tps"] = rate(row)
                trials.append(entry)
        report[case]["decode_tps"] = summarize(trials)
    return report
