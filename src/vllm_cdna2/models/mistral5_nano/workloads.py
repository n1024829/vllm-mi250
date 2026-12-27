"""M2.43 single-request scored controls for the isolated Nano worker."""

from contextlib import contextmanager
from unittest.mock import patch

from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import performance as perf
from vllm_cdna2.models.mistral5_nano import qualification as q

NATURAL = {
    "weather": "Explain why dew sometimes appears on a clear night even though it has not rained.",
    "library": "Write a short note to a neighbour asking to borrow a ladder to repair a loose gutter.",
    "route": "A train leaves at 09:47 and takes 83 minutes. Explain when it will arrive and how you calculated it.",
}
PASSAGE = (
    "At dawn the field team counted nesting birds along the river. They marked the location "
    "of each nest on a paper map and checked it again after the tide turned. "
)


def workloads(tokenizer):
    cases = {k: (nf.CASES[k][1], 64) for k in q.TIMED}
    cases.update({k: (tokenizer.encode(text), 64) for k, text in NATURAL.items()})
    passage = tokenizer.encode(PASSAGE * 8 + "Summarize the field team's method.")
    cases["passage"] = (passage, 64)
    cases["boundary"] = (q.boundaries(), 8)
    cases["sustained"] = (q.boundaries()[:3968], 128)
    for ids, cap in cases.values():
        nf.require(1 < len(ids) <= 4096 - cap and ids[0] == 1, "Invalid 4K workload")
    nf.require(digest(cases["boundary"][0]) == perf.BOUNDARY_INPUT, "Boundary drift")
    return cases


def check(name, row, ref, cap):
    if name in ("boundary", "sustained"):
        nf.require(len(row["tokens"]) == cap and row["finish"] == "length", "Incomplete context")
        if name == "boundary":
            nf.require(digest(row["tokens"]) == perf.BOUNDARY_OUTPUT, "Boundary output drift")
    else:
        nf.compare_case(name, row, ref, cap=cap)
    q.check_pair(row, ref)
    return max(abs(a - b) for a, b in zip(row["scores"], ref["scores"], strict=True))


@contextmanager
def prefill_events(target, torch, length):
    """Time only target forwards for prompt chunks. No sync until generation ends."""
    events = []
    original = target.forward
    remaining = length

    def measured(*args, **kwargs):
        nonlocal remaining
        if not remaining:
            return original(*args, **kwargs)
        positions = kwargs["positions"] if "positions" in kwargs else args[1]
        rows = positions.numel()
        nf.require(0 < rows <= remaining, "Unexpected prompt padding")
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        output = original(*args, **kwargs)
        end.record()
        events.append((start, end))
        remaining -= rows
        return output

    with patch.object(target, "forward", measured):
        yield events
    nf.require(remaining == 0, "Incomplete prompt measurement")


def metrics(prompt, row, device_ms, peak):
    n = len(row["tokens"])
    ttft, elapsed = row["ttft"], row["elapsed"]
    single = n == 1 and row.get("finish") == "stop" and row["tokens"] == [2] and elapsed == ttft
    nf.require(
        (single or (n > 1 and elapsed > ttft))
        and perf.positive(ttft)
        and perf.positive(elapsed)
        and perf.positive(device_ms)
        and peak > 0,
        f"Invalid timing n={n} elapsed={elapsed} ttft={ttft} device_ms={device_ms} peak={peak}",
    )
    return dict(
        inputs=len(prompt),
        outputs=n,
        prompt_digest=digest(prompt),
        output_digest=digest(row["tokens"]),
        device_prefill_ms=device_ms,
        ttft=ttft,
        decode_tps=None if single else (n - 1) / (elapsed - ttft),
        finish=row.get("finish"),
        elapsed=elapsed,
        output_tps=n / elapsed,
        peak_bytes=peak,
    )


def warm_dispatch(name, row, before, after):
    # With async scheduling an immediate EOS is already being consumed by
    # one pipelined decode when the stop reaches the host. It earns no tokens.
    n = len(row["tokens"])
    if n == 1:
        nf.require(row["finish"] == "stop" and row["tokens"] == [2], "Invalid terminal lookahead")
        nf.require(list(after) == [before[0] + 1, before[1]], "Missing terminal lookahead")
        return
    perf.trial_dispatch("graph", name, n, before, after)


def run(llm, target, refs, out, *, order, graph):
    import torch

    from vllm_cdna2.models.mistral5_nano.qualification_worker import sampling

    engine = llm.llm_engine
    cfg = engine.vllm_config
    nf.require(
        target.tp == 1
        and target.candidate
        and not target.prefill
        and not cfg.cache_config.enable_prefix_caching
        and not cfg.num_speculative_tokens
        and (target.decode_graph is not None) == graph,
        "Wrong workload profile",
    )
    cases = workloads(llm.get_tokenizer())
    names = list(cases)
    if order == "reverse":
        names.reverse()
    else:
        nf.require(order == "forward", "Unknown order")
    report = {}
    for name in names:
        ids, cap = cases[name]
        ref = refs.get(name)
        nf.require(not graph or ref is not None, "Missing eager control")
        samples = []
        if graph:
            target.decode_graph.invalidate()
        for repeat in range(1 + q.REPEATS if graph else 1):
            nf.require(nf.clear_state(engine, target) == 72, "Dirty caches")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = perf.counters(target)
            params = sampling(cap, ignore_eos=name in ("boundary", "sustained"))
            with prefill_events(target, torch, len(ids)) as events:
                row = nf.generate(engine, ids, f"{order}-{name}-{repeat}", params, cap=cap)
            torch.cuda.synchronize()
            if ref is None:
                ref = {k: row[k] for k in ("tokens", "scores", "finish")}
                refs[name] = ref
            error = check(name, row, ref, cap)
            replays = perf.counters(target)[0] - before[0]
            if repeat:
                warm_dispatch(name, row, before, perf.counters(target))
            elif graph:
                nf.require(replays == max(0, len(row["tokens"]) - 2), "Missing cold replay")
            sample = metrics(
                ids, row, sum(a.elapsed_time(b) for a, b in events), torch.cuda.max_memory_allocated()
            )
            sample.update(
                max_error=error,
                replays=replays,
                chunks=len(events),
                graph_state="warm" if repeat else "cold" if graph else "off",
            )
            samples.append(sample)
            print("workload", name, repeat, sample, flush=True)
        report[name] = samples
        if not graph:
            save(out.with_name("refs.json"), refs)
        save(out, report)
    return report
