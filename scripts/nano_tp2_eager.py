"""Bounded two-MI210 Nano eager diagnostic. Never select the ordered 4K candidate."""

import argparse
import hashlib
import os
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import rollback

MODEL = Path("/models")
KIT = Path("/fixtures")


def settings(env, depth=0):
    nf.require(type(depth) is int and 0 <= depth <= 1, "Unsupported MTP depth")
    required = {
        "SLURM_JOB_PARTITION": "MI210",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_GPUS_ON_NODE": "2",
        "SLURM_JOB_GPUS": "0,1",
        "ROCR_VISIBLE_DEVICES": "0,1",
        "VLLM_CDNA2_ENABLE": "1",
        "VLLM_CDNA2_NANO": "1",
        "VLLM_PLUGINS": "vllm_cdna2",
        "HF_HUB_OFFLINE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    masks = ("SLURM_STEP_GPUS", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
    if (
        not re.fullmatch("[1-9][0-9]*", env.get("SLURM_JOB_ID", ""))
        or any(env.get(key) != value for key, value in required.items())
        or any(env.get(key, "0,1") != "0,1" for key in masks)
        or any(key.startswith("VLLM_CDNA2_NANO_") for key in env)
        or "VLLM_TARGET_DEVICE" in env
    ):
        raise RuntimeError("Expected clean eager two-MI210 allocation")
    opts = q.settings(MODEL, int(bool(depth)))
    if depth:
        opts["speculative_config"]["num_speculative_tokens"] = depth
    return opts | dict(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        worker_extension_cls="scripts.nano_tp2_eager.NanoProbe",
        enable_extensible_kv_cache=False,
        disable_custom_all_reduce=True,
        max_num_seqs=1,
        max_model_len=256,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.85,
    )


class NanoProbe:
    """Expose only fixed diagnostics across the engine's serialization boundary."""

    def nano_rank_evidence(self, ordered=False):
        target = self.get_model()
        nf.require(
            (target.model.ordered is not None) == ordered and target.model.serial_projections == ordered,
            "Wrong TP2 arithmetic",
        )
        return rank_evidence(target)

    def nano_batched_windows(self):
        bank = self.get_model().model
        return bank.rank, bank.mtp_batched_windows

    def nano_begin_trace(self, depth):
        begin_trace(self.get_model(), depth=depth)

    def nano_end_trace(self):
        return end_trace(self.get_model())

    def nano_memory(self):
        return memory(self.get_model())

    def nano_start_study(self, mode):
        import torch

        from scripts.nano_tp2_study import Study

        bank = self.get_model().model
        bank.tp2_study = Study(bank, mode, torch.cuda)

    def nano_begin_stop(self):
        target = self.get_model()
        target.model.tp2_study.begin_stop(target)

    def nano_end_stop(self, prompt):
        return self.get_model().model.tp2_study.end_stop(prompt)

    def nano_finish_study(self):
        bank = self.get_model().model
        study = bank.tp2_study
        del bank.tp2_study
        return (bank.rank, *study.finish())

    def nano_start_phases(self):
        import torch
        import vllm.distributed as dist

        target = self.get_model()
        nf.require(not hasattr(self, "_nano_probe"), "Nested TP2 instrumentation")
        self._nano_probe = phase_probe(target, dist, torch.cuda)

    def nano_finish_phases(self):
        import torch

        stack, events = self._nano_probe
        del self._nano_probe
        stack.close()
        torch.cuda.synchronize()
        return phase_report(self.get_model().model.rank, events)

    def nano_start_collectives(self):
        start_collectives(self.get_model())

    def nano_finish_collectives(self):
        return finish_collectives(self.get_model())


def update_sample(digest, tensor):
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())


def rank_evidence(target):
    """Check all bank shapes and fingerprint expert zero from each routed layer."""
    import torch
    from vllm.distributed.parallel_state import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    from vllm_cdna2.models.mistral5_nano.layout import TARGET, layers

    bank = target.model
    rank = get_tensor_model_parallel_rank()
    if (
        type(target).__name__ != TARGET
        or target.candidate
        or target.decode_graph is not None
        or get_tensor_model_parallel_world_size() != 2
        or bank.tp != 2
        or bank.rank != rank
        or torch.cuda.current_device() != rank
    ):
        raise RuntimeError("Unexpected Nano worker")
    sample = hashlib.sha256()
    count = 0
    for index, _, moe in layers():
        if not moe:
            continue
        w2 = (2, 384, 4096) if bank.row_w2 else (2, 768, 2048)
        for part, rows, width in ((1, 2048, 768), w2):
            for suffix, divisor in (("weight", 2), ("weight_scale", 32)):
                tensor = bank[f"layers.{index}.experts.w{part}.{suffix}"]
                if (
                    tensor.shape != (512, rows, width // divisor)
                    or tensor.dtype != torch.uint8
                    or tensor.device.index != rank
                ):
                    raise RuntimeError("Unexpected packed Nano shard")
                update_sample(sample, tensor[0])
        count += 1
    return rank, count, sample.digest()


def sample_halves(tensor, part, *, row_w2=False):
    # Independently slice the publisher's packed matrix, without calling
    # the loader's shard helper. W2 splits packed columns, W1 splits rows.
    if part == 1:
        return tensor[:2048], tensor[2048:]
    if part == 2 and row_w2:
        return tensor[:384], tensor[384:]
    if part == 2:
        mid = tensor.shape[1] // 2
        return tensor[:, :mid], tensor[:, mid:]
    raise ValueError("Unexpected projection")


def checkpoint_samples(model, *, row_w2=False):
    from contextlib import ExitStack

    from safetensors import safe_open

    from vllm_cdna2.models.mistral5_nano.layout import layers

    index = read(model / "consolidated.safetensors.index.json")["weight_map"]
    samples = [hashlib.sha256(), hashlib.sha256()]
    count = 0
    with ExitStack() as stack:
        files = {}
        for layer, _, moe in layers():
            if not moe:
                continue
            for part in (1, 2):
                for suffix in ("weight", "weight_scale"):
                    key = f"layers.{layer}.experts.0.w{part}.{suffix}"
                    name = index[key]
                    if not re.fullmatch(r"consolidated-0000[1-4]-of-00004\.safetensors", name):
                        raise ValueError("Unexpected checkpoint shard")
                    if name not in files:
                        handle = safe_open(str(model / name), framework="pt", device="cpu")
                        files[name] = stack.enter_context(handle)
                    halves = sample_halves(files[name].get_tensor(key), part, row_w2=row_w2)
                    for digest, half in zip(samples, halves, strict=True):
                        update_sample(digest, half)
            count += 1
    return [(rank, count, value.digest()) for rank, value in enumerate(samples)]


def check_ranks(records, expected):
    records = [tuple(row) for row in records]
    if len(records) != 2 or sorted(rank for rank, _, _ in records) != [0, 1]:
        raise ValueError("Missing or duplicate rank")
    if expected[0][1] <= 0 or expected[0][2] == expected[1][2] or sorted(records) != expected:
        raise ValueError("Incomplete or mismatched expert banks")


def begin_trace(target, *, depth):
    bank = target.model
    bank.tp2_records = []
    observe = nf.layer_observer(bank.tp2_records)
    bank.observer = rollback.observer(bank.tp2_records, observe) if depth else observe


def end_trace(target):
    bank = target.model
    bank.observer = None
    records = bank.tp2_records
    del bank.tp2_records
    return bank.rank, records


def matching_trace(rows):
    nf.require(sorted(rank for rank, _ in rows) == [0, 1], "Missing trace rank")
    left, right = rows
    nf.require(left[1] and left[1] == right[1], "TP2 state divergence")
    return left[1]


def acceptance(windows, depth):
    # A final truncated window cannot distinguish a rejection from a stop.
    live = [w for case in windows for w in case[:-1] if w["width"] > 1]
    nf.require(any(w["resumed_after_rejection"] for w in live), "No observed rejection recovery")
    nf.require(any(w["committed"] > 1 for w in live), "No observed acceptance")
    nf.require(any(w["width"] == depth + 1 for w in live), "Requested depth never observed")
    proposed = sum(w["width"] - 1 for w in live)
    accepted = sum(w["committed"] - 1 for w in live)
    return dict(accepted=accepted, proposed=proposed, acceptance=accepted / proposed)


def replay(llm, params, baseline, *, depth=0, traces=None):
    errors = []
    for names in (list(nf.CASES), list(reversed(nf.CASES))):
        observed = {}
        for name in names:
            ids = nf.CASES[name][1]
            if traces is not None:
                llm.collective_rpc("nano_begin_trace", args=(depth,))
            try:
                (response,) = llm.generate([{"prompt_token_ids": ids.copy()}], params, use_tqdm=False)
            finally:
                if traces is not None:
                    traces.append(matching_trace(llm.collective_rpc("nano_end_trace")))
            (out,) = response.outputs
            tokens = list(out.token_ids)
            nf.require(response.finished and list(response.prompt_token_ids) == ids, "Unexpected request")
            nf.require(out.logprobs and len(out.logprobs) == len(tokens), "Missing scores")
            observed[name] = dict(
                tokens=tokens,
                scores=[float(row[token].logprob) for token, row in zip(tokens, out.logprobs, strict=True)],
                finish=out.finish_reason,
            )
            ref = baseline[name]
            nf.require(
                tokens == ref["tokens"] and out.finish_reason == ref["finish"],
                f"Greedy mismatch on {name} pass {len(errors) + 1}",
            )
            for step, (score, expected) in enumerate(
                zip(observed[name]["scores"], ref["scores"], strict=True), 1
            ):
                nf.require(
                    abs(score - expected) <= nf.ATOL,
                    f"Score mismatch on {name} pass {len(errors) + 1} step {step}, absolute error {abs(score - expected):.6g}",
                )
        errors.append(max(nf.compare(observed, baseline).values()))
    return errors


def phase_probe(target, dist, cuda):
    """Time one isolated request. The gather symbol is imported inside each W1 call."""
    from unittest.mock import patch

    bank = target.model
    nf.require(bank.tp == 2 and bank.row_w2 and bank.ordered is not None, "Need ordered row W2")
    events = {}

    def observe(owner, attr, label):
        original = getattr(owner, attr)
        records = events[label] = []

        def measured(tensor, *args, **kwargs):
            begin = cuda.Event(enable_timing=True)
            end = cuda.Event(enable_timing=True)
            begin.record()
            result = original(tensor, *args, **kwargs)
            end.record()
            records.append((begin, end, len(tensor), tensor.numel() * tensor.element_size()))
            return result

        return patch.object(owner, attr, measured)

    with ExitStack() as stack:
        stack.enter_context(observe(dist, "tensor_model_parallel_all_gather", "gather"))
        stack.enter_context(observe(target, "reduce", "reduce"))
        stack.enter_context(observe(bank.ordered, "wide_read", "read"))
        stack.enter_context(observe(bank.ordered, "wide_write", "write"))
        return stack.pop_all(), events


def phase_report(rank, events):
    report = {}
    for label, records in events.items():
        report[label] = dict(
            calls=len(records),
            rows=sum(n for _, _, n, _ in records),
            input_bytes=sum(size for _, _, _, size in records),
            ms=sum(begin.elapsed_time(end) for begin, end, _, _ in records),
        )
    return dict(rank=rank, phases=report)


def check_phases(ranks, prompt, outputs):
    """A forward visits 72 writers, 28 additional shortcut readers and the final readout."""
    import math

    nf.require(sorted(row["rank"] for row in ranks) == [0, 1], "Missing TP2 rank")
    rows = prompt + outputs - 1
    # Short prefills are routed one token at a time. Long ones use one batched W1.
    routed = (prompt if prompt <= 16 else 1) + outputs - 1
    counts = dict(
        gather=(28 * routed, 280 * rows),
        reduce=(28 * routed, 28 * rows),
        read=(101 * outputs, 101 * rows),
        write=(72 * outputs, 72 * rows),
    )
    for label, expected in counts.items():
        a, b = [rank["phases"][label] for rank in ranks]
        nf.require(a["input_bytes"] == b["input_bytes"] > 0, "Inconsistent TP2 input sizes")
        for record in (a, b):
            nf.require(
                (record["calls"], record["rows"]) == expected
                and math.isfinite(record["ms"])
                and record["ms"] > 0,
                f"Incomplete TP2 {label}",
            )


def start_collectives(target):
    import torch

    original = target.reduce
    events = []
    target.tp2_events = events

    def measured(partial_sum):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        total = original(partial_sum)
        end.record()
        events.append((start, end))
        return total

    target.reduce = measured


def finish_collectives(target):
    import torch

    del target.reduce
    events = target.tp2_events
    del target.tp2_events
    torch.cuda.synchronize()
    return dict(
        rank=target.model.rank,
        calls=len(events),
        target_reduce_ms=sum(start.elapsed_time(end) for start, end in events),
    )


def memory(target):
    import torch

    torch.cuda.synchronize()
    return dict(
        rank=target.model.rank,
        allocated=torch.cuda.memory_allocated(),
        peak_allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
    )


def benchmark(llm, params, expected, *, prompts=None, phases=False):
    """Measure scored requests after parity. Keep event instrumentation out of latency samples."""
    from statistics import median

    if prompts is None:
        prompts = {name: nf.CASES[name][1] for name in q.TIMED}
    names = tuple(prompts)
    nf.require(
        len(names) == 2 and all(0 < len(ids) <= 64 for ids in prompts.values()), "Expected two short prompts"
    )

    def request(name, tag):
        ids = prompts[name]
        row = nf.generate(llm.llm_engine, ids, tag, params, cap=q.DECISIONS)
        # Compare each result immediately, before issuing another request.
        nf.compare_case(name, row, expected[name], cap=q.DECISIONS)
        nf.require(row["ttft"] > 0 and row["decode_tps"], "Missing timing")
        return dict(
            ttft=row["ttft"],
            prompt_tps=len(ids) / row["ttft"],
            decode_tps=row["decode_tps"],
            elapsed=row["elapsed"],
        )

    for name in names:
        request(name, "warm-" + name)
    trials = {}
    for order in (names, names[::-1]):
        for repeat in range(q.REPEATS):
            for name in order:
                key = "-".join((*order, name))
                trials.setdefault(key, []).append(request(name, f"{key}-{repeat}"))
    report = {}
    for key, samples in trials.items():
        report[key] = {}
        for metric in samples[0]:
            values = [sample[metric] for sample in samples]
            report[key][metric] = dict(median=median(values), low=min(values), high=max(values))
    ranks = llm.collective_rpc("nano_memory")
    nf.require(sorted(row["rank"] for row in ranks) == [0, 1], "Missing memory sample")
    if phases:
        llm.collective_rpc("nano_start_phases")
        try:
            request(names[0], "phases")
        finally:
            measured = llm.collective_rpc("nano_finish_phases")
        check_phases(measured, len(prompts[names[0]]), len(expected[names[0]]["tokens"]))
        return dict(scored=report, memory=ranks, instrumented=measured)
    llm.collective_rpc("nano_start_collectives")
    try:
        request(names[0], "collectives")
    finally:
        reductions = llm.collective_rpc("nano_finish_collectives")
    nf.require(
        sorted(row["rank"] for row in reductions) == [0, 1]
        and reductions[0]["calls"] == reductions[1]["calls"] > 0,
        "Missing target reductions",
    )
    return dict(scored=report, memory=ranks, collectives=reductions)


@contextmanager
def managed_engine(factory, opts):
    """Stop workers while their IPC resources and interpreter are still live."""
    llm = factory(**opts)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=60)


def check_windows(records, enabled):
    nf.require(sorted(rank for rank, _ in records) == [0, 1], "Missing verification rank")
    left, right = (count for _, count in records)
    nf.require(
        left == right and (left > 0 and left % 32 == 0 if enabled else left == 0),
        "Unexpected batched verification count",
    )
    return left // 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--depth", type=int, choices=(0, 1), default=0)
    parser.add_argument("--control", type=Path, help="Write serial traces or read them for MTP")
    parser.add_argument("--control-sha256")
    parser.add_argument("--ordered", action="store_true", help="Use ordered TP2 target arithmetic")
    parser.add_argument(
        "--row-w2", action="store_true", help="Split ordered W2 output rows and gather W1 activations"
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--holdout", type=Path, help="Use the matched TP1 control from job 12248")
    parser.add_argument(
        "--batch-verify", action="store_true", help="Batch depth-one GDP verification projections"
    )
    parser.add_argument(
        "--phases",
        action="store_true",
        help="Separate TP2 gather, reduction and residual events after timing",
    )
    parser.add_argument("--study", choices=("overlap", "post"), help="One isolated eager TP2 trial")
    args = parser.parse_args()
    if args.study:
        nf.require(
            args.control and args.holdout and not args.phases and not args.depth,
            "Study requires a traced target-only holdout comparison",
        )
    if args.phases:
        nf.require(
            args.benchmark and args.row_w2 and not args.depth, "Phases require target-only row W2 benchmark"
        )
    opts = settings(os.environ, args.depth)
    held = None
    if args.holdout:
        nf.require(
            args.benchmark
            and args.ordered
            and args.row_w2
            and sha(args.holdout) == "5b0e5027cd8f71a5ca00cfd69c5475d316c4c695d811b2b0fe33f747e90bb5f3",
            "Holdout requires --benchmark --ordered --row-w2 and the matched TP1 control",
        )
        held = read(args.holdout)
    os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "30")
    if args.row_w2:
        nf.require(args.ordered, "Row W2 requires --ordered")
        os.environ["VLLM_CDNA2_NANO_TP2_ROW_W2"] = "1"
    if args.ordered:
        os.environ["VLLM_CDNA2_NANO_TP2_ORDERED"] = "1"
    if args.batch_verify:
        nf.require(args.row_w2 and args.depth == 1, "Batched verification requires row W2 and depth one")
        os.environ["VLLM_CDNA2_NANO_TP2_BATCH_VERIFY"] = "1"
    traces = [] if args.control else None
    if args.depth:
        nf.require(args.control and sha(args.control) == args.control_sha256, "Wrong serial trace")
        control = read(args.control)
        nf.require(control["identity"] == args.digest, "Wrong control checkpoint")
    else:
        nf.require(not args.control_sha256 and not (args.control and args.control.exists()), "Unsafe output")
    nf.require(sha(args.identity) == args.digest, "Wrong CPU input receipt")
    identity = read(args.identity)
    q.check_mount(MODEL)
    baseline, extended = q.worker_inputs(KIT, MODEL, identity)

    import torch

    from vllm_cdna2.runtime import check_version

    check_version()
    if not torch.version.hip or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two ROCm devices")
    for index in range(2):
        props = torch.cuda.get_device_properties(index)
        if (
            not re.search(r"\bMI210\b", props.name)
            or props.gcnArchName.split(":")[0] != "gfx90a"
            or torch.cuda.mem_get_info(index)[0] < 56 * 2**30
        ):
            raise RuntimeError("Unexpected device or insufficient headroom")

    from vllm import LLM, SamplingParams

    expected = checkpoint_samples(MODEL, row_w2=args.row_w2)
    with managed_engine(LLM, opts) as llm:
        check_ranks(llm.collective_rpc("nano_rank_evidence", args=(args.ordered,)), expected)
        q.check_tokenizer(llm.get_tokenizer())
        params = SamplingParams(temperature=0.0, max_tokens=nf.CAP, logprobs=2, stop_token_ids=[2])
        if args.study:
            from scripts.nano_tp2_study import count, verify, verify_stop

            llm.collective_rpc("nano_start_study", args=(args.study,))
        errors = replay(llm, params, baseline, depth=args.depth, traces=traces)
        print("TP2 short parity", errors, flush=True)
        q.worker_inputs(KIT, MODEL, identity)
        if args.depth:
            windows = [
                rollback.verify(
                    serial, actual, len(nf.CASES[name][1]), len(baseline[name]["tokens"]), args.depth
                )
                for name, serial, actual in zip(
                    list(nf.CASES) + list(reversed(nf.CASES)), control["traces"], traces, strict=True
                )
            ]
            print("Nonterminal MTP windows", args.depth, acceptance(windows, args.depth), flush=True)
        elif args.control:
            nf.require(traces[:5] == traces[5:][::-1], "Serial state changed with request order")
            save(args.control, dict(identity=args.digest, traces=traces))
            print("Serial trace SHA256", sha(args.control), flush=True)
        if args.study:
            nf.require(
                sha(args.control) == "87c9b79934db57d83a5c64aa02b0348a63b1165a286050cd48b4be7a5c6f946d",
                "TP2 trial changed states",
            )
            calls = 2 * sum(
                count(args.study, len(ids), len(baseline[name]["tokens"]))
                for name, (_, ids) in nf.CASES.items()
            )
            verify(llm.collective_rpc("nano_finish_study"), args.study, calls)
            print("TP2 trial parity", args.study, calls, flush=True)
            llm.collective_rpc("nano_start_study", args=(args.study,))
        before = check_windows(llm.collective_rpc("nano_batched_windows"), args.batch_verify)
        if args.benchmark:
            from vllm_cdna2.models.mistral5_nano.qualification_worker import sampling

            if held is None:
                results = benchmark(llm, sampling(q.DECISIONS), extended, phases=args.phases)
            else:
                texts = dict(
                    prose="A beekeeper is moving three hives to an orchard in early spring. Explain how she can help the bees find their way back to their new home and why it matters.",
                    code="Write Python code that groups a sorted sequence into maximal consecutive ranges. Include tests for empty and duplicate inputs.\n\ndef ranges(values):",
                    edit="Rewrite this email in clear, friendly language. Keep every detail and give two alternative versions. The email reads: Due to changes in the booking schedule, the community room will be unavailable after noon on Friday. The reading group will instead meet in the garden at two, unless rain forces a move to the library.",
                )
                prompts = {k: llm.get_tokenizer().encode(v) for k, v in texts.items()}
                nf.require(
                    [len(prompts[k]) for k in ("code", "edit")] == [26, 63], "Holdout tokenization changed"
                )
                prose = prompts.pop("prose")
                if args.study:
                    nf.require(held["prose"]["tokens"] == [2], "Expected immediate EOS")
                    llm.collective_rpc("nano_begin_stop")
                early = nf.generate(
                    llm.llm_engine, prose, "held-stop", sampling(q.DECISIONS), cap=q.DECISIONS
                )
                nf.compare_case("prose", early, held["prose"], cap=q.DECISIONS)
                if args.study:
                    consumed = verify_stop(llm.collective_rpc("nano_end_stop", args=(prose,)))
                    print("TP2 trial EOS consumed", args.study, consumed, flush=True)
                results = benchmark(llm, sampling(q.DECISIONS), held, prompts=prompts, phases=args.phases)
                if args.study:
                    # Each prompt has one warmup, two orders of scored trials
                    # and one extra instrumented request for the first prompt.
                    calls = 0
                    for i, (name, prompt) in enumerate(prompts.items()):
                        calls += (1 + 2 * q.REPEATS + int(i == 0)) * count(
                            args.study, len(prompt), len(held[name]["tokens"])
                        )
                    verify(llm.collective_rpc("nano_finish_study"), args.study, calls)
                    print("TP2 trial benchmark", args.study, calls, flush=True)
            q.worker_inputs(KIT, MODEL, identity)
            after = check_windows(llm.collective_rpc("nano_batched_windows"), args.batch_verify)
            if args.batch_verify:
                nf.require(after > before, "Missing verification during benchmark")
                print("TP2 batched windows per rank", before, after - before, flush=True)
            print("TP2 scored benchmark", args.depth, results, flush=True)
        print("Nano eager TP2 ranks=2 cases=5 passes=2 max_score_errors", errors, flush=True)


if __name__ == "__main__":
    main()
