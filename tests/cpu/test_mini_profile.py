"""Synthetic streams and Kineto traces for the counterbalanced Mini experiment."""

import math
from contextlib import contextmanager

import pytest

from scripts import mini_profile as study
from vllm_cdna2.io import read, save
from vllm_cdna2.models.inkling2_mini.parity_check import scores as real_scores


def sample(prompt, ref, tag):
    return dict(
        prompt_id=tag,
        input_tokens=len(prompt),
        prompt_token_ids=prompt,
        output_token_ids=ref["token_ids"],
        output_tokens=8,
        first_event_tokens=1,
        done=True,
        finish_reason="length",
        status="pass",
        queue_s=0,
        prefill_s=0.4,
        tpot_s=0.1,
        elapsed_s=1.2,
        ttft_s=0.5,
        start=0,
        first=0.5,
        last=1.2,
        end=1.2,
    )


def streams(order):
    return [
        dict(budget=b, direction=d, **sample(p, {"token_ids": p[:8]}, f"{b}-{d}-{key}"))
        for b in order
        for d in ("up", "down")
        for key, p in study.cases(d)
    ]


@pytest.mark.parametrize("order", [study.BUDGETS, study.BUDGETS[::-1]])
def test_paired_delta_is_per_prompt_not_difference_of_medians(order):
    rows = streams(order)
    for row in rows:
        if row["input_tokens"] == 768:
            index = row["prompt_token_ids"][0] - 151
            row["ttft_s"] = {512: [1, 2, 9], 1024: [3, 4, 1]}[row["budget"]][index]
            row["first"] = row["ttft_s"]
            row["last"] = row["end"] = row["elapsed_s"] = row["first"] + 0.7
    report = study.paired(rows, order)
    assert report["launch_order"] == list(order)
    assert report["milliseconds"]["768"]["ttft"]["delta"] == dict(min=-8000, median=2000, max=2000)
    assert report["milliseconds"]["767"]["ttft"]["delta"]["median"] == 0
    with pytest.raises(ValueError):
        study.paired(rows, order[::-1])


@pytest.mark.parametrize(
    "change",
    [
        {"prompt_id": "repeat"},
        {"direction": "up"},
        {"prompt_token_ids": [1]},
        {"output_token_ids": [1] * 8},
        {"first_event_tokens": 2},
        {"done": False},
        {"finish_reason": "stop"},
        {"ttft_s": float("nan")},
        {"tpot_s": 0},
        {"queue_s": -1},
        {"prefill_s": float("inf")},
        {"first": 0.4},
        {"last": 1.3},
        {"elapsed_s": 2},
        {"queue_s": True},
        {"start": float("nan")},
        {"end": float("inf")},
        {"first": True},
        {"output_token_ids": [1] * 7},
    ],
)
def test_reject_mismatched_work(change):
    rows = streams(study.BUDGETS)
    rows[-1].update(change)
    with pytest.raises(ValueError):
        study.paired(rows, study.BUDGETS)


def test_reject_missing_or_noninteger_stream_fields():
    prompt = [151] * 8
    tag = "8-0-8-0"
    row = sample(prompt, {"token_ids": [151] * 8}, tag)
    for key in (
        "prompt_id",
        "input_tokens",
        "prompt_token_ids",
        "output_token_ids",
        "output_tokens",
        "first_event_tokens",
        "done",
        "finish_reason",
        "status",
    ):
        bad = dict(row)
        bad.pop(key)
        with pytest.raises(ValueError):
            study.check_stream(bad, tag, prompt, 8)
    bad = dict(row, output_tokens=True)
    with pytest.raises(ValueError):
        study.check_stream(bad, tag, prompt, 1)
    for key in ("start", "first", "last", "end", "ttft_s", "tpot_s", "elapsed_s"):
        bad = dict(row)
        bad.pop(key)
        with pytest.raises(ValueError):
            study.check_clock(bad)


def test_incomplete_or_duplicate_order():
    rows = streams(study.BUDGETS)
    for bad in (rows[:-1], rows + [rows[0]], rows[:36] * 2):
        with pytest.raises(ValueError):
            study.paired(bad, study.BUDGETS)


@pytest.fixture
def rehearsal(monkeypatch):
    starts = []
    trace = {}

    @contextmanager
    def serving(trial, directory, *, profile):
        budget = trial["chunk_budget"]
        starts.append((budget, profile))
        directory.mkdir(exist_ok=True)
        trace.update(directory=directory, budget=budget)
        worker = dict(rank=0, method="none", site_sha256="build", mini_fusion=None, fusion_enabled=False)
        yield dict(workers=[worker])

    def control(path, data=None, **kwargs):
        if path == "/start_profile":
            trace.update(data)
            return
        assert path == "/stop_profile"
        prefix, budget = trace["profile_prefix"], trace["budget"]
        size = int(prefix.removeprefix("prefill").removeprefix("decode"))
        chunks = [min(budget, size - start) for start in range(0, size, budget)]
        if prefix.startswith("prefill"):
            assert trace["delay_iterations"] == 0
            steps = [f"execute_context_1({n})_generation_0(0)" for n in chunks]
        else:
            assert trace["delay_iterations"] == len(chunks) + 1
            steps = ["execute_context_0(0)_generation_1(1)"] * 7
        events = [dict(ph="X", cat="user_annotation", name=s, ts=i * 10, dur=9) for i, s in enumerate(steps)]
        events.append(dict(ph="X", cat="kernel", name="attention", ts=1, dur=5))
        save(trace["directory"] / "traces" / f"{prefix}_rank0.pt.trace.json", dict(traceEvents=events))

    monkeypatch.setattr(study.serve, "serving", serving)
    monkeypatch.setattr(study.runtime, "site_hash", lambda: "build")
    monkeypatch.setattr(study.serve, "decode_consistency", lambda *args: {})
    monkeypatch.setattr(study.parity_check, "scores", lambda result: [])
    monkeypatch.setattr(study.serve, "call", control)
    monkeypatch.setattr(
        study.serve,
        "greedy_batch",
        lambda prompts, max_tokens: [
            dict(prompt_token_ids=p, token_ids=p[:8], logprobs=[-1.0] * 8) for p in prompts
        ],
    )

    def traced(prompt, length, tag):
        row = dict(sample(prompt, {"token_ids": prompt[:length]}, tag), output_tokens=length)
        for key in ("queue_s", "prefill_s", "elapsed_s"):
            row.pop(key)
        if length == 1:
            row["tpot_s"] = None
        return row

    monkeypatch.setattr(study.serve, "stream_request", traced)
    monkeypatch.setattr(study.mini_4k, "stream", sample)
    monkeypatch.setattr(study.catalog, "checkpoint_identity", lambda _: "locked")
    return starts


def test_full_rehearsal(tmp_path, rehearsal):
    study.experiment(None, tmp_path, "locked")
    assert rehearsal == [(b, False) for b in (512, 1024, 512, 1024, 1024, 512)] + [(512, True), (1024, True)]
    timings = read(tmp_path / "complete.json")["timings"]
    for stage, summary in zip(("forward", "reverse"), timings, strict=True):
        rows = read(tmp_path / f"{stage}.json")
        assert len(rows) == 72
        assert study.paired(rows, tuple(summary["launch_order"])) == summary
    for budget in study.BUDGETS:
        kernels = read(tmp_path / f"trace-{budget}" / "kernels.json")
        assert len(kernels) == 8
        assert kernels["decode768"]["scheduled_tokens"] == 7
        steps = kernels["prefill768"]["scheduled_steps"]
        assert [s["tokens"] for s in steps] == ([512, 256] if budget == 512 else [768])


def test_no_timing_after_failed_parity(tmp_path, rehearsal, monkeypatch):
    monkeypatch.setattr(study.parity_check, "scores", lambda _: [6] if len(rehearsal) == 2 else [])
    with pytest.raises(ValueError, match="teacher"):
        study.experiment(None, tmp_path, "locked")
    assert len(rehearsal) == 2
    assert not (tmp_path / "forward.json").exists()


def test_incomplete_teacher_evidence_stops_before_timing(tmp_path, rehearsal, monkeypatch):
    monkeypatch.setattr(study.parity_check, "scores", real_scores)
    monkeypatch.setattr(
        study.serve,
        "decode_consistency",
        lambda *args: dict(
            generated=dict(prompt_token_ids=[], token_ids=[], logprobs=[]),
            stream=dict(prompt_token_ids=[], output_token_ids=[], status="pass"),
            checks=[],
        ),
    )
    with pytest.raises(ValueError, match="Incomplete Mini trace"):
        study.experiment(None, tmp_path, "locked")
    assert len(rehearsal) == 1
    assert not (tmp_path / "references.json").exists()


def test_continuation_drift_stops_before_timing(tmp_path, rehearsal, monkeypatch):
    original = study.serve.greedy_batch

    def drifted(prompts, *, max_tokens=16):
        result = original(prompts, max_tokens=max_tokens)
        if len(prompts) == 3 and len(prompts[0]) == 511 and prompts[0][0] == 151:
            result[0]["logprobs"][0] -= 0.11
        return result

    monkeypatch.setattr(study.serve, "greedy_batch", drifted)
    with pytest.raises(ValueError, match="continuation drift"):
        study.experiment(None, tmp_path, "locked")
    assert len(rehearsal) == 1
    assert (tmp_path / "check-512/drift.json").is_file()
    assert not (tmp_path / "forward.json").exists()


def test_incomplete_reference_stops_before_timing(tmp_path, rehearsal, monkeypatch):
    def short(prompts, *, max_tokens=16):
        return [
            dict(prompt_token_ids=prompt, token_ids=prompt[:7], logprobs=[-1.0] * 8) for prompt in prompts
        ]

    monkeypatch.setattr(study.serve, "greedy_batch", short)
    with pytest.raises(ValueError, match="Incomplete Mini reference"):
        study.experiment(None, tmp_path, "locked")
    assert len(rehearsal) == 1
    assert not (tmp_path / "references.json").exists()


@pytest.mark.parametrize("direction", ["both", "forward", "neither", "decode"])
def test_offline_review_rechecks_both_orders(tmp_path, rehearsal, monkeypatch, direction):
    def timed(prompt, ref, tag):
        row = sample(prompt, ref, tag)
        if tag.startswith("1024-") and len(prompt) == 768:
            if direction != "neither" and (direction != "forward" or len(rehearsal) == 4):
                row["ttft_s"] -= 0.1
            else:
                row["ttft_s"] += 0.1
            row["elapsed_s"] = row["ttft_s"] + 0.7
            if direction == "decode":
                row["tpot_s"] += 0.001
                row["elapsed_s"] += 0.007
            row["first"] = row["ttft_s"]
            row["last"] = row["end"] = row["elapsed_s"]
        return row

    monkeypatch.setattr(study.mini_4k, "stream", timed)
    study.experiment(None, tmp_path, "locked")
    report = study.review(tmp_path)
    assert (report["action"] == "review follow-up") == (direction == "both")
    if direction == "forward":
        assert "order reversal 768/ttft" in report["warnings"]
    if direction == "decode":
        assert "reverse regression 768/tpot" in report["warnings"]


@pytest.mark.parametrize("metric", ["queue", "prefill"])
@pytest.mark.parametrize("regressed", ["forward", "reverse"])
def test_offline_review_flags_queue_and_prefill_reversals(
    tmp_path, rehearsal, monkeypatch, metric, regressed
):
    def timed(prompt, ref, tag):
        row = sample(prompt, ref, tag)
        if len(prompt) == 768:
            if not tag.startswith("1024-"):
                row[metric + "_s"] = 0.5
            elif (len(rehearsal) == 4) == (regressed == "forward"):
                row[metric + "_s"] = 0.6
            else:
                row[metric + "_s"] = 0.4
        return row

    monkeypatch.setattr(study.mini_4k, "stream", timed)
    study.experiment(None, tmp_path, "locked")
    report = study.review(tmp_path)
    assert report["action"] == "retain default"
    assert f"order reversal 768/{metric}" in report["warnings"]
    assert f"{regressed} regression 768/{metric}" in report["warnings"]


def test_trace_summary_tolerates_summation_order_but_rejects_tampering(tmp_path, rehearsal):
    study.experiment(None, tmp_path, "locked")
    durations = [0.1 + index * 0.37 + (index % 7) * 1e-4 for index in range(200)]
    naive = 0.0
    for duration in durations:
        naive += duration
    compensated = math.fsum(durations)
    builtin = sum(durations)
    assert naive != compensated
    alternate = compensated if builtin != compensated else naive
    assert alternate != builtin
    changed = False
    for budget in study.BUDGETS:
        directory = tmp_path / f"trace-{budget}"
        for path in (directory / "traces").glob("*.pt.trace.json"):
            trace = read(path)
            events = [event for event in trace["traceEvents"] if event.get("cat") != "kernel"]
            events.extend(
                dict(ph="X", cat="kernel", name=f"kernel-{index}", ts=0, dur=duration)
                for index, duration in enumerate(durations)
            )
            save(path, dict(traceEvents=events))
        kernels = {}
        for phase, sizes in (("prefill", study.LENGTHS), ("decode", (512, 768))):
            for size in sizes:
                key = f"{phase}{size}"
                summary = study.trace_evidence(directory, phase, size, budget)
                totals = {f"kernel-{index}": duration for index, duration in enumerate(durations)}
                shifted = alternate / 1000 / summary["scheduled_tokens"]
                changed = changed or shifted != summary["kernel_ms_per_token"]
                summary["kernel_ms_per_token"] = shifted
                for row in summary["kernels"]:
                    share = 100 * totals[row["name"]] / alternate
                    changed = changed or share != row["share_pct"]
                    row["share_pct"] = share
                kernels[key] = summary
        save(directory / "kernels.json", kernels)
    assert changed
    study.review(tmp_path)

    directory = tmp_path / "trace-512"
    kernels = read(directory / "kernels.json")
    kernels["prefill511"]["kernels"][0]["share_pct"] += 1e-6
    save(directory / "kernels.json", kernels)
    with pytest.raises(ValueError, match="Stale trace summary"):
        study.review(tmp_path)


def test_allocation_gate_requires_mi210_partition_and_device():
    environment = dict(SLURM_JOB_ID="1", SLURM_JOB_PARTITION="MI210")
    device = dict(supported=True, arch="gfx90a", name="AMD Instinct MI210")
    assert study.allocation_error(environment, [device], version_ok=True, default_target=True) is None
    for bad_env in (dict(SLURM_JOB_ID="1", SLURM_JOB_PARTITION="MI250"), dict(SLURM_JOB_ID="")):
        assert study.allocation_error(bad_env, [device], version_ok=True, default_target=True)
    assert (
        study.allocation_error(environment, [device], version_ok=True, default_target=False)
        == "Use the default Mini target without fusion"
    )
    for bad_devices in (
        [],
        [device, device],
        [dict(device, name="AMD Instinct MI250")],
        [dict(device, arch="gfx942")],
        [dict(device, supported=False)],
    ):
        assert (
            study.allocation_error(environment, bad_devices, version_ok=True, default_target=True)
            == "Expected one MI210 gfx90a device and pinned vLLM"
        )
    assert (
        study.allocation_error(environment, [device], version_ok=False, default_target=True)
        == "Expected one MI210 gfx90a device and pinned vLLM"
    )


@pytest.mark.parametrize(
    "bad",
    [
        "clock",
        "order",
        "partial",
        "trace",
        "stream",
        "swapped",
        "summary",
        "token",
        "missing",
        "complete",
        "reference",
        "reference_missing",
        "trace_missing",
        "trace_extra",
    ],
)
def test_inconsistent_evidence(tmp_path, rehearsal, bad):
    study.experiment(None, tmp_path, "locked")
    path = tmp_path / "reverse.json"
    rows = read(path)
    if bad == "clock":
        rows[-1]["tpot_s"] = True
    if bad == "order":
        rows.reverse()
    if bad == "partial":
        rows = rows[:-1]
    if bad == "trace":
        save(tmp_path / "trace-512/kernels.json", {})
    if bad == "stream":
        save(tmp_path / "trace-1024/decode768.json", dict(status="pass", output_token_ids=[9]))
    if bad == "swapped":
        # These two prompts have identical output IDs.
        save(tmp_path / "trace-1024/decode768.json", read(tmp_path / "trace-1024/decode512.json"))
    if bad == "summary":
        save(tmp_path / "reverse-summary.json", {})
    if bad == "token":
        rows[-1]["output_token_ids"][0] += 1
    if bad == "missing":
        (tmp_path / "complete.json").unlink()
    if bad == "complete":
        complete = read(tmp_path / "complete.json")
        complete["trace_budgets"] = [512]
        save(tmp_path / "complete.json", complete)
    if bad == "reference":
        refs = read(tmp_path / "references.json")
        refs["511-0"]["prompt_token_ids"][0] += 1
        save(tmp_path / "references.json", refs)
    if bad == "reference_missing":
        refs = read(tmp_path / "references.json")
        refs.pop("511-0")
        save(tmp_path / "references.json", refs)
    if bad == "trace_missing":
        (tmp_path / "trace-1024/traces/decode768_rank0.pt.trace.json").unlink()
    if bad == "trace_extra":
        save(tmp_path / "trace-512/traces/prefill511_extra.pt.trace.json", dict(traceEvents=[]))
    save(path, rows)
    with pytest.raises((ValueError, FileNotFoundError)):
        study.review(tmp_path)


def test_reject_changed_worker_build(tmp_path, rehearsal, monkeypatch):
    monkeypatch.setattr(study.runtime, "site_hash", lambda: "different")
    with pytest.raises(ValueError, match="dispatch"):
        study.experiment(None, tmp_path, "locked")
    assert len(rehearsal) == 1


def test_checkpoint_identity_drift_stops_run(tmp_path, rehearsal, monkeypatch):
    monkeypatch.setattr(study.catalog, "checkpoint_identity", lambda _: "changed")
    with pytest.raises(ValueError, match="Changed Mini snapshot"):
        study.experiment(None, tmp_path, "locked")
    assert len(rehearsal) == 1
    assert not (tmp_path / "references.json").exists()


def test_wrong_chunk_plan_cannot_complete(tmp_path, rehearsal, monkeypatch):
    original = study.profile.trace_summary

    def changed(*args):
        result = original(*args)
        result["scheduled_steps"] = [dict(tokens=513, launches=0)]
        return result

    monkeypatch.setattr(study.profile, "trace_summary", changed)
    with pytest.raises(ValueError, match="scheduler"):
        study.experiment(None, tmp_path, "locked")
    assert (tmp_path / "reverse-summary.json").is_file()
    assert not (tmp_path / "complete.json").exists()


@pytest.mark.parametrize("fault", ["graph", "kernel_span"])
def test_trace_gate_rejects_graph_or_missing_kernel_span(tmp_path, rehearsal, monkeypatch, fault):
    original = study.profile.trace_summary

    def changed(*args):
        result = original(*args)
        if fault == "graph":
            result["graph_launches"] = 1
        else:
            result.pop("kernel_span_ms")
        return result

    monkeypatch.setattr(study.profile, "trace_summary", changed)
    with pytest.raises(ValueError, match="scheduler"):
        study.experiment(None, tmp_path, "locked")
    assert (tmp_path / "reverse-summary.json").is_file()
    assert not (tmp_path / "complete.json").exists()
