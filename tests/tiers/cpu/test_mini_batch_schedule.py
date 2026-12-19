"""Batch width depends on the previous scheduling step, including admissions."""
import io
import json
import pytest

from cdna2 import dspark_observe as obs
from cdna2.io import rows, save_rows
from scripts.mini_batch_schedule import simulate
from scripts.mini_batch_sites import POLICIES
from scripts import mini_batch_study as study
from scripts.mini_load_device import reduce_phase
from scripts.mini_load_dry import fixture
from scripts.mini_study_driver import replay_counts

LOOKUP = [0, 7, 7, 4, 4]


def test_shrink_keeps_incoming_width_for_one_step():
    # Four requests verify four. The survivor uses four once more, then seven.
    row = simulate([[0], [0], [0], [0, 0, 0]], 4, LOOKUP)
    assert row == dict(decode_steps=3, mixed_steps=0, four_steps=2,
                       verification_rows=4*5+5+8, continuation_tokens=6)


def test_refill_counts_prefill_for_next_budget_only():
    # The replacement prefills while the two survivors finish. Its first
    # decode still carries four proposals from the three-request step.
    row = simulate([[0], [0, 0], [0, 0], [0, 0]], 3, LOOKUP)
    assert row == dict(decode_steps=4, mixed_steps=1, four_steps=3,
                       verification_rows=3*5+2*5+5+8, continuation_tokens=7)


def test_trim_uses_seven_draft_matches_and_respects_end_of_sequence():
    chain = list(range(7, 0, -1))
    fixed = simulate([chain]*4, 4, [0, 7, 7, 7, 7])
    batch = simulate([chain]*4, 4, LOOKUP)
    assert fixed["continuation_tokens"] == batch["continuation_tokens"] == 28
    assert fixed["verification_rows"] == 32 and batch["verification_rows"] == 40
    assert fixed["decode_steps"] == 1 and batch["decode_steps"] == 2


@pytest.mark.parametrize("clients", [0, 5])
def test_unsupported_load(clients):
    with pytest.raises(ValueError):
        simulate([[0]], clients, LOOKUP)


def evidence(path, policy):
    items = [dict(input_ids=[i]*32, max_tokens=n) for i, n in enumerate((8, 40, 80, 150))]
    return fixture(path, items, dict(clients=4, seed=123, kind="drain"), 7, batch_policy=policy)


@pytest.mark.parametrize("arm", ["batch", "trim4"])
def test_shrinking_graph_proof(tmp_path, arm):
    policy = POLICIES[arm]
    result = reduce_phase(*evidence(tmp_path/arm, policy), batch_policy=policy)
    proof, counts = result["proof"], result["metrics"]["graphs"]
    assert set(proof["draft_widths"]) == {8, 16, 24, 32}
    assert set(counts) == ({"20", "15", "10", "16", "8"} if arm == "batch" else {"20", "15", "10", "5"})
    log = "\n".join(f"| {w} | {w} | 0 | FULL | {n} |" for w, n in counts.items())
    assert replay_counts(log, [proof]) == counts
    with pytest.raises(ValueError, match="Missing target"):
        replay_counts(log.replace("| 10 | 10 |", "| 10 | 15 |"), [proof])


def test_four_to_one_replays_five_before_eight(tmp_path):
    # Three streams finish together on the second decode step.
    items = [dict(input_ids=[i]*32, max_tokens=n) for i, n in enumerate((5, 7, 9, 64))]
    policy = POLICIES["batch"]
    args = fixture(tmp_path/"shrink", items, dict(clients=4, seed=12, kind="drain"), 7, batch_policy=policy)
    proof = reduce_phase(*args, batch_policy=policy)["proof"]
    assert proof["live_targets"][:4] == [20, 20, 5, 8]
    assert proof["draft_widths"][:4] == [32, 32, 8, 8]
    counts = {w: proof["target_widths"].count(w) for w in (20, 5, 8)}
    log = "\n".join(f"| {w} | {w} | 0 | FULL | {n} |" for w, n in counts.items())
    assert replay_counts(log, [proof])["5"] == 1


@pytest.mark.parametrize("fault", ["budget", "incoming", "slot", "worker", "fallback", "counter", "partial"])
def test_batch_refusals(tmp_path, fault):
    policy = POLICIES["batch"]
    args = evidence(tmp_path/fault, policy)
    root, _, _, _, _, after, *_ = args
    events = rows(root/obs.SCHEDULE)
    workers = rows(root/obs.WORKER)
    step = next(i for i, r in enumerate(workers) if len(r["slots"]) == 2 and r["slots"][0]["incoming"] == 4)
    issue, ret = events[step*2:step*2+2]
    worker = workers[step]
    if fault == "budget":
        issue["configured_steps"] = 4
    elif fault == "incoming":
        issue["slots"][0]["incoming"] = worker["slots"][0]["incoming"] = 7
    elif fault == "slot":
        worker["slots"][0]["slot"] = worker["slots"][1]["slot"]
    elif fault == "worker":
        worker["requested_steps"] = 4
    elif fault == "fallback":
        worker["replays"] = 0
    elif fault == "counter":
        after["verified"] -= 1
    else:
        ret["slots"][0]["verified"] -= 1
    save_rows(root/obs.SCHEDULE, events)
    save_rows(root/obs.WORKER, workers)
    with pytest.raises(ValueError):
        reduce_phase(*args, batch_policy=policy)


def test_cancel_waits_for_both_gauges(monkeypatch):
    stream = io.BytesIO(b'data: {"choices":[{"token_ids":[10],"finish_reason":null}]}\n')
    gauges = iter(((1, 0), (0, 1), (0, 0)))

    def fetch(req, timeout):
        if isinstance(req, str):
            assert req.endswith("/metrics") and stream.closed
            running, waiting = next(gauges)
            return io.BytesIO((f"vllm:num_requests_running{{}} {running}\n"
                               f"vllm:num_requests_waiting{{}} {waiting}\n").encode())
        body = json.loads(req.data)
        assert body["temperature"] == 0 and body["stream"] and body["ignore_eos"]
        return stream

    monkeypatch.setattr(study.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    study.cancel_probe()
    assert next(gauges, None) is None


def test_reject_truncated_draft_grid_and_wrong_runtime(monkeypatch):
    driver = object.__new__(study.BatchDevice)
    driver.settings = {"batch_policy": POLICIES["batch"]}
    spec = dict(num_speculative_tokens_per_batch_size=POLICIES["batch"], num_speculative_tokens=7)
    info = dict(scheduler_config=dict(async_scheduling=True), speculative_config=spec,
                compilation_config=dict(max_cudagraph_capture_size=20))
    monkeypatch.setattr(study.serve, "call", lambda _: {"vllm_config": info})
    with pytest.raises(ValueError, match="graph cap"):
        driver.admit()
    info["compilation_config"]["max_cudagraph_capture_size"] = 32
    spec["num_speculative_tokens_per_batch_size"] = POLICIES["trim4"]
    with pytest.raises(ValueError, match="draft budget"):
        driver.admit()


def test_staggered_growth_requires_joint_decode(tmp_path, monkeypatch):
    driver = object.__new__(study.BatchDevice)
    driver.directory = tmp_path
    spec = dict(kind="drain", seed=12)
    monkeypatch.setattr(study.load, "fetch", lambda *args: args)
    assert driver.send({}, 2, spec, "measured-0", False) == ({}, 14, True, False)
    calls = tmp_path/"draft-calls.jsonl"
    save_rows(calls, [dict(phase="measured-0", num_reqs=2, has_prefill=True)])
    clock = iter([0, 1, 32])
    monkeypatch.setattr(study.time, "monotonic", lambda: next(clock))
    with pytest.raises(ValueError, match="two-client"):
        driver.send({}, 0, spec, "measured-0", False)
    save_rows(calls, [dict(phase="measured-0", num_reqs=2, has_prefill=False)])
    clock = iter([0, 1])
    assert driver.send({}, 0, spec, "measured-0", False) == ({}, 12, True, False)
