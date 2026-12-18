"""Mini boundary and evidence regressions through the actual cohort reader."""
from collections import Counter

import pytest

from cdna2 import dspark_observe as obs
from cdna2.io import canonical, digest, rows
from scripts import mini_dspark_bench as bench
from scripts.mini_study_dry import Synthetic


def fixture(path, fault=None, width=8, k=7):
    driver = object.__new__(Synthetic)
    driver.long = True
    driver.directory = path
    bench.initialize(path, dict(length=262912))
    driver.open()
    driver.settings = dict(target="bf16")
    driver.hits = lambda _: 262144
    driver.index = 7
    driver.config = "bf16/greedy"
    original = driver.observe

    def corrupt(result, actual):
        original(result, actual)
        files = [obs.SCHEDULE, obs.WORKER, "draft-calls.jsonl"]
        streams = [rows(path/name) for name in files]
        schedule, workers, calls = streams
        issue = schedule[-2]
        slot = issue["slots"][0]
        worker, call = workers[-1], calls[-1]
        # A short final verification cannot commit the seven output tokens
        # in the original fake. Insert a full rejection/recovery step first.
        if width < 7 or not k:
            from copy import deepcopy
            final = width if k else 1
            ids = result[0]["output_token_ids"]
            first, reply = deepcopy(schedule[-2:])
            reply["slots"][0].update(output_tokens=256-final, sampled=7-final,
                                      finish=None, emitted_sha256=digest(ids[249:256-final]))
            schedule[-1]["slots"][0].update(sampled=final, emitted_sha256=digest(ids[-final:]))
            schedule[-2:-2] = [first, reply]
            workers.insert(-1, deepcopy(worker))
            calls.insert(-1, deepcopy(call))
            for event in (issue, schedule[-1], worker, call):
                event["seq"] += 1
            for state in (slot, worker["slots"][0]):
                state.update(output_tokens=256-final, computed=262911-final)
        for record in (slot, worker["slots"][0]):
            record.update(width=width, incoming=width-1)
        mode = "decode-graph" if k else None
        issue["skip_drafts"] = k == 0
        worker.update(requested_steps=k, execution=mode, replays=int(k>0), graph_reqs=int(k>0))
        if not k:
            worker["storage"] = [[0, width]]
        call.update(requested_steps=k, execution=mode, width=width, scheduled=[width],
                    draft_tokens=width-1, padded=8)
        if fault == "incoming":
            slot["incoming"] = 3
        if fault == "slot":
            worker["slots"][0]["slot"] = 1
        if fault == "terminal-replay":
            worker.update(replays=1, graph_reqs=1)
        if fault == "terminal-store":
            worker["storage"] = []
        if fault == "skip":
            issue["skip_drafts"] = True
        if fault == "padding":
            call["padded"] = 16
        if fault == "stream":
            schedule[-1]["slots"][0]["emitted_sha256"] = "bad"
        if fault == "missing":
            workers.pop()
        if fault == "duplicate":
            calls.append(call)
        for name, events in zip(files, streams, strict=True):
            (path/name).write_text("".join(canonical(r)+"\n" for r in events))
    driver.observe = corrupt
    return driver


def measure(driver):
    return driver.measure([dict(input_ids=[2]*262656, max_tokens=256)], 121700, hits=262144)


@pytest.mark.parametrize("fault", ["incoming", "slot", "terminal-replay", "terminal-store", "skip", "padding", "stream",
                                    "missing", "duplicate"])
def test_unproved_cohort(tmp_path, fault):
    with pytest.raises(ValueError):
        measure(fixture(tmp_path/"start-06", fault, k=0 if fault.startswith("terminal") else 7))


@pytest.mark.parametrize("width,k", [(2,7), (3,7), (6,7), (2,0)])
def test_unproved_short(tmp_path, width, k):
    path = tmp_path/"start-06"
    with pytest.raises(ValueError, match="Incomplete DSpark|Unresolved mixed"):
        measure(fixture(path, width=width, k=k))
    from scripts.mini_trace import inspect_phase
    record = inspect_phase(path, "measured-7", 262912)
    assert record["scheduled"] == width and record["incoming"] == width-1
    assert record["requested"] == k and record["padded"] == 8
    assert record["draft_replays"] == int(k>0)
    assert record["synthetic"] and not record["admitted"]
    assert "owner" not in canonical(record) and "sha256" not in canonical(record)


def test_terminal(tmp_path):
    proof = measure(fixture(tmp_path/"start-06", k=0))
    assert Counter(proof["target_widths"])-Counter(proof["draft_widths"]) == {8:1}


def test_wrong_target_padding():
    from scripts.mini_study_driver import replay_counts
    with pytest.raises(ValueError):
        replay_counts("| 8 | 16 | 8 | FULL | 1 |", [dict(draft_widths=[8], target_widths=[8])])


def test_redacted_abort_and_audit(tmp_path):
    from scripts.mini_study import Study, audit
    from scripts.mini_study_cases import Scenario

    class Abort(Scenario):
        def start(self, config, long, path):
            super().start(config, long, path)
            if long:
                self.failing = fixture(path, width=6)

        def run(self, stage, seeds, path):
            if stage == "long":
                measure(self.failing)
            return super().run(stage, seeds, path)

    root = tmp_path/"study"
    with pytest.raises(ValueError, match="Incomplete DSpark"):
        Study(Abort("guard"), root, mixed=False, end=60000, clock=lambda:0).run()
    summary = audit(root)
    assert summary["status"] == "stopped"
    record = summary["attempts"][-1]["boundary"]
    assert record["scheduled"] == 6 and record["requested"] == 7 and record["remaining"] == 6
    assert "owner" not in canonical(record) and "sha256" not in canonical(record)
    assert "Incomplete DSpark" not in canonical(summary)
    from cdna2.io import atomic, save, sha
    record["padded"] = 24
    save(root/"summary.json", summary)
    atomic(root/"summary.sha256", sha(root/"summary.json")+"  summary.json\n")
    with pytest.raises(ValueError, match="boundary diagnostic"):
        audit(root)
