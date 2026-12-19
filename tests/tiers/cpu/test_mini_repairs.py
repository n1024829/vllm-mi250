"""The profile scheduler is isolated from timed loads. No vLLM import required."""
import itertools
import runpy
import sys
from types import SimpleNamespace as NS

import pytest

from cdna2.io import digest, rows, save, save_rows
from scripts import mini100_study as study, mini_dspark_bench as bench, mini_load_dry


def test_profile_admission(tmp_path, monkeypatch):
    class Scheduler:
        def __init__(self):
            self.requests = []

        def add_request(self, request):
            self.requests.append(request)

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.async_scheduler", NS(AsyncScheduler=Scheduler))
    monkeypatch.setenv("CDNA2_EVIDENCE_DIR", str(tmp_path))
    cls = runpy.run_path(str(study.ROOT/"scripts/mini100_profile/cohort.py"))["ProfileScheduler"]
    requests = [NS(prompt_token_ids=[i]*64, max_tokens=64, num_prompt_tokens=64, resumable=False)
                for i in range(4)]
    normal = cls()
    normal.add_request(requests[2])
    assert normal.requests == [requests[2]]
    marker = dict(start_id="test", phase="measured-5")
    save(tmp_path/"draft-phase.json", marker)
    save(tmp_path/"profile-cohort.json", dict(marker=marker, prompts=[digest(r.prompt_token_ids) for r in requests]))
    for order in itertools.permutations(requests):
        scheduler = cls()
        for request in order:
            assert not scheduler.requests
            scheduler.add_request(request)
        assert scheduler.requests == requests
        with pytest.raises(ValueError):
            scheduler.add_request(order[0])
    scheduler = cls()
    scheduler.add_request(requests[0])
    with pytest.raises(ValueError):
        scheduler.add_request(requests[0])
    save(tmp_path/"draft-phase.json", dict(marker, phase="measured-6"))
    with pytest.raises(ValueError):
        scheduler.add_request(requests[1])
    assert not scheduler.requests


def test_work_binds_each_step_and_admission(tmp_path):
    items = [dict(input_ids=[i]*64, max_tokens=64) for i in range(4)]
    spec = dict(kind="profile", length=64, clients=4, seed=181221)
    root, phase, *_ = mini_load_dry.fixture(tmp_path/"test", items, spec, 7)
    path = root/"draft-schedule.jsonl"
    row = dict(proof=dict(requests=[dict(prompt=digest(x["input_ids"])) for x in items]))
    before = study.profile_schedule(root, phase, row)
    log = rows(path)
    log[3]["slots"][0]["sampled"] += 1
    save_rows(path, log)
    assert study.profile_schedule(root, phase, row) != before
    log[0]["slots"].reverse()
    save_rows(path, log)
    with pytest.raises(ValueError, match="reordered"):
        study.profile_schedule(root, phase, row)


def test_drain_fixture_and_missing_live_replay(tmp_path):
    from scripts.mini_study_driver import replay_counts
    assert [x["max_tokens"] for x in bench.drain_probe(False)] == [32, 96, 160, 256]
    assert [x["max_tokens"] for x in bench.drain_probe(True)] == [32, 96, 112, 256]
    save(tmp_path/"mini-dspark.json", dict(sampler="probabilistic"))
    with pytest.raises(ValueError, match="sampler probe"):
        bench.measure(tmp_path, 0, bench.drain_probe(False), 121700, probe=True)
    proof = dict(target_widths=[32, 24, 16, 8], draft_widths=[32, 24, 16])
    log = "\n".join(f"| {w} | {w} | 0 | FULL | 1 |" for w in proof["target_widths"])
    with pytest.raises(ValueError, match="shrinking"):
        replay_counts(log, [proof], probe=True)
    proof["draft_widths"].append(8)
    replay_counts(log, [proof], probe=True)
