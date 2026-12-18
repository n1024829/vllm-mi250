"""Selection, deadlines, recovery and replay regressions without an accelerator."""
from copy import deepcopy

import pytest

from cdna2.io import read, sha
from scripts import mini_study as study
from scripts.mini_study_cases import Scenario, exercise, sample
from scripts.mini_study_driver import check_retrieval, check_scores, replay_counts
from scripts.mini_study_dry import fake_recovery
from scripts.mini_study_package import verify_files


@pytest.mark.parametrize("mixed", [True, False])
def test_study_matrix(tmp_path, mixed):
    root = tmp_path/"paths"
    checks = exercise(root, mixed=mixed)
    assert len(checks) == (15 if mixed else 7)
    assert read(root/"timeout/job-01/failure.json")["status"] == "timeout"
    assert read(root/"deadline/summary.json")["starts"] == 0
    assert read(root/"withdraw/summary.json")["short"]["absolute_only"]
    if mixed:
        assert read(root/"split/summary.json")["decisions"][0]["reason"] == "minimax"
        assert read(root/"reversal/summary.json")["decisions"][0]["winner"] == study.BASE
        assert read(root/"unsafe/summary.json")["starts"] == 6
    else:
        for path in root.glob("*/summary.json"):
            assert all(a["config"].startswith("bf16/") and a["stage"] != "safety"
                       for a in read(path)["attempts"])


def screen(*args, **kwargs):
    return sample("screen", study.SEEDS["screen"], *args, **kwargs)


@pytest.mark.parametrize("latency,rate,advance", [
    (.95, .95, True), (1.05, 1.05, True), (.951, 1.049, False),
    (.9, .94, False), (1.06, 1.15, False), (1., 1., False)])
def test_exact_margin(latency, rate, advance):
    assert study.compare(screen(), screen(latency, rate))["advance"] is advance


def test_paired_not_pooled():
    a, b = screen(), screen(.9, 1.1)
    a[0]["requests"][0].update(finish="length", elapsed=1000)
    stats = study.compare(a, list(reversed(b)))
    assert stats["matched_c1"] == 7 and stats["c1_ratio"] == .9 and stats["advance"]
    b[4]["requests"][0].update(finish="length")
    assert not study.compare(a, b)["eligible"]
    with pytest.raises(ValueError, match="matched primary"):
        study.compare(a, screen(cap=True))
    with pytest.raises(ValueError, match="Mismatched"):
        study.compare(a, b[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        study.compare(a, b+b)


def test_group_disagreement_and_long_ranking():
    a, b = screen(), screen(.89)
    b[4]["aggregate_tps"], b[9]["aggregate_tps"] = 1.18, .94
    assert study.compare(a, b)["split"]
    a, b = (sample("long", study.SEEDS["long"], latency) for latency in (1., .8))
    for batch in b:
        for req in batch["requests"]:
            req.update(elapsed=2.)
    assert study.compare(a, b, long=True)["advance"]
    b[0]["requests"][0]["decode_tps"] = .75
    assert study.compare(a, b, long=True)["split"]
    b[0]["expected_hits"] = 245760
    with pytest.raises(ValueError):
        study.validate_batches("long", b)


def test_mismatched_seeds_and_finite_times():
    for k, value in (("seed", 3), ("group", 5), ("clients", 3), ("aggregate_tps", float("nan"))):
        b = screen()
        b[0][k] = value
        with pytest.raises(ValueError):
            study.validate_batches("screen", b)
    assert len(set(sum(study.SEEDS.values(), []))) == 6


def test_full_replay_counts():
    batches = [dict(draft_widths=[32, 24, 16, 8], target_widths=[32, 24, 16, 8, 8])]
    log = "\n".join(f"| {w} | {w} | 0 | FULL | 2 |" for w in (32,24,16,8))
    assert len(replay_counts(log, batches, probe=True)) == 4
    for wrong in (log.replace("FULL", "NONE"), log.replace("24", "32"), log.replace("| 2 |", "| 1 |")):
        with pytest.raises(ValueError):
            replay_counts(wrong, batches, probe=True)


@pytest.mark.parametrize("long", [True, False])
def test_both_recovery_geometries(tmp_path, long):
    fake_recovery(tmp_path, long)
    assert len(read(tmp_path/"isolation.json")["checks"][1]["observed"]["prompt_token_ids"]) == (
        65 if long else 1025)
    with pytest.raises(ValueError):
        fake_recovery(tmp_path, long, fail=True)


def test_safety_and_replay_guards():
    ref = {str(i): dict(prompt=str(i), start=14,
                        scores=[-.1]*(16 if i < 9 else 15), top=[9]*16) for i in range(15)}
    # 230 scores, 39 answer positions.
    for i in range(4):
        ref[str(i)]["scores"].pop()
        ref[str(i)]["start"] -= 1
    assert check_scores(ref, ref) == 0
    for field, value in (("scores", -.21), ("top", 12)):
        bad = deepcopy(ref)
        bad["0"][field][13] = value
        with pytest.raises(ValueError):
            check_scores(ref, bad)
    rows = [dict(label=k, hits=n, scores=[-.1], tokens=1, output="abc", ttft=.2, passed=True)
            for k,n in zip(("amber","cobalt","jade","amber"),(0,262144,262144,262592))]
    check_retrieval(rows, 64)
    with pytest.raises(ValueError):
        check_retrieval(rows, 32)
    rows[-1]["scores"] = [-.5]
    with pytest.raises(ValueError):
        check_retrieval(rows, 64)


def test_extracted_integrity(tmp_path):
    file = tmp_path/"code.py"
    file.write_bytes(b"pass")
    sums = tmp_path/"SHA256SUMS"
    sums.write_text(sha(file)+"  code.py\n")
    lock = sha(sums)
    verify_files(tmp_path, lock)
    with pytest.raises(ValueError):
        verify_files(tmp_path, "a"*64)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_files(tmp_path, lock)
    file.write_bytes(b"pass")
    (tmp_path/"extra").touch()
    with pytest.raises(ValueError):
        verify_files(tmp_path, lock)


@pytest.mark.parametrize("file", ["summary.json", "job-01/result.json", "job-01/batches.jsonl",
                                  "job-02/failure.json"])
def test_changed_evidence(tmp_path, file):
    out = tmp_path/"evidence"
    study.Study(Scenario("sampler-fail"), out, mixed=False, end=60000, clock=lambda: 0).run()
    (out/file).write_text("{}")
    with pytest.raises(ValueError):
        study.audit(out)
