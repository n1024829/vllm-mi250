"""CPU-only, synthetic replay of native scheduler, worker and client evidence."""

from copy import deepcopy
from shutil import copyfile

import pytest

from cdna2 import dspark_proof as fixed, spec_bench
from cdna2.io import read, rows, save, save_rows
from scripts import dspark_fake as fake, dspark_native_proof as native, dspark_pair as pair


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    root = tmp_path_factory.mktemp("native")
    cases = fake.synthetic()
    cases["a"]["simulate_cap"] = True
    cases["b"]["max_tokens"] = 9  # Its natural EOS is the last allowed token.
    fake.rehearse(root, cases, n=2)
    graph = root / "decode-graph"
    out = graph / "dspark-0"
    plan = read(graph / "plan.json")
    groups = pair.cohorts(plan)
    counters = []
    for name, group in zip(pair.phases(groups), groups, strict=True):
        before, after = (spec_bench.metrics((out / f"{name}-{part}.prom").read_text(), True)
                         for part in ("before", "after"))
        counters.append(pair.delta(before, after, len(group), True))
    return (out, read(out / "dispatch.json")["start_id"], plan, groups, counters,
            rows(out / "batches.jsonl"))


@pytest.fixture
def trial(tmp_path, rehearsal):
    out, *args = rehearsal
    for name in (fixed.WORKER, fixed.SCHEDULE, fixed.CALLS, fixed.PHASE, fixed.MARKER,
                 fixed.LIFETIME, "isolation.json"):
        copyfile(out / name, tmp_path / name)
    return (tmp_path, *deepcopy(args))


def test_cohorts_and_variable_stops(rehearsal):
    out, _, _, _, counters, batches = rehearsal
    proof = native.verify_calls(*rehearsal)
    assert proof == read(out.parent / "result.json")["draft_proofs"][0]
    assert proof["version"] == 3 and proof["requests"] == 8 + 3 + 4
    assert proof["measured_steps"] == sum(c["steps"] for c in counters[3:])
    assert counters[3]["accepted"] == 0
    assert [(r["finish"], r["completion_tokens"]) for r in batches[3]["streams"]] == [
        ("length", 16), ("stop", 9)]
    assert proof["by_phase"]["recovery"]["context_only"] >= 2
    assert proof["by_phase"]["measured-0"]["terminal"] == 1
    assert proof["by_phase"]["measured-0"]["verified_steps"] == counters[3]["steps"]
    assert proof["by_phase"]["measured-0"]["max_live_batch"] == 2


def test_concurrent_admissions_can_arrive_out_of_client_order(trial):
    path = trial[0] / fixed.SCHEDULE
    events = rows(path)
    admissions = next(e for e in events if e["phase"] == "measured-0")
    # Worker order is stable by query width. The two widths here differ.
    admissions["slots"].reverse()
    save_rows(path, events)
    native.verify_calls(*trial)
    admissions["slots"][0]["prompt_sha256"] = admissions["slots"][1]["prompt_sha256"]
    save_rows(path, events)
    with pytest.raises(ValueError, match="prompt"):
        native.verify_calls(*trial)


@pytest.mark.parametrize("phase,finish", [("measured-0", "length"), ("measured-1", "stop")])
def test_acceptance_precedes_trimming(trial, phase, finish):
    out, _, _, _, counters, _ = trial
    path = out / fixed.SCHEDULE
    events = rows(path)
    slot = [e for e in events if e["phase"] == phase][-1]["slots"][0]
    assert slot["finish"] == finish
    # Three extra accepted tokens beyond EOS or cap do not contribute to
    # the committed hash or next position. They do contribute to counters.
    original = slot["sampled"] - 1
    slot["sampled"] += 3
    save_rows(path, events)
    with pytest.raises(ValueError, match="counter"):
        native.verify_calls(*trial)
    c = counters[3 + int(phase[-1])]
    c["accepted"] += 3
    for i in range(original, original + 3):
        c[f"pos{i}"] += 1
    native.verify_calls(*trial)


def test_inflight_return_after_eos_is_required_but_never_credited(trial):
    out = trial[0]
    calls, workers, events = [rows(out / name) for name in (fixed.CALLS, fixed.WORKER, fixed.SCHEDULE)]
    before = native.verify_calls(*trial)
    # Schedule the next verification before consuming the EOS-producing
    # return. Its target width is in the computed position until retirement.
    issue, retired = deepcopy(events[-2:])
    assert retired["slots"][0]["finish"] == "stop" and len(issue["slots"]) == 1
    for records in (calls, workers):
        records.append(deepcopy(records[-1]))
        records[-1]["seq"] += 1
    workers[-1]["slots"][0]["computed"] += 8
    issue["seq"] += 1
    s = issue["slots"][0]
    s.update(computed=s["computed"] + 8, minimum=1, pending_steps=1, placeholders=8)
    events[-1]["slots"][0]["computed"] += 8
    events.insert(-1, issue)
    retired["seq"] += 1
    retired["slots"] = [dict(owner_sha256=s["owner_sha256"], sampled=8, retired=True,
                             proposed=7, verified=7)]
    save_rows(out / fixed.CALLS, calls)
    save_rows(out / fixed.WORKER, workers)
    save_rows(out / fixed.SCHEDULE, events)
    with pytest.raises(ValueError, match="return"):
        native.verify_calls(*trial)
    save_rows(out / fixed.SCHEDULE, [*events, retired])
    after = native.verify_calls(*trial)
    assert after["retired_slots"] == 1 and after["measured_steps"] == before["measured_steps"]
    assert after["by_phase"]["measured-1"]["serial"] == before["by_phase"]["measured-1"]["serial"]
    retired["slots"][0]["emitted_sha256"] = "0"*64
    save_rows(out / fixed.SCHEDULE, [*events, retired])
    with pytest.raises(ValueError, match="Retired"):
        native.verify_calls(*trial)


@pytest.mark.parametrize("file,change", [
    (fixed.SCHEDULE, lambda r: r[0]["slots"][0].pop("prompt_sha256")),
    (fixed.SCHEDULE, lambda r: r[-1]["slots"][0].update(emitted_sha256="a"*64)),
    (fixed.SCHEDULE, lambda r: r[-1]["slots"][0].update(finish="length")),
    (fixed.SCHEDULE, lambda r: r[-1]["slots"][0].update(computed=-1)),
    (fixed.SCHEDULE, lambda r: r[-1]["slots"][0].update(retired=True)),
    (fixed.SCHEDULE, lambda r: r[-2]["slots"][0].update(minimum=1)),
    (fixed.SCHEDULE, lambda r: r.pop(-3)),
    (fixed.SCHEDULE, lambda r: r.insert(-1, r[-2])),
    (fixed.WORKER, lambda r: r[-1].update(replays=0)),
    (fixed.WORKER, lambda r: r[-1].update(requested_steps=0, execution=None)),
    (fixed.WORKER, lambda r: r[-1]["slots"][0].update(owner_sha256="0"*64)),
    (fixed.WORKER, lambda r: r[-1].update(phase="measured-0")),
    (fixed.WORKER, lambda r: r.pop()),
    (fixed.CALLS, lambda r: r[-1].update(observe_requested_steps=True)),
    (fixed.CALLS, lambda r: r[-1].update(execution="eager")),
    (fixed.CALLS, lambda r: r[-1].update(start_id="old")),
])
def test_corrupt_native_record(trial, file, change):
    path = trial[0] / file
    records = rows(path)
    change(records)
    save_rows(path, records)
    with pytest.raises(ValueError):
        native.verify_calls(*trial)


def test_marker_and_counter_downgrades(trial):
    out, _, _, _, counters, _ = trial
    counters[3]["pos1"] = 1
    with pytest.raises(ValueError, match="counter"):
        native.verify_calls(*trial)
    counters[3]["pos1"] = 0
    marker = out / fixed.MARKER
    save(marker, dict(read(marker), version=2))
    with pytest.raises(ValueError, match="marker"):
        native.verify_calls(*trial)
