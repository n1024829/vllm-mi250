"""Cross-check the offline plan with every dependency edge submitted by the controller."""

import itertools

import pytest

from scripts import pr_night as night
from scripts import pr_night_nano as nano
from scripts import pr_night_simulate as sim


def test_reservations_and_afterok_without_external_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No Slurm, GitHub or model calls allowed")

    for name in ("run", "github", "decision", "key"):
        monkeypatch.setattr(night, name, forbidden)
    report = sim.simulate()
    assert report["simulation"] and report["elapsed_minutes"] == 720
    assert report["gpu_minutes"] == {"MI210": 20, "MI250": 2030}
    stages = report["stages"]
    assert {name for name, row in stages.items() if row["start"] == 0} == {
        "nano-graph",
        "nano-ref-graph",
        "nano-integrated-graph",
        "nano-c1",
    }
    jobs = {name: str(i) for i, name in enumerate(stages, 10)}
    for name, row in stages.items():
        ids = [jobs[k] for k in row["needs"]]
        argv = night.slurm_args(".", "test", name, needs=ids)
        assert f"--time={row['minutes']}" in argv
        assert f"--partition={row['partition']}" in argv
        if ids:
            assert "--dependency=afterok:" + ":".join(ids) in argv
        assert row["state"] == "finished" and row["end"] - row["start"] == row["minutes"]


@pytest.mark.parametrize("fail", nano.STAGES)
def test_fault_propagation_and_capacity_limits(fail):
    for mi210, mi250 in itertools.product((0, 1), range(5)):
        report = sim.simulate(mi210=mi210, mi250=mi250, fail=[fail])
        stages = report["stages"]
        assert (report["elapsed_minutes"] is None) == any(r["state"] == "pending" for r in stages.values())
        for name, row in stages.items():
            parents = [stages[k] for k in row["needs"]]
            if any(p["state"] in {"failed", "cancelled"} for p in parents):
                assert row["state"] == "cancelled" and "start" not in row
            if "start" not in row:
                continue
            assert row["state"] == ("failed" if name == fail else "finished")
            assert all(p["state"] == "finished" and p["end"] <= row["start"] for p in parents)
            active = sum(
                r["partition"] == row["partition"] and "start" in r and r["start"] <= row["start"] < r["end"]
                for r in stages.values()
            )
            assert active <= (mi210 if row["partition"] == "MI210" else mi250)


@pytest.mark.parametrize("reject", nano.STAGES)
def test_partial_submission(reject):
    stages = sim.simulate(reject=reject)["stages"]
    split = list(stages).index(reject)
    assert [r["state"] for r in stages.values()] == (
        ["finished"] * split + ["rejected"] + ["not-submitted"] * (len(stages) - split - 1)
    )


def test_stale_branch_and_unavailable_partition():
    report = sim.simulate(stale=[19])
    assert report["stages"]["nano-graph"]["state"] == "finished"
    assert report["stages"]["nano-wide"]["state"] == "ineligible"
    assert report["stages"]["nano-extended"]["state"] == "ineligible"
    assert sim.simulate(mi250=1)["elapsed_minutes"] == 2040
    drained = sim.simulate(mi250=0)
    assert drained["elapsed_minutes"] is None
    assert drained["gpu_minutes"] == {"MI210": 0, "MI250": 0}
    assert all(r["state"] == "pending" for r in drained["stages"].values())


def test_graph_tracks_every_eligible_and_blocked_edge():
    output = sim.dot(sim.simulate(fail=["nano-ref"]))
    assert "Simulation only" in output
    assert "nano-extended #21 MI250 180m cancelled" in output
    edges = {line.strip() for line in output.splitlines() if " -> " in line}
    assert edges == {
        f'"{parent}" -> "{name}";' for name, stage in nano.STAGES.items() for parent in stage.needs
    }


@pytest.mark.parametrize("needs", [("nano-graph",), ("missing",), ("nano-ref",)])
def test_invalid_dependency_order(monkeypatch, needs):
    monkeypatch.setitem(nano.STAGES, "nano-graph", nano.STAGES["nano-graph"]._replace(needs=needs))
    with pytest.raises(ValueError, match="dependency"):
        sim.simulate()
