"""CPU-only rehearsal, fallback and evidence tamper checks for the Mini verifier."""
from copy import deepcopy
from types import SimpleNamespace as NS
import sys
from unittest.mock import patch

import pytest

from cdna2 import verifier_dispatch as dispatch, verifier_routes as routing
from cdna2.io import digest, read, rows, save
from scripts import dspark_fake, verifier_rehearse as fake, verifier_round as campaign
from scripts import verifier_select as select, verifier_stage as stage, verifier_study as study


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    root = tmp_path_factory.mktemp("verifier")
    result = fake.rehearse(root, dspark_fake.synthetic())
    assert result["source"] == "synthetic" and result["paired_requests"] == [8, 8]
    assert result["linear"] == 20 and result["expert"] == 4
    return root


def test_replay_and_aggregate(rehearsal):
    captures = [study.verify(rehearsal / f"capture-{n}") for n in (1, 2)]
    assert select.select(rehearsal, "synthetic", captures, synthetic=True) == read(rehearsal / "selection.json")
    with pytest.raises(ValueError):
        select.select(rehearsal, "synthetic", captures)
    for record in captures:
        assert "batches" not in record
        summary = record["routes"]
        for key, group in summary["grouped"].items():
            width, fmt = key.split("/")
            calls = summary["calls"][width]
            assert sum(group["closest"].values()) == calls * (44 if fmt == "nvfp4" else 4)
            assert sum(i * n for i, n in enumerate(group["experts_by_rows"], 1)) == (
                int(width) * 8 * sum(group["closest"].values()))


@pytest.mark.parametrize("fault", ["missing", "order", "stale", "padding", "duplicate", "bad_counts"])
def test_route_corruption(rehearsal, fault):
    root = rehearsal / "capture-2"
    out = root / "dspark-0"
    start = read(out / "dispatch.json")["start_id"]
    items = rows(out / routing.FILE)
    if fault == "missing":
        items.pop()
    elif fault == "order":
        items.reverse()
    elif fault == "stale":
        items[0]["start_sha256"] = "stale"
    elif fault == "padding":
        items[0]["padded"] += 8
    elif fault == "duplicate":
        items.append(items[-1])
    else:
        items[0]["counts"][0][0] += 1
    with patch.object(routing, "rows", side_effect=lambda path: items if path.name == routing.FILE else rows(path)):
        with pytest.raises(ValueError):
            routing.analyse(out, start)


def test_retired_excluded(rehearsal):
    out = rehearsal / "capture-2/dspark-0"
    start = read(out / "dispatch.json")["start_id"]
    events = rows(out / routing.SCHEDULE)
    raw = routing.analyse(out, start)
    record = rows(out / routing.FILE)[0]
    event = next(e for e in events if e["returned"] and e["seq"] == record["seq"])
    event["slots"][0]["retired"] = True
    with patch.object(routing, "rows", side_effect=lambda p: events if p.name == routing.SCHEDULE else rows(p)):
        after = routing.analyse(out, start)
    assert after["excluded"]["retired"] == 1
    assert sum(after["calls"].values()) == sum(raw["calls"].values()) - 1


@pytest.mark.parametrize("fault", ["incomplete", "nonfinite", "reordered", "unknown", "median", "reject_control"])
def test_measurement_corruption(rehearsal, fault):
    data = rows(rehearsal / "linear-8/components.jsonl")
    first = data[0]
    control = first["control"]
    if fault == "incomplete":
        data.pop()
    elif fault == "nonfinite":
        first["samples_us"][control][0] = float("nan")
    elif fault == "reordered":
        data.reverse()
    elif fault == "unknown":
        first["samples_us"]["unknown"] = [1]*15
    elif fault == "median":
        first["median_us"][control] = 9
    else:
        first["rejected"][control] = 1
    with pytest.raises(ValueError):
        select.linear(data, 8)


def test_no_winner_falls_back(rehearsal):
    data = rows(rehearsal / "linear-16/components.jsonl")
    for row in data:
        for k in row["samples_us"]:
            row["samples_us"][k] = [1.0]*15
            row["median_us"][k] = 1.0
    assert not select.linear(data, 16)[0]
    expert = rows(rehearsal / "expert/components.jsonl")
    for row in expert:
        if row["pattern"] == "spread":
            for k in row["samples_ms"]:
                if k != "control":
                    row["samples_ms"][k] = [2.0]*15
                    row["median_ms"][k] = 2.0
    routes = [read(rehearsal / f"capture-{n}/result.json")["routes"] for n in (1, 2)]
    assert not select.experts(expert, routes)[0]
    assert stage.variants({"expert": {}, "linear": {}}) == {}


@pytest.mark.parametrize("fault", ["order", "reuse", "outputs", "capture", "build", "version", "finish", "cases"])
def test_comparison_rejects(rehearsal, fault):
    legs = [read(rehearsal / f"c1-{key}-{idx}/result.json")
            for key, idx in (("control", 0), ("A-both", 0), ("A-both", 1), ("control", 1))]
    if fault == "order":
        legs.reverse()
    elif fault == "reuse":
        legs[1]["start"] = legs[0]["start"]
    elif fault == "outputs":
        legs[2]["reference"] = "changed"
    elif fault == "capture":
        for r in legs[1:3]:
            r["job"]["capture"] = True
    elif fault == "finish":
        legs[2]["batches"][0]["finishes"] = ["length"]
    else:
        legs[2][fault] = "changed"
    with pytest.raises(ValueError):
        study.compare(legs)


def test_target_only(rehearsal, tmp_path, monkeypatch):
    table = read(rehearsal / "selection.json")["table"]
    obj = dispatch.Dispatch(table)
    save(tmp_path / "verifier-enable.json", dict(table=digest(table)))
    md = NS(max_query_len=8, num_actual_tokens=8, query_start_loc=NS(shape=(2,)), seq_lens=NS(shape=(1,)))
    ctx = NS(cudagraph_runtime_mode=NS(name="FULL"), attn_metadata={"layer": md})
    monkeypatch.setitem(sys.modules, "vllm.forward_context", NS(is_forward_context_available=lambda: True,
                                                             get_forward_context=lambda: ctx))
    with obj.target(8):
        assert obj.expert(8, True) == "control"
    obj.enable(tmp_path)
    with obj.target(8):
        assert obj.expert(8, True) == "packed_w13"
        assert obj.expert(16, True) == "control"
        assert obj.linear(8, 0, 128, 2304, None) == tuple(table["linear"]["8/0/128/2304"])
        assert obj.linear(8, 0, 32, 2304, None) is None
    assert obj.expert(8, True) == "control"
    obj.flush()
    assert read(tmp_path / "verifier-dispatch.json")["keys"] == ["expert/8/nvfp4", "linear/8/0/128/2304"]
    for mode in ("PIECEWISE", "NONE"):
        ctx.cudagraph_runtime_mode.name = mode
        with obj.target(8):
            assert obj.expert(8, False) == "control"
    ctx.cudagraph_runtime_mode.name = "FULL"
    ctx.attn_metadata["bad"] = NS(max_query_len=7)
    assert not dispatch.eligible(ctx, 8)
    assert not dispatch.eligible(ctx, 512)


def test_assembly(parity, rehearsal):
    table = read(rehearsal / "selection.json")["table"]
    variants = stage.variants(table)
    assert set(variants) == {"expert", "linear", "both", "A-expert", "A-linear", "A-both"}
    for base, sub in variants.values():
        code = stage.adapt(parity, base, sub)
        assert ("choice=choice" in code["moe.py"]) == bool(sub["expert"])
        assert ("_thin_mm" in code[stage.OPS]) == bool(sub["expert"])
        assert ("verifier_launches.linear" in code["ops/linear.py"]) == bool(sub["linear"])
        assert ("verifier_launches.linear" in code["ops/loop.py"]) == bool(sub["linear"])
        if sub["expert"] and base == "A":
            assert "prepared=maxima, choice=choice" in code["moe.py"]
    for family, key, value in (("linear", "8/0/128/2304", [16, 4, 1]),
                                ("linear", "1/0/128/2304", [16, 4, True]),
                                ("expert", "8/mxfp8", "packed_w2"), ("expert", "16/nvfp4", "evil")):
        broken = deepcopy(table)
        broken[family][key] = value
        with pytest.raises(ValueError):
            stage.adapt(parity, "control", broken)


def test_dry_and_synthetic_refusal(tmp_path, rehearsal):
    args = NS(builds=tmp_path, output=tmp_path, variant="A-both", against="control",
              clients=None, repeats=3, execute=False, step="compare")
    with patch.object(campaign, "launch", side_effect=AssertionError):
        assert campaign.run(args)["starts"] == 8
        args.step = "routes"
        assert campaign.run(args)["starts"] == 2
    with pytest.raises(ValueError):
        campaign.select(rehearsal, tmp_path, "synthetic")
