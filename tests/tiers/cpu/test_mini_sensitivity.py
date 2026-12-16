from collections import Counter
from types import SimpleNamespace as NS

import pytest

from cdna2.io import digest, read, save
from cdna2.verifier import PATTERNS, histogram
from cdna2.verifier_dispatch import Dispatch
from scripts.mini_sensitivity import COUNT, FIXTURES, fixtures, metrics
from scripts.verifier_select import validate


def test_representative_mix():
    data = read(FIXTURES)["observed"]
    assert tuple(PATTERNS) == ("spread", "pair", "reuse", "skew", "uniform")
    assert {k.rsplit("/", 1)[0] for k in data} == {"1/8", "2/8", "2/16"} and len(data) == 6
    for key, record in data.items():
        width = int(key.split("/")[1])
        original = metrics(record["counts"], record["visits"], width)
        ids = list(fixtures(width, **record))
        assert len(ids) == COUNT and ids == list(fixtures(width, **record))
        h = [histogram(x)["experts_by_rows"] for x in ids]
        after = metrics(list(map(sum, zip(*h, strict=True))), COUNT, width)
        assert abs(original["active"] - after["active"]) < .03
        assert abs(original["sparse"] - after["sparse"]) < .008
        assert sum(abs(a-b) for a,b in zip(original["per_visit"], after["per_visit"])) < 2.1
        ids[0][0][0] = ids[0][0][1]
        with pytest.raises(ValueError):
            histogram(ids[0])
    with pytest.raises(ValueError):
        list(fixtures(8, [0]*16, 1))


def test_linear_only_graph_dispatch(tmp_path, monkeypatch):
    import sys
    table = validate(read(FIXTURES)["shortlist"])
    assert not table["expert"] and Counter(k.split("/")[0] for k in table["linear"]) == {"8": 9, "16": 9}
    gate = Dispatch(table)
    ctx = NS(cudagraph_runtime_mode=NS(name="FULL"), attn_metadata={})
    monkeypatch.setitem(sys.modules, "vllm.forward_context",
                        NS(get_forward_context=lambda: ctx, is_forward_context_available=lambda: True))
    save(tmp_path/"verifier-enable.json", {"table": digest(table)})
    gate.enable(tmp_path)
    for width in (8, 16):
        md = NS(max_query_len=8, num_actual_tokens=width, query_start_loc=NS(shape=(width//8+1,)),
                seq_lens=NS(shape=(width//8,)))
        ctx.attn_metadata = {"layer": md}
        with gate.target(width):
            for key, choice in table["linear"].items():
                args = list(map(int, key.split("/")))
                assert gate.linear(*args, None) == (tuple(choice) if width == args[0] else None)
            for streams in (1, 3):
                assert gate.linear(width, streams, 4608, 64, None) is None
            assert gate.expert(width, True) == "control"
        md.num_prefills = 1
        with gate.target(width):
            assert gate.linear(width, 0, 32, 2304, None) is None
        md.num_prefills = 0
        for rows, query, mode in ((1, 1, "FULL"), (width, 8, "NONE"), (width, 4, "FULL")):
            ctx.cudagraph_runtime_mode.name = mode
            md.max_query_len = query
            with gate.target(rows):
                assert gate.linear(rows, 0, 32, 2304, None) is None
        ctx.cudagraph_runtime_mode.name = "FULL"
    gate.flush()
    assert read(tmp_path/"verifier-dispatch.json")["keys"] == sorted("linear/"+k for k in table["linear"])
    assert gate.linear(8, 0, 32, 2304, None) is None


def test_separate_sensitivity():
    from cdna2.verifier import expert_arms
    from scripts.mini_sensitivity import representative, sensitivity
    from scripts.verifier_select import experts

    rows = []
    for width in (8, 16):
        for fmt in ("nvfp4", "mxfp8"):
            for pattern, ids in representative(width, fmt):
                samples = {key:[1.]*15 for key in expert_arms(fmt=="nvfp4")}
                rows.append(dict(**histogram(ids), format=fmt, pattern=pattern,
                                 samples_ms=samples, median_ms=dict.fromkeys(samples, 1.)))
    assert len(sensitivity(rows)) == 6
    with pytest.raises(ValueError):
        experts(rows, [])
    with pytest.raises(ValueError):
        sensitivity(rows[:-1])
    rows[-1]["active"] += 1
    with pytest.raises(ValueError):
        sensitivity(rows)


def test_linear_fresh_wins_and_fallback(tmp_path):
    from cdna2 import linear_rotation as rotation, linear_timing as linear
    from cdna2.io import save_rows, sha
    from scripts.mini_linear_case import review
    from scripts.verifier_select import name

    prior = read(FIXTURES)["shortlist"]["linear"]
    budget = 64*rotation.MIB
    for width in (8,16):
        pairs = []
        for s,n,k,fp in linear.shapes():
            slots, size, reps = linear.rotation(s,n,k,budget)
            names = [name(v) for v in linear.launches(s,n)]
            winner = name(prior.get(f"{width}/{s}/{n}/{k}", [16,1,False]))
            samples = {key:[2.]*15 for key in names}
            wins = 9 if n == 32 else 10
            samples[winner] = [1.]*wins + [3.]*(15-wins)
            hot = dict(tokens=width, streams=s, n=n, k=k, slots=slots, graph_launches=reps,
                       dtype="torch.float32" if fp else "torch.bfloat16", weight_bytes=size//slots,
                       samples_us=samples, median_us={key:v[0] for key,v in samples.items()},
                       rotation=False, control=names[0], rejected={})
            cold = dict(hot, rotation=True, weight_bytes=size)
            pairs.append(dict(reuse=hot, rotated=cold, comparison=rotation.compare(hot,cold,budget)))
        dest = tmp_path/f"rotate-{width}"
        dest.mkdir()
        save(dest/"config.json",dict(tokens=width, build_sha256="a"*64, budget=budget, l2_reported_bytes=None,
             vllm="0.35.0", devices=[dict(name="MI210 fixture", arch="gfx90a", supported=True)]))
        save_rows(dest/"components.jsonl",pairs)
        save(dest/"complete.json",dict(cases=11, config=sha(dest/"config.json"),
                                       measurements=sha(dest/"components.jsonl")))
    from scripts.mi210.decode_queue import win_counts
    receipt = win_counts(dest, width)
    assert len(receipt) == 11 and sum(row[-1] for row in receipt) == 8
    assert all(row[6:8] == [10, 10] for row in receipt if row[-1])
    result = review(tmp_path, "a"*64)
    assert len(result["table"]["linear"]) == 16 and not result["table"]["expert"]
    assert not any("/4608/64" in k or "/32/2304" in k for k in result["table"]["linear"])
    assert not result["execution_authorized"] and len(result["comparisons"]) == 2
    with pytest.raises(ValueError):
        review(tmp_path,"b"*64)
    pairs[-1]["rotated"]["samples_us"][names[0]].pop()
    save_rows(dest/"components.jsonl",pairs)
    with pytest.raises(ValueError):
        review(tmp_path,"a"*64)


def test_forward_accounting_rejects_missing_order():
    from scripts.mini_cpu_results import ARMS, WIDTHS, forwards
    data = dict(cpu_only=True, complete=True, pairs=2, steps=1, comparisons=[
        dict(tokens=n, hidden_routes_ids=[1,2], samples=[
             dict(mode=m, prompt=2., generation=[1.]) for m in (*ARMS,*reversed(ARMS))]) for n in WIDTHS])
    assert forwards(data)["seconds_per_generation_step"]["reuse"]["speedup"]["n"] == 16
    data["comparisons"][0]["samples"].pop()
    with pytest.raises(ValueError):
        forwards(data)
