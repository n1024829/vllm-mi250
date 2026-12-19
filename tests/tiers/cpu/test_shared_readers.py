import ast
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from cdna2.io import digest, save, save_rows
from scripts.mi210 import reader_history as history, reader_report as report, reader_sites as sites
from scripts.mi210.reader_package import trace_fixture
from scripts.mi210.reader_study import matrix, run


def test_capacity():
    one, four = history.model(1), history.model(4)
    assert [one["full_reader_launches"], four["full_reader_launches"]] == [8, 16]
    assert one["all_partial_bytes"] < 2**30 < four["all_partial_bytes"]
    assert four["max_partial_bytes"] < 2**30
    assert four["prefix_kv_read_bytes"] == 32*2**30
    assert four["zero_bytes_avoidable"] == 4*one["zero_bytes_avoidable"]
    assert four["zero_bytes_avoidable"] < four["all_partial_bytes"]*8


def test_matrix():
    for order in (0, 1):
        specs = list(matrix(order))
        assert len(specs) == 14
        assert [len(row[2]) for row in specs[-2:]] == [1, 4]
        assert [r[0] for r in specs[-4:-2]][::1-2*order] == ["grouped", "refill"]
        assert specs[10][1:] == specs[11][1:]
        for n in (1, 4):
            assert Counter((s, i) for k, s, ids in specs if k == "matched" and len(ids) == n for i in ids
                           ) == Counter((121705+(i-1)//4, i) for i in range(1, 9))
    with pytest.raises(ValueError):
        run(None, None, None, "control", 0, None, 14399, clock=lambda: 0)


@pytest.mark.parametrize("arm", sites.ARMS)
def test_reader_dispatch(parity, arm):
    # Exercise the patched host launch code without importing vLLM, torch or Triton.
    source = sites.attention(parity["ops/attention.py"], arm)
    tree = ast.parse(source)
    compile(tree, "reader", "exec")
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("_launch", "_target_tiles", "_partial_bytes", "eligible")]
    calls = []
    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def record(*args, **kw):
                expected = {"mfma16": 16, "kq16": 16, "kq32": 32}.get(self.name)
                assert kw.get("matrix_instr_nonkdim") == expected
                if expected:
                    assert kw["num_warps"] == 4 and kw["BLOCK_N"] == 64
                calls.append((self.name, grid, kw["BLOCK_Q"], args[4].allocation, args[5].allocation))
            return record

    class Tensor:
        def __init__(self, shape, allocation=None):
            self.shape = shape
            self.allocation = allocation

        def stride(self, i):
            return 1

        def new_zeros(self, shape, **kwargs):
            return Tensor(shape, "zero")

        def new_empty(self, shape, **kwargs):
            return Tensor(shape, "empty")

        def new_full(self, shape, value, **kwargs):
            return Tensor(shape, value)

    ns = dict(torch=SimpleNamespace(Tensor=Tensor, float32=float), _LOG2E=1.4427, _BLOCK_N=64,
              _DECODE_BLOCK_M=64, _PARTIAL_LIMIT=2**30, _rel_attention_kernel=Kernel("original"),
              triton=SimpleNamespace(cdiv=lambda a, b: -(-a//b), next_power_of_2=lambda a: 1 << (a-1).bit_length()))
    ns["_reader_"+arm] = Kernel(arm)
    exec(compile(tree, "reader", "exec"), ns)
    for n, kv, splits in ((1, 8, 26), (4, 4, 128)):
        for rows, width, window, pages, draft, selected in (
                (8*n, 8, -1, 8217, False, True), (8*n, 8, 1023, 8217, False, False),
                (8*n, 8, -1, 128, False, False), (8*n, 8, -1, 8217, True, False),
                (8*n, 16, -1, 8217, False, False), (8*n-1, 8, -1, 8217, False, False)):
            cache = Tensor((8300, 32, kv, 128))
            ns["_launch"](Tensor((rows, 3*kv, 128)), cache, cache, Tensor((rows, 3*kv, 1280)),
                          None, None, Tensor((n, pages)), Tensor((n,)), Tensor((n+1,)), width,
                          1., window, draft, splits)
            name, grid, q, allocation, mass = calls.pop()
            assert name == (arm if selected else "original")
            assert grid == ((n, splits, kv) if selected and arm == "adjacent" else (splits, kv, n))
            if not draft:
                assert q == (8 if selected and arm in ("q8", "kq16", "kq32") else 16)
                assert allocation == ("empty" if selected and arm == "empty" else "zero")
                assert mass == float("-inf")


@pytest.mark.parametrize("arm", sites.ARMS)
@pytest.mark.parametrize("n", (1, 4))
def test_traces(arm, n):
    events = trace_fixture(arm, n)
    result = report.profile(events, arm, n)
    assert result["gpu"]["overlap_us"] > 0
    with pytest.raises(ValueError, match="dispatch"):
        report.profile(events[1:], arm, n)
    events[0]["name"] = "_reader_unknown"
    with pytest.raises(ValueError, match="Wrong full"):
        report.profile(events, arm, n)


def test_cache_and_clocks(tmp_path):
    phase = "measured-8"
    hits = [dict(phase=f"measured-{i}", hit=h, prompt=262656, bound=262655, same_key=True, draft_groups=1)
            for i, h in enumerate((0, 262144, 262144, 262624, 262144), 3)]
    hits.append(dict(phase=phase, hit=262144, prompt=262176, bound=262175, same_key=True, draft_groups=1,
                     owner_sha256="id"))
    save_rows(tmp_path/"cache-lookups.jsonl", hits)
    save_rows(tmp_path/"queue.jsonl", [dict(owner="id", queued=1.25)])
    save_rows(tmp_path/"admit.jsonl", [dict(owner="id", admitted=1.5)])
    save_rows(tmp_path/"draft-schedule.jsonl", [dict(phase=phase, returned=False, slots=[
        dict(prompt_sha256="p", owner_sha256="id", admitted=True, prompt_tokens=262176)])])
    save(tmp_path/(phase+"-clock.json"), [dict(prompt="p", start=1., first=2., last=5., end=5.,
                                              hits=262144, tokens=256)])
    batch = dict(kind="matched", phase=phase, aggregate_tps=64.,
                 requests=[dict(prompt="p", ttft=1., elapsed=4., decode_tps=85.)])
    assert report.clocks(tmp_path, [batch])[0]["queue"] == .25
    save_rows(tmp_path/"admit.jsonl", [dict(owner="id", admitted=1.1)])
    with pytest.raises(ValueError, match="clock"):
        report.clocks(tmp_path, [batch])
    hits[-1]["hit"] = 245760
    save_rows(tmp_path/"cache-lookups.jsonl", hits)
    with pytest.raises(ValueError, match="boundary"):
        report.clocks(tmp_path, [batch])


def test_matched_parity():
    base = dict(arm="control", order=0, plan="p", synthetic=False, batches=[],
                retrieval=[dict(output="same", scores=[-.1])]*4,
                warm_512=dict(requests=[dict(prompt="p", output="o", tokens=256, finish="length")]))
    for index, (kind, seed, ids) in enumerate(matrix(0), 8):
        base["batches"].append(dict(phase=f"measured-{index}", seed=seed, indices=ids, clients=min(4, len(ids)),
            kind=kind, aggregate_tps=40., load=dict(refill_tps=42.), requests=[
                dict(prompt=digest(i), output=digest([i]), tokens=256, finish="length", ttft=1.,
                     elapsed=10., decode_tps=30.) for i in ids]))
    candidate = dict(deepcopy(base), arm="empty")
    assert report.compare(base, candidate)["matched/4/decode_tps"]["median"] == 1
    assert not report.screen(report.compare(base, candidate))
    with pytest.raises(ValueError, match="synthetic"):
        report.summarize(dict(base, synthetic=True))
    for b in candidate["batches"]:
        if b["clients"] == 4:
            b["load"]["refill_tps"] *= 1.1
            for r in b["requests"]:
                r["decode_tps"] *= 1.1
    assert report.screen(report.compare(base, candidate))
    for b in candidate["batches"]:
        if b["clients"] == 1:
            b["requests"][0]["ttft"] *= 1.06
    assert not report.screen(report.compare(base, candidate))
    for field, value in (("order", 1), ("synthetic", True), ("plan", "stale")):
        with pytest.raises(ValueError):
            report.compare(base, dict(candidate, **{field: value}))
    candidate["batches"][0]["requests"][0]["output"] = digest("changed")
    with pytest.raises(ValueError, match="output"):
        report.compare(base, candidate)


def test_reader_program_order(parity):
    # Exercise the actual staged ID mapping over one complete bounded head group.
    code = sites.attention(parity["ops/attention.py"], "adjacent")
    fn, = [f for f in ast.parse(code).body if isinstance(f, ast.FunctionDef) and f.name == "_reader_adjacent"]
    assigns = {n.targets[0].id: compile(ast.Expression(n.value), "program", "eval")
               for n in ast.walk(fn) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
               and n.targets[0].id in ("req", "kv_head", "split") and isinstance(n.value, ast.Call)
               and ast.unparse(n.value).startswith("tl.program_id")}
    original = [(r, h, s) for r in range(4) for h in range(4) for s in range(128)]
    actual = []
    for h in range(4):
        for s in range(128):
            for r in range(4):
                ns = dict(tl=SimpleNamespace(program_id=(r, s, h).__getitem__))
                actual.append(tuple(eval(assigns[k], ns) for k in ("req", "kv_head", "split")))
    assert sorted(actual) == original
    assert actual[1] == original[512] and actual[3] == original[1536]
