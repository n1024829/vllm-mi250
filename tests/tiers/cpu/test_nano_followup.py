"""Failure handling for the one-load diagnostics, MTP and the profile review."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from cdna2.io import read, save, sha
from scripts.mi210 import nano_full as full, nano_rollback, nano_profile, profile_gate


@pytest.mark.parametrize("dtype", ["uint8", "bfloat16", "float32"])
def test_cache_check_bounds_strided_copies(monkeypatch, dtype):
    torch = pytest.importorskip("torch")
    # Two full chunks and one tail row. Padding is dirty and outside the view.
    storage = torch.ones((9, 1024, 1026), dtype=getattr(torch, dtype))
    view = storage[:, :, 1:-1].transpose(1, 2)
    view.zero_()
    chunks = []

    def count(chunk):
        assert chunk.is_contiguous() and chunk.storage_offset() == 0
        assert chunk.numel() * chunk.element_size() <= 16 * 2**20
        chunks.append(len(chunk))
        return torch.count_nonzero(chunk)

    monkeypatch.setattr(torch.Tensor, "count_nonzero", count)
    assert full.cache_is_zero([view])
    assert chunks == [4, 4, 1]
    for row in (0, 3, 4, 8):
        view[row, -1, -1] = 1
        assert not full.cache_is_zero([view])
        view[row, -1, -1] = 0
    assert storage[:, :, 0].all() and storage[:, :, -1].all()
    if dtype == "float32":
        view[-1, -1, -1] = float("nan")
        assert not full.cache_is_zero([view])


def test_decode_attribution():
    def event(cat,name,t,d,c=None):
        return dict(cat=cat, name=name, tid=1, ts=t, dur=d, ph="X", args={"correlation":c})
    events = [event("user_annotation","nano/decode",0,30), event("user_annotation","nano/routed",1,12),
              event("user_annotation","nano/partial",3,7), event("cuda_runtime","launch",5,1,11),
              event("hip_runtime","launch",12,1,13), event("kernel","a",14,6,11),
              event("kernel","b",16,6,13), event("kernel","c",25,2,17)]
    result = nano_profile.analyse(events[::-1])
    assert result["groups"]["partial"]["busy_us"] == result["groups"]["routed"]["busy_us"] == 6
    assert result["busy_us"] == 10 and result["uncovered_us"] == 3
    assert result["groups"]["unattributed"]["launches"] == 1
    with pytest.raises(ValueError):
        nano_profile.analyse(events[:2])


def test_guard_modes():
    for flags in [dict(head_graph=True), dict(diagnostic_suite=True,trace=True),
                  dict(diagnostic_suite=True,serial_projections=True)]:
        with pytest.raises(ValueError):
            full.run(NS(**flags))


@pytest.mark.parametrize("failures", [0,1,2,3])
def test_one_load_suite(tmp_path, monkeypatch, failures):
    bank = NS(precise_bf16=False,precise_gdp=False,observer=None)
    target = NS(model=bank,compute_logits=lambda _:None)
    report = dict(serial_projections=True,trace=True,depth=0,status="running",recurrent_probe=True)
    modes, resets = [], []
    def fake_passes(llm,b,params,expected,out,report,prefix):
        modes.append((b.precise_bf16,b.precise_gdp))
        if len(modes) <= failures:
            raise full.NumericalMismatch("different token")
    def generate(engine, prompt, request_id, params, **kw):
        assert not bank.precise_bf16 and not bank.precise_gdp
        if "profile_out" in kw:
            save(tmp_path/"profile.json",{})
        return dict(tokens=[2],scores=[-.1],finish="stop")
    monkeypatch.setattr(full,"clear_state",lambda *_:resets.append(True) or 72)
    monkeypatch.setattr(full,"passes",fake_passes)
    monkeypatch.setattr(full,"generate",generate)
    args = (NS(llm_engine=object()),target,NS(clone=lambda:None),{},tmp_path,report)
    if failures:
        with pytest.raises(full.NumericalMismatch):
            full.suite(*args)
        assert read(tmp_path/"precise/summary.json")["status"] == ("complete" if failures==1 else "failed")
    else:
        full.suite(*args)
    assert modes == [(False,False),(True,False),(True,True)][:failures+1]
    assert len(resets) == len(modes)+2
    assert read(tmp_path/"serial/summary.json")["trace"]
    def fault(*args, **kwargs):
        raise RuntimeError("OOM")
    monkeypatch.setattr(full,"passes",fault)
    with pytest.raises(RuntimeError,match="OOM"):
        full.suite(*args[:-2],tmp_path/"serial",report)
    assert not (tmp_path/"serial/precise").exists()


def test_native_mtp_committed_suffix():
    def state(i,j):
        row = dict(layer=i, residual=[f"x{j}"], routes=[[j]] if i%2 else [])
        if i < 32:
            row.update(conv=f"c{j}",memory=f"m{j}")
        if 32 <= i < 40:
            row.update(kv=f"k{j}")
        return row
    serial = [state(i,j) for j in range(4) for i in range(44)]
    actual = deepcopy(serial[:44])
    for start in (1,2):
        for i in range(44):
            r = dict(layer=i)
            for key,val in state(i,start).items():
                if key != "layer":
                    r[key] = [state(i,j)[key][0] if isinstance(val,list) else state(i,j)[key]
                              for j in (start,99 if start==1 else 3)] if val else []
            if i < 32:
                r["incoming"] = 1
            if 32 <= i < 40:
                r["ends"] = [6+start,7+start]
            actual.append(r)
    result = nano_rollback.verify(serial,actual,6,4,1)
    assert [w["committed"] for w in result] == [1,2] and result[0]["resumed_after_rejection"]
    for index,key in [(0,"memory"),(0,"conv"),(1,"routes"),(35,"kv"),(43,"residual")]:
        bad = deepcopy(actual)
        bad[88+index][key][0] = "wrong"
        with pytest.raises(ValueError, match="Rollback"):
            nano_rollback.verify(serial,bad,6,4,1)
    actual[88]["incoming"] = 2
    with pytest.raises(ValueError, match="offset"):
        nano_rollback.verify(serial,actual,6,4,1)


def test_profile_gate_preserves_all_five(tmp_path):
    names = ["bf16","epilogue","cache","pick","combined"]
    jobs = [dict(arm=name,profile=True,order=0) for name in names]
    plan = dict(schedule=dict(profiles=jobs),servers={n:dict(site_sha256=n) for n in names})
    def write(job, h="a"):
        name = job["arm"]
        path = tmp_path/name
        row = dict(**job,site=name,manifest=profile_gate.MANIFEST,status="complete",marks=profile_gate.marks(name),
                   sampled=False,grouped=False,synthetic=False,peak_hbm_bytes=1,
                   work={"1":"b"*64,"4":h*64},target_graphs={"8":1,"32":1},
                   profiles={n:dict(graph_launches=1,busy_us=1) for n in ("1","4")})
        save(path/"summary.json",row)
        save(path/"receipt.json",dict(pairs=None,summary=sha(path/"summary.json")))
        return path
    paths = list(map(write,jobs))
    pair = [paths[0],paths[-1]]
    assert profile_gate.review(plan,pair)["remaining"] == jobs[1:4]
    assert profile_gate.review(plan,paths[::-1])["shortlist_order"] == list(map(str,paths))
    write(jobs[-1],"d")
    result = profile_gate.review(plan,pair)
    assert not result["ready"] and result["mismatch"] == {"combined":["4"]} and not result["remaining"]
    save(paths[-1]/"summary.json",{})
    with pytest.raises(ValueError,match="changed"):
        profile_gate.review(plan,pair)
