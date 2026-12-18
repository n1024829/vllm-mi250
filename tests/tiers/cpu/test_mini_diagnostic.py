"""No network, model or accelerator. Invalid runtime evidence is fatal."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from cdna2 import serve
from cdna2.io import read, save
from cdna2.mini_kv_dspark import layout
from cdna2.runtime import runtime
from scripts import mini_diagnostic as probe
from scripts.mini_study_device import Device
from scripts.mini_study_dry import Synthetic


def samples():
    # 230 positions and 39 answer tokens.
    return dict(fixed={("conflict/first" if i == 0 else str(i)):
                 dict(ids=[3]*(17 if i < 5 else 16), start=(17 if i < 5 else 16)-(3 if i < 9 else 2))
                 for i in range(15)})


def bindings(arm):
    return [dict(kind=kind, dtype=dtype, shape=[16,h,n,d], strides=[h*n*d, n*d, d, 1], offset=0)
            for kind, count in (("full", 8), ("local", 40), ("conv", 48)) for _ in range(count)
            for dtype, (h, n, d) in [layout(arm)[kind]]]


@pytest.mark.parametrize("fault", ["device", "version", "layout", "missing", "site", "spec", "alias", None])
def test_identity_before_answer(tmp_path, monkeypatch, fault):
    d = object.__new__(Device)
    d.config, d.long, d.directory = "int8/ordinary", False, tmp_path
    d.settings = dict(target="int8", sampler="ordinary", site_sha256="valid", length=4096)
    d.formats = ["nvfp4"]*20+["mxfp8"]*4
    d.inputs = samples()
    Synthetic.admit(d)
    worker = read(tmp_path/"worker-0.json")
    worker.update(device_name="other" if fault=="device" else "MI210", rocr="0",
                  vllm="0" if fault=="version" else runtime()["vllm"],
                  site_sha256="changed" if fault=="site" else "valid")
    save(tmp_path/"worker-0.json", worker)
    info = dict(cache_config=dict(kv_cache_size_tokens=8192, enable_prefix_caching=False),
                scheduler_config=dict(max_num_seqs=1, max_num_batched_tokens=512),
                parallel_config=dict(world_size=1), model_config=dict(max_model_len=4096),
                speculative_config=True if fault=="spec" else None)
    monkeypatch.setattr(serve, "call", lambda *a: dict(vllm_config=info))
    d.offset = lambda: 0
    d.graph_log = lambda m: "| 1 | 1 | 0 | FULL | 15 |"
    calls = []
    def fake(prompts, max_tokens):
        calls.append(max_tokens)
        if max_tokens == 1:
            rows = bindings("bf16" if fault == "layout" else "int8")
            if fault == "alias":
                rows[0]["strides"][2] -= 4
            save(tmp_path/"bindings.json", rows[:-1] if fault=="missing" else rows)
        return [dict(token_ids=[5]*max_tokens)]
    monkeypatch.setattr(serve,"greedy_batch",fake)
    if fault:
        with pytest.raises(ValueError):
            d.admit(diagnostic=True)
        assert 16 not in calls
    else:
        d.admit(diagnostic=True)
        assert calls == [1,16] and not read(tmp_path/"probe.json")["known_answer"]
        with pytest.raises(ValueError, match="known answer"):
            d.admit()
    assert not (tmp_path/"admission.json").exists()


def test_complete_after_semantic_miss(monkeypatch, tmp_path):
    driver = NS(inputs=samples(), directory=tmp_path)
    def greedy(prompts, max_tokens):
        return [dict(token_ids=[3]*16, prompt_token_ids=prompts[0])]
    def teacher(prompts, details):
        n = len(prompts[0])-1
        return [([-.1]*n, [[(3,-.1), (4,-3.)]]*n)]
    monkeypatch.setattr(serve,"greedy_batch",greedy)
    monkeypatch.setattr(serve,"teacher",teacher)
    driver.plans = {"short":{arm+"/ordinary":{} for arm in ("bf16","int8")}}
    from contextlib import nullcontext
    driver.limit = lambda end: nullcontext()
    driver.open = driver.close = lambda: None
    driver.admit = lambda diagnostic: None
    monkeypatch.setattr(probe,"instrument",lambda a,b: a)
    def mixed(prompts, max_tokens):
        return [dict(token_ids=[5 if driver.config.startswith("int8") else 3]*16,
                     prompt_token_ids=prompts[0])]
    monkeypatch.setattr(serve,"greedy_batch",mixed)
    path = tmp_path/"private"
    result = probe.diagnose(driver,path,60000,clock=lambda:0)
    assert result["complete"] and result["first_divergence"]["conflict/first"] == 0
    assert len(read(path/"int8/private.json")["scores"]) == 15
    assert not result["arms"]["int8"]["passes_checks"] and not result["timing_eligible"]
    assert not (path/"summary.json").exists()
    monkeypatch.setattr(serve,"greedy_batch",greedy)
    a = probe.collect(driver)
    for arm in ("int8","bf16"):
        arms = dict(bf16=deepcopy(a),int8=deepcopy(a))
        arms[arm][0]["1"]["scores"][-1] = -.2
        assert not probe.evaluate(driver.inputs,arms)["arms"]["int8"]["passes_checks"]
        arms[arm][0]["1"]["scores"][-1] = -.1
        arms[arm][1]["conflict/first"]["token_ids"][0] = 5
        assert not probe.evaluate(driver.inputs,arms)["arms"]["int8"]["passes_checks"]
    with pytest.raises(TimeoutError):
        probe.diagnose(driver,tmp_path/"late",5699,clock=lambda:0)


def test_headroom_changes_only_window(tmp_path, monkeypatch):
    site = tmp_path/"parent"/"site"
    (site/"cdna2").mkdir(parents=True)
    name = "cdna2/mini_kv_dspark.py"
    original = "def reject(length, LONG): return length not in (4096, LONG)\n"
    (site/name).write_text(original)
    settings = dict(site=str(site), site_sha256="parent", length=4096, target="bf16",
                    sampler="greedy", argv=serve.mini_dspark_command("greedy", 4096))
    before = deepcopy(settings)
    monkeypatch.setattr(probe, "verified_site", lambda p: p.parent.name)
    monkeypatch.setattr(probe, "wheel_payload", lambda base, changes: changes)
    def write(base, dest, files, *, diagnostic_only):
        assert diagnostic_only and base == site.parent and list(files) == [name]
        (dest/"site"/"cdna2").mkdir(parents=True)
        (dest/"site"/name).write_bytes(files[name])
    monkeypatch.setattr(probe, "write_wheel", write)
    derived = tmp_path/"derived"
    result = probe.headroom_settings(settings, derived)
    assert settings == before and (site/name).read_text() == original
    assert result["length"] == 4112 and result["site_sha256"] == "derived"
    assert [(a, b) for a, b in zip(settings["argv"], result["argv"], strict=True) if a != b] == [("4096", "4112")]
    namespace = {}
    exec((derived/"site"/name).read_text(), namespace)
    for size in (4096, 4112, 262912):
        assert namespace["reject"](size, 262912) is (size != 4112)
    for change in (dict(length=262912), dict(target="int8"), dict(sampler="probabilistic"),
                   dict(site_sha256="other"), dict(argv=["--max-model-len", "2048"])):
        with pytest.raises(ValueError):
            probe.headroom_settings(dict(settings, **change), tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_headroom_keeps_both_original_requests(tmp_path, monkeypatch):
    from scripts import mini_dspark_bench as bench
    driver = object.__new__(Synthetic)
    driver.inputs = dict(history=list(range(4096)))
    parent = dict(sampler="greedy", target="bf16", length=4096, site_sha256="original")
    driver.plans = {"short": {"bf16/greedy": parent}}
    monkeypatch.setattr(probe, "headroom_settings", lambda cfg, dest: dict(cfg, length=4112, site_sha256="test"))
    monkeypatch.setattr(bench, "batch", driver.batch)
    out = tmp_path/"trial"
    result = probe.boundary(driver, out, 60000, clock=lambda: 0, headroom=True)
    assert result["complete"] and result["diagnostic_only"] and not result["timing_eligible"]
    assert [case["size"] for case in result["cases"]] == [3824, 3840]
    assert read(out/"server"/"mini-dspark.json")["length"] == result["window"] == 4112
    assert parent["length"] == 4096 and driver.plans["short"]["bf16/greedy"] == parent
    assert not driver.active
