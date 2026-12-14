"""Offline counterexamples and controls for the December review."""
import copy
import json
import struct

import pytest

from cdna2 import (chunk_probe, expert_fixture, layer_probe, layouts, oracle, plan, profile,
                   qualification, recall, report, serve, spec_bench, stage, topology, traffic)
from cdna2.io import digest, read, save
from cdna2.models import DATA, ROOT, models


def test_decode_first_difference_and_tags():
    stages = ["attention_input","attention","attention_conv","expert_input","expert","residual"]
    data = []
    for index, tag in enumerate(chunk_probe.order()[1:]):
        layer, loop, _ = tag.split(".")
        data.append(dict(layer=int(layer), loop_pass=int(loop), stage=stages[index%6],
                         rows=[dict(position=i, differing=0) for i in range(2,17)]))
    data[32]["rows"][4]["differing"] = 1
    assert layer_probe.summarise(data)["6"]["layer"] == 5
    data[0]["rows"][4]["differing"] = 3
    assert layer_probe.summarise(data)["6"]["stage"] == "attention_input"
    for bad in (data[1:], data[::-1]):
        with pytest.raises(ValueError):
            layer_probe.summarise(bad)
    del data[0]["rows"][0]["position"]
    with pytest.raises(ValueError, match="tags"):
        layer_probe.summarise(data)


def test_chunk_alignment():
    assert list(map(len, chunk_probe.prompts())) == [65,1021,1027,1261,2047,2049,2051]
    expected = {"a":4, "b":2}
    def step(names, starts, lengths, positions):
        parts = chunk_probe.schedule(names, starts, lengths, positions, list(range(len(positions))), expected)
        return dict(visits=["embed"], parts=parts, requests={k:k for k in names}, padding=len(positions)-starts[-1])
    split = [step(["a"],[0,2],[2],[0,1]), step(["b","a"],[0,2,4],[2,4],[0,1,2,3,-1])]
    merged = [step(["a","b"],[0,4,6],[4,2],[0,1,2,3,0,1])]
    assert chunk_probe.validate_steps(split, expected, ["embed"]) == 1
    assert chunk_probe.validate_steps(merged, expected, ["embed"]) == 0
    for bad in (split[:1], split+split, [dict(merged[0], visits=[])]):
        with pytest.raises(ValueError):
            chunk_probe.validate_steps(bad, expected, ["embed"])
    with pytest.raises(ValueError):
        step(["a","a"],[0,2,4],[2,4],[0,1,2,3])
    for slots, pos in [([1,1],[0,1]), ([0,-1],[0,1]), ([1,2],[0,0])]:
        with pytest.raises(ValueError):
            chunk_probe.schedule(["a"], [0,2], [2], pos, slots, expected)


def test_reviewed_reference_and_prefixes(tmp_path, monkeypatch):
    origin = dict(oracle.recipe(), schema_version=1, independent=True, implementation="external",
                  source_sha256="a"*64, cases=[dict(id="a",token_ids=[1,2])])
    path = tmp_path/"raw.private.jsonl"
    monkeypatch.setattr(oracle, "vocab_size", lambda: 3)
    row = dict(id="a", prefix=[1], position=1, logits=[0.,1.,2.])
    for change in (dict(prefix=[0]), dict(prefix=[True]), dict(position=2), dict(logits=[1]),
                   dict(logits=[1,2,float("inf")])):
        path.write_text(json.dumps(dict(row, **change)))
        with pytest.raises(ValueError):
            oracle.build(origin,path)
    path.write_text(json.dumps(row))
    data = oracle.build(origin,path)
    with pytest.raises(ValueError, match="calibration"):
        oracle.reviewed(data)
    for change in (dict(diagnostic=True),dict(independent=False),dict(implementation="candidate"),
                   dict(source_sha256="wrong"),dict(loop_passes=1)):
        with pytest.raises(ValueError):
            oracle.validate(dict(data, **change))
    data["cases"][0]["target_logprobs"].clear()
    with pytest.raises(ValueError):
        oracle.validate(data)


def test_suite_cannot_be_replaced_by_diagnostic(monkeypatch):
    cases = read(DATA/"prompts.json")
    answers = iter([c.get("exact") or c.get("contains") or json.dumps(c["json"])
                    for group in ("screening","confirmation") for c in cases[group]])
    def call(*args, **kwargs):
        return dict(usage=dict(prompt_tokens=1710, completion_tokens=4, completion_tokens_details=dict(reasoning_tokens=2)),
                    choices=[dict(message=dict(content=next(answers)),finish_reason="stop")])
    monkeypatch.setattr(serve, "call", call)
    suite = serve.application()+serve.application("confirmation")
    row = suite[6]
    row["prompt_sha256"] = recall.ORIGINAL
    assert recall.check_suite(suite)
    for change in (dict(prompt_sha256="a"*64),dict(max_tokens=1024),dict(chunk_budget=256),dict(reasoning_effort="none"),
                   dict(observed=""),dict(finish_reason="length"),dict(diagnostic=True),
                   dict(request_sha256="0"*64),dict(observed="no")):
        with pytest.raises(ValueError):
            recall.check_suite(suite[:6]+[dict(row,**change)]+suite[7:])
    with pytest.raises(ValueError):
        recall.check_suite(suite[:-1])


def test_router_dispatch_and_drift():
    model = "if on_gfx90a(): self.mlp = Cdna2MoE()"
    moe = "class Cdna2MoE:\n def forward(self): torch.argsort(linear_k_groups(),stable=True); moe_align_block_size()"
    stage.check_router(model, moe)
    for wrong, changed in [(model.replace("Cdna2","Inkling2"),moe), (model,moe.replace("True","False")),
                           (model,moe.replace("linear_k_groups","self.route"))]:
        with pytest.raises(ValueError):
            stage.check_router(wrong,changed)
    with pytest.raises(ValueError):
        stage.adapt_single("        def project(a, name, repeat):\n        routing = moe_align_block_size(\n", ())
    with pytest.raises(ValueError):
        stage.adapt_packed("changed", ())
    with pytest.raises(ValueError):
        stage.adapt_linear("        _grouped_linear_kernel[\n"+"            num_warps=4,\n"*2, {}, True)


def test_transport_identity():
    ids = set()
    for value in (None,0,1):
        jobs = plan.make_queue(dict(gpu_ids=[0,1], enable_tp2=True,nccl_p2p_disable=value))
        pair = [r for r in jobs if r["kind"]=="collective" or r.get("tp")==2]
        assert len(pair)==2 and all(r["nccl_p2p_disable"]==value for r in pair)
        ids.add(pair[0]["id"])
        assert all("nccl_p2p_disable" not in r for r in jobs if r.get("tp")==1)
    assert len(ids)==3
    for value in (False,True,2,-1,"1"):
        with pytest.raises(ValueError):
            plan.transport({"nccl_p2p_disable":value})
    with pytest.raises(ValueError):
        plan.transport(dict(NCCL_P2P_DISABLE=0,nccl_p2p_disable=1))


def stream(i):
    return dict(status="pass",done=True,finish_reason="length",error=None,start=0.,end=130.,first=1.,last=128.,
                prompt_id=str(i),prompt_token_ids=[i]*128,output_token_ids=[4]*128,input_tokens=128,output_tokens=128,
                tpot_s=1.,ttft_s=1.,first_event_tokens=1,token_events=128,concurrency=2,block=0,engine=0)


def test_cohorts_and_parity():
    a,b = stream(1),stream(2)
    assert report.request_metrics([a,b])[0]["aggregate_tps"] == 256/130
    for row in (dict(b,status="failed"),dict(b,output_tokens=127),dict(b,done=False),dict(b,prompt_id="1"),
                dict(b,prompt_token_ids=a["prompt_token_ids"]),dict(b,start=140,first=141,last=268,end=270)):
        info, = report.request_metrics([a,row])
        assert info["aggregate_tps"] is None and info["incomplete_cohorts"] == 1
    assert report.request_metrics([a])[0]["aggregate_tps"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        spec_bench.compare([a,a],[a,a])


def test_mixed_load_replay():
    capacity = dict(sequences=4, free=32, limit=4096, groups=[dict(block=16),dict(block=64)])
    assert traffic.fits(capacity,[128,128]) and not traffic.fits(capacity,[1024]*4)
    mixed = [dict(stream(i), first=1., last=4., end=5., event_times=[1.,2.,4.],
                  prompt_token_ids=[i], input_tokens=1, output_tokens=2, output_token_ids=[1,2]) for i in range(4)]
    for i in (2,3):
        mixed[i].update(start=i-.5, first=3., event_times=[3.,4.])
    keys = {str(i):digest([i]) for i in range(4)}
    step = dict(tokens={k:2 for k in keys}, starts={k:0 for k in keys},new=keys,preempted=[],evictions=0,free=9)
    memory = [dict(samples=1, sampled_peak_bytes=200)]
    assert traffic.replay(mixed[:2],mixed,[step],memory)["uninterrupted"]
    for data,steps,hbm in [(mixed[:3],[step],[1]),(mixed,[],[1]),(mixed,[step],[]),
                          (mixed,[dict(step,preempted=["0"])],[1]), (mixed,[step,step],[1]),
                          (mixed,[dict(step,evictions=1)],[1])]:
        with pytest.raises(ValueError):
            traffic.replay(mixed[:2],data,steps,memory if hbm else [])
    for i,change in [(2,dict(start=0)),(1,dict(restarted=True)),(0,dict(end=151)),
                     (1,dict(last=21,event_times=[1,21])),(0,dict(output_token_ids=[2,1]))]:
        bad = copy.deepcopy(mixed)
        bad[i].update(change)
        with pytest.raises(ValueError):
            traffic.replay(mixed[:2],bad,[step],memory)


def test_verdict_alone_and_matched_criteria():
    assert len(qualification.review({"verdict":"pass"})["missing"]) >= 15
    result = dict(pairs=10, ci_low=1.01,ratio=1.05,ttft_ratio=1.05,replay_verified=True,
                  identical_outputs=10,identical_warmups=6,token_mismatches=0,runs={"a":{"application_failures":[]}})
    assert qualification.performance(result,[100,105])
    for change in (dict(pairs=9),dict(ci_low=1),dict(ratio=1.049),dict(ttft_ratio=1.06),
                   dict(replay_verified=False),dict(token_mismatches=1),dict(identical_warmups=5)):
        assert not qualification.performance(dict(result,**change),[100,100])
    assert not qualification.performance(result,[100,106])


def test_capture_is_not_replay(tmp_path):
    path = tmp_path/"trace.json"
    save(path, dict(traceEvents=[
        dict(ph="X",cat="user_annotation",name="execute_context_1(128)_generation_0(0)",ts=10,dur=20),
        dict(ph="X",cat="kernel",name="attention",dur=3,ts=11),
        dict(ph="X",cat="runtime",name="hipGraphCapture",ts=14),
        dict(ph="X",cat="runtime",name="hipGraphLaunch",ts=32)]))
    assert profile.trace_summary(path,"prefill",128)["scheduled_replays"] == 0


def test_pairing():
    data = read(ROOT/"configs/mi250.example.json")
    ranks = [dict(rank=i,rocr=i,verdict="pass",transport="SHM") for i in range(2)]
    assert not topology.pair(data, ranks)["custom_collective"]
    a,b = data["dies"]
    for ds in ([a],[a,a],[a,dict(b,package="second")],[a,dict(b,product="MI210")]):
        with pytest.raises(ValueError):
            topology.pair(dict(data,dies=ds))
    for bad in ([],ranks[:1],ranks[:1]*2,[ranks[0],dict(ranks[1],verdict="failed")]):
        with pytest.raises(ValueError):
            topology.pair(data,bad)
    with pytest.raises(ValueError):
        topology.pair(dict(data,fabric="unknown"))


def test_small_metadata_and_memory(tmp_path):
    estimate = layouts.estimate()
    assert estimate["weight_bytes"]==393480084520 and estimate["publisher_aggregate_minimum"]==500000000000
    assert estimate["worst"] == list(range(8)) and not estimate["measured"]
    for rank in range(8):
        ids = list(range(rank*48,(rank+1)*48))
        assert list(layouts.ownership(rank,8,ids).values()) == list(range(48))
        for bad in (ids[:-1],ids[:-1]+[ids[0]],ids+[384]):
            with pytest.raises(ValueError):
                layouts.ownership(rank,8,bad)
    with pytest.raises(ValueError):
        layouts.ownership(0,4,range(48))
    blob = json.dumps({"w":dict(dtype="U8",shape=[3],data_offsets=[0,3])}).encode()
    path = tmp_path/"shard"
    path.write_bytes(struct.pack("<Q",len(blob))+blob+b"abc")
    assert layouts.check_shard(path,{"w"})
    with pytest.raises(ValueError):
        layouts.check_shard(path,{"other"})
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        layouts.check_shard(path,{"w"})
    with pytest.raises(ValueError):
        layouts.unique([("w",1),("w",2)])


def test_ergo_format_and_components():
    src, = [s for s in read(DATA/"headers.lock.json")["sources"] if s["model"] == layouts.ERGO]
    cfg = models()[layouts.ERGO]["config"]
    assert not layouts.ergo(cfg,src)["serving"]
    for change in (dict(shape=[1]),dict(dtype="F32"),dict(tensor="unverified"),dict(tensor_bytes=0)):
        bad = copy.deepcopy(src)
        bad["tensors"][1].update(change)
        with pytest.raises(ValueError):
            layouts.ergo(cfg,bad)
    for bad in (dict(cfg,num_experts=128),dict(cfg,quantization_config={"quant_method":"mxfp8"})):
        with pytest.raises(ValueError):
            layouts.ergo(bad,src)
    stages = expert_fixture.reference(layouts.ERGO,"mxfp4",detailed=True)
    assert len(stages["weighted"]) == 2*8*64 and len(stages["routed"]) == 128
    assert stages["combine"] == [expert_fixture.bf16(a+b) for a,b in zip(stages["shared"], stages["routed"])]
    assert qualification.review(dict(model=layouts.ERGO,verdict="pass"))["missing"]


def test_reviewed_full_vocabulary_ingestion(tmp_path, monkeypatch):
    # Ephemeral synthetic structure test, no scores leave pytest's scratch space.
    import socket
    from cdna2.io import sha

    data = read(ROOT/"configs/oracle.example.json")
    data.update(implementation="external test fixture", source_sha256="a"*64, independent=True)
    data["cases"] = data["cases"][:3]
    data["cases"][2]["token_ids"] = [1, 2]
    raw = tmp_path/"raw.private.jsonl"
    zeros = "0,"*(200058-1)+"0"
    with raw.open("w") as f:
        for case in data["cases"]:
            case["greedy_token_ids"] = [13, 200006]
            for pos in range(1,len(case["token_ids"])):
                row = dict(id=case["id"], prefix=case["token_ids"][:pos], position=pos)
                f.write(json.dumps(row)[:-1]+',"logits":['+zeros+']}\n')
    data["review"].update(calibrated=True, reviewer="unit test", calibration_sha256="b"*64,
                          producer_sha256=data["source_sha256"], greedy_sha256=oracle.greedy_hash(data["cases"]))
    result = oracle.reviewed(oracle.build(data,raw))
    path = tmp_path/"scores.json"
    save(path,result)
    cfg = read(ROOT/"configs/rental.example.json")
    cfg.update(reference_scores=str(path), reference_sha256=sha(path), gpu_ids=[0], storage_cap_bytes=1,
               stop_utc="2030-01-01T00:00:00Z", transfer_cap_bytes=1, provider_auto_stop=False,
               export_directory=str(tmp_path), host=socket.gethostname(), plugin_directory=str(tmp_path))
    monkeypatch.setattr(plan.shutil,"which",lambda x: "fixture")
    assert plan.checked_config(cfg)["reference_sha256"] == sha(path)
    with pytest.raises(ValueError, match="reference_sha256"):
        plan.checked_config(dict(cfg, reference_sha256="c"*64))
    for field, value in [("head","bf16"), ("eos",0), ("vocab",200059), ("calibrated",False)]:
        with pytest.raises(ValueError):
            oracle.reviewed(dict(result,review=dict(data["review"], **{field:value})))
    result["cases"][0]["greedy_token_ids"] = [2]
    with pytest.raises(ValueError, match="hash"):
        oracle.reviewed(result)
    result["review"]["greedy_sha256"] = oracle.greedy_hash(result["cases"])
    result["cases"][0]["token_ids"][0] += 1
    result["review"]["greedy_sha256"] = oracle.greedy_hash(result["cases"])
    with pytest.raises(ValueError, match="historical"):
        oracle.reviewed(result)


@pytest.mark.parametrize("value", [None, 0, 1])
def test_transport_docker_and_workers(tmp_path, monkeypatch, value):
    from types import SimpleNamespace
    from cdna2 import campaign

    monkeypatch.setattr(campaign,"os",SimpleNamespace(name="posix",getenv=lambda _:None))
    monkeypatch.setattr(campaign,"image_for",lambda *_:"fixture")
    monkeypatch.setattr(campaign.subprocess,"run",lambda *a,**k:SimpleNamespace(returncode=0))
    config = dict(nccl_p2p_disable=value)
    trial = dict(config, kind="collective", runtime="stock", gpu_ids=[0,1], tp=2, shape={"loop_passes":3})
    for job in (trial,dict(trial,kind="dummy"),dict(trial,kind="dummy",tp=1)):
        args = campaign.docker_args(job,config,tmp_path,"fixture","label")
        assert [s for s in args if s.startswith("NCCL_P2P_DISABLE=")] == (
            [f"NCCL_P2P_DISABLE={value}"] if value is not None and job["tp"]==2 else [])
    for rank in range(2):
        row = dict(rank=rank, model="cdna2.mini", experts="cdna2_inkling.moe", loop_passes=3, vllm="0.35.0",
                   formats=["nvfp4"], nccl_p2p_disable=None if value is None else str(value))
        save(tmp_path/f"worker-{rank}.json",row)
    assert len(serve.worker_evidence(trial,tmp_path,("nvfp4",),"0.35.0")) == 2
    save(tmp_path/"worker-1.json",dict(row,nccl_p2p_disable="wrong"))
    with pytest.raises(ValueError,match="transport"):
        serve.worker_evidence(trial,tmp_path,("nvfp4",),"0.35.0")
    with pytest.raises(ValueError,match="Conflicting"):
        campaign.docker_args(dict(trial,nccl_p2p_disable=int(not value)),config,tmp_path,"fixture","label")


def test_short_requires_normal_execution(tmp_path,monkeypatch):
    prompt = list(range(2,130))
    ids = [5]*16
    monkeypatch.setattr(serve,"greedy_batch",lambda _: [dict(token_ids=ids,logprobs=[-.1]*16,prompt_token_ids=prompt)])
    monkeypatch.setattr(serve,"stream_request",lambda *_:dict(status="pass",done=True,finish_reason="length",
                         output_token_ids=ids,prompt_token_ids=prompt))
    monkeypatch.setattr(serve,"teacher",lambda *a,**kw:[([-.11]*143,[[(5,-.11)]]*143)])
    result = dict(serve.decode_consistency(tmp_path,prompt),diagnostic=False,unsplit=False)
    assert qualification.short(result)
    for change in (dict(unsplit=True),dict(diagnostic=True),dict(max_difference=.1),dict(stream_match=False)):
        assert not qualification.short(dict(result,**change))
    result["checks"][0]["teacher_logprob"] = -.5
    assert not qualification.short(result)


def test_metrics():
    assert profile.phase_counters('vllm:request_prefill_time_seconds_sum{model="mini"} 1.2\n'
                                  'vllm:request_queue_time_seconds_count 2.0') == {
                                    "request_prefill_time_sum":1.2, "request_queue_time_count":2}


def test_plugin_imports(stock_backend):
    backend = stock_backend
    assert len(backend) == 22
    assert "quant_config.py" not in backend
    assert "from cdna2.quant import" in backend["model.py"]
    assert "def _round_bf16(" in backend["ops/dspark.py"]
    assert "class Inkling2DSparkModel" in backend["dspark.py"]
    assert "from vllm.models.inkling2.configs import " in backend["attention.py"]
    assert "from cdna2.cache import get_kv_cache_config" in backend["attention.py"]
    assert "from cdna2.dspark_config import MiniDSparkConfig" in backend["dspark.py"]


def test_replica_compare(tmp_path):
    import runpy
    from cdna2.io import save_rows
    from cdna2.models import MINI

    script = runpy.run_path(str(ROOT/"scripts/review-replicas.py"))
    save(tmp_path/"inventory.json",dict(read(ROOT/"configs/mi250.example.json"),synthetic=False))
    save(tmp_path/"ranks.json",[dict(rank=i,rocr=i,transport="XGMI",verdict="pass") for i in range(2)])
    for i,role in enumerate(script["ROLES"]):
        out = tmp_path/role
        ids = script["config"](tmp_path,role)
        save(out/"config.json",dict(tp=len(ids),gpu_ids=ids,revision=models()[MINI]["revision"],
            mode="decode-graph",prefix_cache=False,build_sha256="a"*64))
        save(out/"dispatch.json",dict(device_name="MI250"))
        save_rows(out/"hbm.jsonl",[
            dict(hbm_devices=[dict(bus=f"bus{j}",used_bytes=512) for j in ids])])
        save(out/"replay.json",dict(users=len(ids)*2,counts={str(len(ids)*2):7}))
        data = [dict(stream(j),concurrency=4,block=b,input_tokens=1024,prompt_token_ids=[j]*1024)
                for b in range(-1,5) for j in (range(4) if i==2 else range(i,4,2))]
        save_rows(out/"streams.jsonl",data)
    assert script["compare"](tmp_path)["metrics"]["tp2"]["complete_cohorts"] == 5
    data[0]["output_token_ids"][0] = 44
    save_rows(out/"streams.jsonl",data)
    with pytest.raises(ValueError,match="committed"):
        script["compare"](tmp_path)
    save(out/"replay.json",dict(users=4,counts={}))
    with pytest.raises(ValueError,match="replay"):
        script["compare"](tmp_path)


def test_review_end_to_end_in_scratch(tmp_path, monkeypatch):
    """Exercise the structural decision with artificial records confined to pytest."""
    from cdna2 import isolation, runtime
    from cdna2.io import save_rows, sha
    from cdna2.models import MINI

    # Site verification is exercised separately on real double builds.
    monkeypatch.setattr(qualification, "verified_site", lambda site: read(site.parent/"build.json")["build_sha256"])
    ref = read(ROOT/"configs/oracle.example.json")
    ref.update(implementation="test fixture", independent=True, source_sha256="a"*64, logits_sha256="b"*64)
    for c in ref["cases"]:
        size = len(c["token_ids"])-1
        c.update(greedy_token_ids=[13],target_logprobs=[-3.]*size,top=[[[13,-1.],[14,-2.]]]*size)
    ref["review"].update(calibrated=True,reviewer="pytest",calibration_sha256="c"*64,
                         producer_sha256=ref["source_sha256"],greedy_sha256=oracle.greedy_hash(ref["cases"]))
    path = tmp_path/"ref.json"
    save(path,ref)
    bundle = dict(device="test fixture",reference_scores=str(path),reference_sha256=sha(path))
    def teach(batch,details=False):
        return [([-3.]*(len(ids)-1), [[[13,-1.],[14,-2.]]]*(len(ids)-1)) if details
                else [-3.]*(len(ids)-1) for ids in batch]
    def greedy(batch):
        return [dict(token_ids=[13]*16,logprobs=[-3.]*16,prompt_token_ids=ids) for ids in batch]
    def call(url,req,**kwargs):
        if "prompt" in req:
            return dict(choices=[dict(prompt_token_ids=req["prompt"],token_ids=[13])])
        return dict(usage=dict(prompt_tokens=1710,completion_tokens=4,completion_tokens_details=dict(reasoning_tokens=1)),
                    choices=[dict(message=dict(content=next(answers)),finish_reason="stop")])
    monkeypatch.setattr(serve,"teacher",teach)
    monkeypatch.setattr(serve,"greedy_batch",greedy)
    monkeypatch.setattr(serve,"call",call)
    monkeypatch.setattr(serve,"stream_request",lambda ids,*_:dict(prompt_token_ids=ids,done=True,finish_reason="length",
                        output_token_ids=[13]*16,status="pass"))
    for j,arm in enumerate(("control","candidate")):
        build = digest(arm)
        root = tmp_path/arm
        profile_args = dict(build_sha256=build,mini_expert_warps=2,mini_projection="grouped")
        if j:
            profile_args.update(mini_projection="lut-32x128+lut-32x64", mini_decode_waves=3,
                                mini_linear=read(ROOT/"scripts/mini-mi210-linear.json"))
        save(root/"build.json",profile_args)
        save(root/"config.json",dict(profile_args,mode="decode-graph",image=runtime.runtime()["stock_image"],
             revision=ref["revision"],model=MINI,full_matrix=True,prefix_cache=False,tp=1))
        save(root/"result.json",dict(fresh_starts=2,failed_application_cases=[]))
        short = serve.decode_consistency(root/"short",list(range(2,130)))
        ev = dict(build_sha256=build,device=bundle["device"],peak_hbm_bytes=100,
                  checks=serve.compare_oracle(path,ref["revision"]),scores_sha256=sha(path),
                  short={mode:dict(short,mode=mode,device=bundle["device"],diagnostic=False,
                          unsplit=False,build_sha256=build) for mode in ("eager","decode-graph")})
        for gate in ("Q0","Q1","Q2","scheduling","held_out"):
            artifact = root/(gate+".json")
            save(artifact,dict(gate=gate,artificial=True))
            ev[gate] = dict(artifact=str(artifact),sha256=sha(artifact),reviewer="pytest",
                            device_verified=True,checks=1,failures=0)
        for i,group in enumerate(("screening","confirmation")):
            out = root/f"engine-{i}"
            save(out/"dispatch.json",dict(start_id=str(i),engine=i,mode_requested="decode-graph",device_name=bundle["device"],
                 build_sha256=build,prefix_cache=False,full_graph_counts={"1":700},graph_replay_verified=True))
            for name,blocks in (("warmups",range(-3,0)),("requests",range(5))):
                save_rows(out/(name+".jsonl"),[dict(stream(i),block=b,engine=i,input_tokens=1024,
                          prompt_token_ids=[i]*1024,concurrency=1,last=1+127/(j+1),tpot_s=1/(j+1)) for b in blocks])
            target,partner = [1]*65,[2]*65
            checks = list(isolation.greedy_checks(greedy,target,partner,greedy([target])[0] if i else None))
            checks.extend(isolation.matrix(teach,[1],[2],out))
            answers = iter(c.get("exact") or c.get("contains") or json.dumps(c["json"])
                           for c in read(DATA/"prompts.json")[group])
            checks.extend(serve.application(group))
            save_rows(out/"accuracy.jsonl",[dict(r,engine=i,prompt_sha256=recall.ORIGINAL)
                      if r["stage"]=="application" else dict(r,engine=i) for r in checks])
        review = root/"review.json"
        save(review,ev)
        bundle[arm]=dict(site=str(root/"site"),run=str(root),review=str(review),review_sha256=sha(review))
    assert qualification.review(bundle)["missing"] == []
    ev["checks"][0]["mean_nll_delta"] = .5
    ev["short"]["eager"]["unsplit"] = True
    ev["Q1"]["failures"] = 1
    save(review,ev)
    assert "candidate Q0" in qualification.review(bundle)["missing"]
    bundle["candidate"]["review_sha256"] = sha(review)
    assert set(qualification.review(bundle)["missing"]) == {"candidate Q1", "candidate short eager",
                                                          "candidate Q3 scores and greedy"}
