"""Isolated mixed target, BF16 draft, and sampled serving diagnostics."""
import json
import sys
from types import SimpleNamespace as NS

import pytest

from cdna2 import backend, dspark, mini_kv_dspark as joint, serve, stage, verifier_dispatch
from cdna2.io import append, digest, read, save
from cdna2.models import MINI, ROOT, models
from cdna2.plugin import METHOD
from cdna2.runtime import runtime
from scripts import mini_dspark_bench as bench, mini_dspark_stage as wheels


def draft(sampler):
    c = dspark.profile()
    hf = NS(**c, architectures=[dspark.ARCH], is_causal=False, sample_from_anchor=False,
            draft_block_size=8, dspark_block_size=7)
    return NS(method="dspark", custom_method=None, draft_sample_method=sampler,
              use_local_argmax_reduction=False, num_speculative_tokens=7,
              rejection_sample_method="standard", enable_adaptive_verification=False,
              prefill_context_kv_only=False, kv_cache_dtype="bfloat16", quantization=None,
              draft_tensor_parallel_size=1, target_parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
              target_model_config=NS(quantization=METHOD, hf_config=NS(model_type="inkling2_loop",
                                                                        text_config=NS(num_loop_passes=3))),
              draft_model_config=NS(hf_config=hf, dtype="bfloat16", quantization=None))


def enable(monkeypatch, arm, sampler):
    monkeypatch.setattr(joint, "ARM", arm)
    monkeypatch.setenv(joint.ENV, sampler)
    monkeypatch.setenv("CDNA2_EVIDENCE_DIR", "/results")
    if arm == "int8":
        monkeypatch.setenv("CDNA2_MINI_INT8_KV", "1")


def direct_spec(path, sampler="probabilistic"):
    spec = draft(sampler)
    spec.model = spec.target_model_config.model = spec.draft_model_config.model = str(path)
    spec.target_model_config.logits_processors = None
    spec.draft_model_config.max_model_len = spec.target_model_config.max_model_len = 4096
    spec.target_parallel_config.data_parallel_size = 1
    spec.draft_load_config = spec.attention_backend = None
    # Stock DSpark's default_model copies the target quantiser when model is omitted.
    spec.draft_model_config.quantization = spec.quantization = METHOD
    return spec


@pytest.mark.parametrize("arm", [None, "bf16"])
@pytest.mark.parametrize("slots", [1, 4])
def test_direct_probabilistic(monkeypatch, tmp_path, arm, slots):
    monkeypatch.setattr(joint, "ARM", arm)
    spec = direct_spec(tmp_path)
    capture = (5, 23, 41, 48)
    joint.configure_draft(spec, "TRITON_ATTN")
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    assert spec.target_model_config.quantization == METHOD and spec.attention_backend == "TRITON_ATTN"
    assert spec.draft_model_config.quantization is spec.quantization is None
    assert spec.target_model_config.logits_processors == [joint.POLICY]
    model = spec.target_model_config
    model.dtype = "bfloat16"
    model.hf_config.text_config = NS(**models()[MINI]["config"]["text_config"], loop_core_layers=range(6, 18),
                                    loop_share_cache=False, num_loop_passes=3)
    config = NS(speculative_config=spec, model_config=model, parallel_config=spec.target_parallel_config,
                scheduler_config=NS(max_num_seqs=slots, max_num_batched_tokens=512),
                cache_config=NS(enable_prefix_caching=False, block_size=32, cache_dtype="bfloat16"),
                load_config=NS(load_format="safetensors", model_loader_extra_config={}))
    monkeypatch.setitem(sys.modules, "cdna2.dspark_config", NS(get_eagle3_aux_layers_from_config=lambda s: capture))
    monkeypatch.setattr("cdna2.models.checkpoint_check", lambda path, hash_weights: [] if (
        path == str(tmp_path) and hash_weights) else ["missing"])
    joint.validate_target(config)
    for obj, key, bad in ((config.cache_config, "enable_prefix_caching", True),
                          (config.scheduler_config, "max_num_seqs", 5),
                          (config.load_config, "load_format", "dummy"), (model, "model", "bad"),
                          (model, "logits_processors", [])):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(obj, key, bad)
            joint.validate_target(config)
    logits = NS(values=NS(shape=(slots, 7, 200058), dtype="torch.bfloat16"), row_mapping=None)
    worker = NS(speculative_config=spec, scheduler_config=config.scheduler_config, num_query_per_req=8,
                num_speculative_steps=7, draft_logits=logits, use_local_argmax_reduction=False,
                draft_watermarker=None, use_draft_logits=True)
    assert joint.sampler_record(worker)["logits_shape"] == [slots, 7, 200058]
    for obj, key, bad in ((worker, "draft_logits", None), (worker, "use_draft_logits", False),
                          (logits, "row_mapping", object()), (logits.values, "shape", (slots, 7, 201024)),
                          (logits.values, "dtype", "torch.float32")):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(obj, key, bad)
            joint.sampler_record(worker)
    assert not list(tmp_path.iterdir())


def test_direct_draft_isolation(tmp_path, monkeypatch):
    spec = direct_spec(tmp_path)
    spec.model = spec.draft_model_config.model = str(tmp_path / "mtp")
    joint.configure_draft(spec, "TRITON_ATTN")
    with pytest.raises(ValueError):
        joint.validate_draft(spec, (5, 23, 41, 48))
    spec.quantization = spec.draft_model_config.quantization = None
    joint.validate_draft(spec, (5, 23, 41, 48))
    joint.configure_admission(spec)
    for key, value in (("rejection_sample_method", "synthetic"), ("use_local_argmax_reduction", True),
                       ("num_speculative_tokens_per_batch_size", [(1, 4, 4)]), ("dspark_draft_topk", 3)):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(spec, key, value, raising=False)
            joint.validate_draft(spec, (5, 23, 41, 48))
    for key in (joint.ENV, "CDNA2_MINI_WIDTH", "CDNA2_DSPARK_VARIANT", "CDNA2_MINI_INT8_KV"):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setenv(key, "1")
            joint.validate_draft(spec, (5, 23, 41, 48))
    spec.target_model_config.logits_processors = ["other"]
    with pytest.raises(ValueError, match="logits processors"):
        joint.configure_admission(spec)
    spec.target_model_config.logits_processors = None
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="logits processors"):
        patch.setattr("importlib.metadata.entry_points", lambda group: ["external"])
        joint.configure_admission(spec)
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="Python frontend"):
        patch.setenv("VLLM_USE_RUST_FRONTEND", "1")
        joint.configure_admission(spec)
    spec.attention_backend = "FLASH_ATTN"
    with pytest.raises(ValueError, match="TRITON_ATTN"):
        joint.configure_draft(spec, "TRITON_ATTN")
    monkeypatch.setattr(joint, "ARM", "int8")
    with pytest.raises(ValueError, match="isolated"):
        joint.validate_draft(spec, (5, 23, 41, 48))


def test_direct_worker_first_request(monkeypatch, tmp_path):
    import importlib.util
    import logging

    spec = direct_spec(tmp_path)
    joint.configure_draft(spec, "TRITON_ATTN")
    target = NS(model=NS(layers=object()), allow_patterns_overrides=[dspark.TARGET_WEIGHT])
    model = NS(get_language_model=lambda: target)
    mtp = NS(allow_patterns_overrides=[dspark.WEIGHT])
    events = []

    class Stock:
        def load_model(self, target_model):
            self.model = self.load_draft_model(target_model, set())
            self.draft_logits = NS(values=NS(dtype="torch.bfloat16", shape=(4, 7, 200058)))

        def load_draft_model(self, target_model, names):
            return mtp

        def propose(self, **kwargs):
            events.append("propose")
            return 123

    monkeypatch.delenv("CDNA2_EVIDENCE_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "vllm.logger", NS(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.speculator", NS(Inkling2DSparkSpeculator=Stock))
    module = importlib.util.spec_from_file_location("cdna2.test_worker", ROOT / "cdna2/dspark_worker.py")
    implementation = importlib.util.module_from_spec(module)
    module.loader.exec_module(implementation)
    monkeypatch.setattr(implementation, "runtime_draft", lambda path: events.append(path))
    monkeypatch.setattr(implementation, "bindings", lambda *args: {})
    monkeypatch.setattr(joint, "check_caches", lambda *args: events.append(args))
    worker = implementation.MiniDSparkSpeculator()
    worker.speculative_config = spec
    worker.draft_model_config = spec.draft_model_config
    worker.scheduler_config = NS(max_num_seqs=4)
    worker.num_query_per_req, worker.num_speculative_steps = 8, 7
    worker.use_local_argmax_reduction, worker.use_draft_logits = False, True
    worker.draft_watermarker = None
    worker.load_model(model)
    worker.propose(dummy_run=True)
    worker.propose(is_profile=True)
    assert worker.propose() == worker.propose() == 123
    assert events == [str(tmp_path), "propose", "propose", (target.model.layers, mtp, "bf16"),
                      "propose", "propose"]
    assert not hasattr(worker, "_joint_layers") and not list(tmp_path.iterdir())
    mtp.secondary_weights = ["unexpected"]
    with pytest.raises(ValueError, match="mtp.safetensors"):
        worker.load_model(model)


def test_admission():
    params = dict(bench.SAMPLING, min_tokens=0, bad_words=[], logit_bias=None, watermarking=None,
                  trace_decode_token_ids=None, allowed_token_ids=None, thinking_token_budget=None,
                  structured_outputs=None)
    joint.validate_sampling(NS(**params))
    joint.validate_sampling(NS(**dict(params, top_k=0, seed=123, ignore_eos=True)))
    for key, bad in (("temperature", 0.0), ("temperature", float("nan")), ("top_p", 0.9),
                     ("top_k", 10), ("min_p", 0.1), ("repetition_penalty", 1.1), ("presence_penalty", 1),
                     ("frequency_penalty", 1), ("min_tokens", 2), ("bad_words", ["x"]), ("logit_bias", {1: 2}),
                     ("allowed_token_ids", [1]), ("watermarking", True), ("thinking_token_budget", 0),
                     ("structured_outputs", object()), ("trace_decode_token_ids", [2])):
        with pytest.raises(ValueError, match=key):
            joint.validate_sampling(NS(**dict(params, **{key: bad})))


@pytest.mark.parametrize("arm", ["int8", "bf16"])
@pytest.mark.parametrize("sampler", joint.SAMPLERS)
@pytest.mark.parametrize("length", [4096, joint.LONG])
def test_joint_profile(tmp_path, monkeypatch, arm, sampler, length):
    enable(monkeypatch, arm, sampler)
    spec = draft(sampler)
    capture = (5, 23, 41, 48)
    joint.validate_draft(spec, capture)
    if sampler == "probabilistic":
        with pytest.raises(ValueError):
            dspark.validate_spec(spec, capture)
    long = length == joint.LONG
    text = NS(**models()[MINI]["config"]["text_config"], loop_core_layers=range(6, 18),
              loop_share_cache=False, num_loop_passes=3)
    model = NS(hf_config=NS(model_type="inkling2_loop", text_config=text), dtype="bfloat16", max_model_len=length)
    config = NS(speculative_config=spec, model_config=model, parallel_config=spec.target_parallel_config,
                scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=4096 if long else 512),
                cache_config=NS(enable_prefix_caching=long, block_size=32,
                                prefix_cache_retention_interval=16384, cache_dtype="bfloat16"))
    monkeypatch.setitem(sys.modules, "cdna2.dspark_config", NS(get_eagle3_aux_layers_from_config=lambda s: capture))
    joint.validate_target(config)
    config.cache_config.enable_prefix_caching = not long
    with pytest.raises(ValueError):
        joint.validate_target(config)
    def prepare(path, *, bf16_only):
        assert bf16_only == (arm == "bf16")
        return {arm: "verified"}
    monkeypatch.setattr(bench, "prepare", prepare)
    settings = bench.plan(tmp_path, arm, sampler, length)
    args = settings["argv"]
    value = lambda name: args[args.index("--"+name)+1]
    assert settings["clients"] == [1, 4] and settings["env"][joint.ENV] == sampler
    assert ("CDNA2_MINI_INT8_KV" in settings["env"]) == (arm == "int8")
    assert value("max-num-seqs") == "4" and int(value("max-model-len")) == length
    assert ("--enable-prefix-caching" in args) == long
    assert value("kv-cache-dtype") == "bfloat16" and value("block-size") == "32"
    assert json.loads(value("compilation-config"))["decode_cudagraph_capture_request_sizes"] == [1, 2, 3, 4]
    spec_args = json.loads(value("speculative-config"))
    assert spec_args["num_speculative_tokens"] == 7 and spec_args["model"] == "/mtp"
    assert spec_args["draft_sample_method"] == sampler and spec_args["kv_cache_dtype"] == "bfloat16"
    assert spec_args["rejection_sample_method"] == "standard" and not spec_args["use_local_argmax_reduction"]
    if long:
        assert value("prefix-cache-retention-interval") == "16384"
    buffer = NS(values=NS(shape=(4, 7, 200058), dtype="torch.bfloat16"))
    prob = sampler == "probabilistic"
    worker = NS(speculative_config=spec, num_query_per_req=8, num_speculative_steps=7,
                draft_logits=buffer if prob else None, use_local_argmax_reduction=False,
                draft_watermarker=None, use_draft_logits=prob)
    assert joint.sampler_record(worker)["sampler"] == sampler
    worker.draft_logits = None if prob else buffer
    with pytest.raises(ValueError):
        joint.sampler_record(worker)


def test_packed_mini_still_requires_fixed_width(monkeypatch):
    from scripts.mini_batch_schedule import SCHEDULE

    enable(monkeypatch, "bf16", "greedy")
    spec = draft("greedy")
    joint.validate_draft(spec, (5, 23, 41, 48))
    spec.num_speculative_tokens_per_batch_size = SCHEDULE
    with pytest.raises(ValueError, match="fixed width"):
        joint.validate_draft(spec, (5, 23, 41, 48))


def test_fail_closed(monkeypatch):
    assert joint.ARM is None
    with pytest.raises(ValueError):
        joint.settings()
    enable(monkeypatch, "int8", "probabilistic")
    for key, value in (("draft_sample_method", "greedy"), ("rejection_sample_method", "synthetic"),
                       ("use_local_argmax_reduction", True), ("dspark_draft_topk", 128),
                       ("kv_cache_dtype", "fp8"), ("num_speculative_tokens_per_batch_size", [(1, 4, 4)]),
                       ("custom_method", "other"), ("prefill_context_kv_only", True)):
        spec = draft("probabilistic")
        setattr(spec, key, value)
        with pytest.raises(ValueError):
            joint.validate_draft(spec, (5, 23, 41, 48))
    monkeypatch.delenv("CDNA2_MINI_INT8_KV")
    with pytest.raises(ValueError):
        joint.settings()
    with pytest.raises(ValueError):
        serve.mini_dspark_command("other", 4096)
    with pytest.raises(ValueError):
        serve.mini_dspark_command("greedy", 1048576)


def test_wheel_changes(tmp_path):
    stage.assemble(tmp_path, 2, "lut-32x128+lut-32x64", read(ROOT/"scripts/mini-mi210-linear.json"),
                   3, mini_parity=True)
    src = backend.read_tree(tmp_path)
    core = {n: (ROOT/"cdna2"/n).read_text(encoding="utf8") for n in ("mini.py", "cache.py", "mini_kv_dspark.py")}
    control, mixed = [wheels.adapt(src, core, arm) for arm in ("bf16", "int8")]
    ops = "cdna2_inkling/ops/cdna2.py"
    assert control[ops] == mixed[ops] and 'nv and choice == "packed_both"' in mixed[ops]
    assert "draft" not in mixed["cdna2/cache.py"] and "torch.int8" in mixed["cdna2/cache.py"]
    assert mixed["cdna2_inkling/dspark.py"] == src["dspark.py"]
    assert "cdna2/cache.py" not in control and "joint.validate_target" in mixed["cdna2/mini.py"]
    assert 'from .mini_kv import validate' not in mixed["cdna2/mini.py"]
    assert 'ARM = \'int8\'' in mixed["cdna2/mini_kv_dspark.py"]


@pytest.mark.parametrize("arm", ["batch", "trim4"])
def test_isolated_scheduled_wheel(tmp_path, monkeypatch, arm):
    from scripts import mini_batch_sites as sites
    from types import ModuleType

    stage.assemble(tmp_path/"plugin", 2, "lut-32x128+lut-32x64", read(ROOT/"scripts/mini-mi210-linear.json"),
                   3, mini_parity=True)
    src = backend.read_tree(tmp_path/"plugin")
    core = {"mini_kv_dspark.py": (ROOT/sites.load.JOINT).read_text(encoding="utf8")}
    packed = wheels.adapt(src, core, "bf16")
    packed[sites.DISPATCH] = (ROOT/sites.DISPATCH).read_text(encoding="utf8")
    for key in (sites.DISPATCH, sites.load.JOINT, sites.load.OPS):
        path = tmp_path/key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(packed[key], encoding="utf8")
    changes = sites.changes(tmp_path, arm)
    modules = []
    for key in (sites.load.JOINT, sites.DISPATCH):
        module = ModuleType("cdna2.test")
        module.__package__ = "cdna2"
        exec(changes[key], vars(module))
        modules.append(module)
    child, dispatch = modules
    assert child.TABLE == sites.table(arm) and repr(child.TABLE) in changes[sites.load.OPS]
    assert joint.WIDTHS == (8, 16, 24, 32) and joint.ARM is None
    cfg = sites.settings(tmp_path, {"bf16": "parent", arm: "child"}, arm)
    argv = cfg["argv"]
    options = json.loads(argv[argv.index("--speculative-config")+1])
    assert options["num_speculative_tokens"] == 7
    assert options["num_speculative_tokens_per_batch_size"] == cfg["batch_policy"]
    spec = draft("greedy")
    monkeypatch.setenv(child.ENV, "greedy")
    monkeypatch.setenv("CDNA2_EVIDENCE_DIR", str(tmp_path))
    for other, policy in sites.POLICIES.items():
        spec.num_speculative_tokens_per_batch_size = policy
        if other == arm:
            child.validate_draft(spec, (5, 23, 41, 48))
        else:
            with pytest.raises(ValueError):
                child.validate_draft(spec, (5, 23, 41, 48))
    spec.num_speculative_tokens_per_batch_size = cfg["batch_policy"]
    monkeypatch.delenv(child.ENV)
    monkeypatch.delenv("CDNA2_EVIDENCE_DIR")
    with pytest.raises(ValueError):
        child.validate_draft(spec, (5, 23, 41, 48))
    for q in (5, 8):
        for n in (1, 2, 3, 4):
            md = NS(max_query_len=q, num_actual_tokens=q*n, query_start_loc=NS(shape=(n+1,)),
                    seq_lens=NS(shape=(n,)))
            ctx = NS(attn_metadata={"layer": md}, cudagraph_runtime_mode=NS(name="FULL"))
            assert dispatch.eligible(ctx, n*q, child.WIDTHS) == (q == 5 or (arm == "batch" and n <= 2))
            for key, bad in (("max_query_len", 13-q), ("num_prefills", 1), ("is_prefill", True),
                             ("seq_lens", NS(shape=(n+1,))), ("num_actual_tokens", q*n-1)):
                with monkeypatch.context() as override:
                    override.setattr(md, key, bad, raising=False)
                    assert not dispatch.eligible(ctx, n*q, child.WIDTHS)


@pytest.mark.parametrize("width", joint.WIDTHS)
def test_dispatch_only_full_decode(monkeypatch, width):
    md = NS(max_query_len=8, num_actual_tokens=width, query_start_loc=NS(shape=(width//8+1,)),
            seq_lens=NS(shape=(width//8,)))
    ctx = NS(attn_metadata={"owner": md}, cudagraph_runtime_mode=NS(name="FULL"))
    assert verifier_dispatch.eligible(ctx, width) == (width <= 16)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", NS(
        get_forward_context=lambda: ctx, is_forward_context_available=lambda: True))
    dispatch = verifier_dispatch.Dispatch(joint.TABLE)
    dispatch.widths = joint.WIDTHS
    dispatch.enable_serving(joint.TABLE, joint.WIDTHS)
    with dispatch.target(width):
        assert dispatch.expert(width, True) == "packed_both"
        assert dispatch.expert(width, False) == "control"
    md.is_prefill = True
    with dispatch.target(width):
        assert dispatch.expert(width, True) == "control"
    dispatch.flush()
    assert dispatch.directory is None


def test_live_proof(tmp_path):
    directory = tmp_path/"evidence"
    cfg = dict(target="int8", sampler="probabilistic", site_sha256="site")
    bench.initialize(directory, cfg)
    formats = ["nvfp4"]*20 + ["mxfp8"]*4
    save(directory/"worker-0.json", dict(site_sha256="site", model="cdna2.mini", experts="cdna2_inkling.moe",
         rank=0, visits=[1]*6+[3]*12+[1]*6, loop_passes=3, method="dspark", formats=formats,
         activation="nvfp4/mxfp8", mini_fusion=None, fusion_enabled=False, kv="int8_full_bf16_sliding",
         kv_scale="fp32_per_token_head", vllm=runtime()["vllm"]))
    save(directory/"verifier-dispatch.json", dict(table=digest(joint.TABLE),
         keys=sorted("expert/"+k for k in joint.TABLE["expert"])))
    save(directory/"draft.json", dspark.expected_dispatch())
    receipt = dict(target="int8", sampler="probabilistic", rejection="standard", layout=joint.layout("int8"),
                   bound=dict(full=8, local=40, conv=48, draft=3), logits_shape=[4, 7, 200058])
    save(directory/"joint.json", receipt)
    bench.check(directory, cfg, formats)
    for change in (dict(logits_shape=None), dict(target="bf16"), dict(bound={}), dict(sampler="greedy")):
        save(directory/"joint.json", dict(receipt, **change))
        with pytest.raises(ValueError):
            bench.check(directory, cfg, formats)


def test_sampled_bodies_and_overlap(monkeypatch):
    import contextlib
    from threading import Barrier
    prompts = [[5]*16384+[i]*32 for i in range(4)]
    items = [dict(input_ids=p, max_tokens=256) for p in prompts]
    sync = Barrier(4, timeout=3)

    def reply(req, timeout):
        data = json.loads(req.data)
        assert data["stream"] and data["ignore_eos"] and data["seed"] == 31
        assert all(data[k] == v for k, v in bench.SAMPLING.items())
        def event(obj):
            return b"data: " + json.dumps(obj).encode()+b"\n"
        def stream():
            yield event(dict(choices=[dict(index=0, prompt_token_ids=data["prompt"], token_ids=[8])]))
            sync.wait()
            yield event(dict(choices=[dict(index=0, token_ids=[7]*255, finish_reason="length")]))
            yield event(dict(usage=dict(prompt_tokens=16416, completion_tokens=256,
                                        prompt_tokens_details=dict(cached_tokens=16384))))
            yield b"data: [DONE]\n"
        return contextlib.nullcontext(stream())

    monkeypatch.setattr(bench.urllib.request, "urlopen", reply)
    assert len(bench.batch(items, 31, hits=16384)) == 4
    assert not bench.request(items[0], 31)["ignore_eos"]
    for invalid in (items[:2], items[:3], items[:1]*4):
        with pytest.raises(ValueError):
            bench.batch(invalid, 31, hits=16384)


@pytest.mark.parametrize("bad", [None, "preempt", "serial", "replay", "miss"])
def test_measure_shared_history(tmp_path, monkeypatch, bad):
    directory = tmp_path/"evidence"
    bench.initialize(directory, dict(length=joint.LONG))
    items = [dict(input_ids=[1]*262144+[i]*32, max_tokens=256) for i in range(4)]

    def fake_batch(requests, seed, hits, probe):
        marker = read(directory/"draft-phase.json")
        start = marker["start_id"]
        phase = marker["phase"]
        # C4 verifications followed by the K=0 terminal store. Populate
        # the observer logs so the real drain check must succeed as well.
        fingerprints = [digest(x["input_ids"]) for x in requests]
        for seq, steps in enumerate([7]*32+[0]):
            common = dict(start_sha256=digest(start), phase=phase, seq=seq)
            n = 1 if bad == "serial" else len(requests)
            slots = [dict(owner_sha256=digest(i), prompt_sha256=fingerprints[i],
                          computed=hits+min(seq*8,255) if bad != "miss" else 0, admitted=seq == 0, width=8,
                          incoming=7, slot=i)
                     for i, x in enumerate(requests)]
            append(directory/"draft-schedule.jsonl", dict(common, returned=False, slots=slots,
                                                         configured_steps=7, skip_drafts=not steps,
                                                         preempted=bad == "preempt"))
            count = 8 if seq < 31 else 7 if steps else 1
            append(directory/"draft-schedule.jsonl", dict(common, returned=True, slots=[
                dict(slot, retired=False, finish="length" if not steps else None,
                     sampled=count, output_tokens=min(8*(seq+1),255) if steps else 256,
                     emitted_sha256=digest([8]*count)) for slot in slots]))
            mode = "decode-graph" if steps else None
            append(directory/"draft-worker.jsonl", dict(common, execution=mode, slots=slots[:n],
                   replays=int(bad != "replay" and steps > 0), graph_reqs=n if steps else 0,
                   requested_steps=steps, generations=0, storage=[] if steps else [[0, 8*n]]))
            append(directory/"draft-calls.jsonl", dict(marker, seq=seq, execution=mode, requested_steps=steps,
                   speculator="MiniDSparkSpeculator", query_width=8,
                   num_reqs=n, scheduled=[8]*n, is_prefilling=[False]*n, has_prefill=False, draft_tokens=7*n,
                   width=8*n, padded=8*n, decode_graph_eligible=True))
        return [dict(prompt_token_ids=x["input_ids"], output_token_ids=[8]*256,
                     start=1., first=2., last=4., end=5., completion_tokens=256, finish="length")
                for x in requests]

    monkeypatch.setattr(bench, "batch", fake_batch)
    if bad:
        with pytest.raises(ValueError):
            bench.measure(directory, 1, items, 7, hits=262144)
    else:
        report = bench.measure(directory, 1, items, 7, hits=262144)
        assert report["aggregate_tps"] == 256 and len(report["requests"]) == 4
        with pytest.raises(ValueError, match="fresh"):
            bench.measure(directory, 1, items, 7, hits=262144)
