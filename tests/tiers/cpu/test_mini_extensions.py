"""No server, accelerator, checkpoint or upstream checkout required."""
import json
from types import SimpleNamespace as NS

import pytest

from cdna2 import dspark, linear_rotation as rotation, linear_timing as linear, mini_width, serve
from cdna2.io import digest, read, save
from cdna2.plugin import METHOD
from cdna2.speculation import spec_args
from scripts import conv_tail_study as tail, dspark_fake, mini_extensions as host, mini_width_study as study


def configuration(name):
    c = dspark.profile()
    hf = NS(**c, architectures=[dspark.ARCH], is_causal=False, sample_from_anchor=False,
            draft_block_size=8, dspark_block_size=7)
    size = mini_width.width(name)
    return NS(target_model_config=NS(quantization=METHOD, hf_config=NS(
                  model_type="inkling2_loop", text_config=NS(num_loop_passes=3))),
              draft_model_config=NS(hf_config=hf, dtype="bfloat16", quantization=None),
              target_parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
              draft_tensor_parallel_size=1, num_speculative_tokens=size.draft,
              num_speculative_tokens_per_batch_size=json.loads(json.dumps(size.schedule)),
              method="dspark", rejection_sample_method="standard", draft_sample_method="greedy",
              enable_adaptive_verification=False, prefill_context_kv_only=False, quantization=None,
              kv_cache_dtype="bfloat16")


@pytest.mark.parametrize("name", mini_width.ARMS)
def test_width_config(name, tmp_path):
    size = mini_width.width(name)
    spec = configuration(name)
    trial = dict(runtime="plugin", method="dspark", mtp=str(tmp_path / "mtp"), width_arm=name,
                 num_speculative_tokens=size.draft, mode="decode-graph")
    args = spec_args(trial)
    assert args["num_speculative_tokens"] == size.draft
    assert args.get("num_speculative_tokens_per_batch_size") == size.schedule
    capture = tuple(dspark.profile()["target_layer_ids"])
    mini_width.configure(spec, name, capture)
    config = NS(speculative_config=spec, model_config=NS(max_model_len=4096),
                cache_config=NS(enable_prefix_caching=False),
                scheduler_config=NS(max_num_seqs=16, max_num_batched_tokens=512))
    worker = NS(vllm_config=config, num_query_per_req=size.draft+1, num_speculative_steps=size.draft)
    assert mini_width.check_worker(worker, name)["verified_width"] == size.verify
    worker.num_query_per_req += 1
    with pytest.raises(ValueError):
        mini_width.check_worker(worker, name)
    wrong = configuration(name)
    wrong.draft_model_config.hf_config.draft_block_size = 5
    with pytest.raises(ValueError):
        mini_width.configure(wrong, name, capture)
    with pytest.raises(ValueError):
        spec_args(dict(trial, prefix_cache=True))
    with pytest.raises(ValueError):
        spec_args(dict(trial, dspark_variant="intuit"))
    trial.pop("width_arm")
    with pytest.raises(ValueError):
        spec_args(dict(trial, num_speculative_tokens=4))


@pytest.mark.parametrize("mode,clients", [("eager", 1), ("decode-graph", 2)])
def test_width_replay(tmp_path, mode, clients):
    report = study.rehearse(tmp_path, dspark_fake.synthetic(), mode, clients, 1)
    assert set(report) == set(mini_width.ARMS)
    for name, size in mini_width.ARMS.items():
        assert report[name]["requests"] == 8 and report[name]["draft"] == size.draft
        assert len(report[name]["accepted_by_position"]) == size.verify
    path = tmp_path / "trim4/dspark-0/draft.json"
    save(path, dspark.expected_dispatch("direct4"))
    with pytest.raises(ValueError):
        study.run(tmp_path, read(tmp_path / "plan.json"))


@pytest.mark.parametrize("fault", ["ids", "recovery", "fallback", "missing", "steps"])
def test_width_faults(tmp_path, fault):
    with pytest.raises(ValueError):
        study.rehearse(tmp_path, dspark_fake.synthetic(), "decode-graph", 2, 1, fault)


def test_tail_configuration():
    trial = dict(runtime="plugin", tp=1, prefix_cache=False, max_seqs=1,
                 mode="decode-graph", conv_tail_study="tail", api_validation=True)
    cmd = serve.serve_command(trial)
    assert cmd == serve.serve_command(dict(trial, conv_tail_study="control"))
    assert cmd[cmd.index("--block-size")+1] == "32"
    assert json.loads(cmd[cmd.index("--compilation-config")+1])["cudagraph_capture_sizes"] == [1]
    for key, value in (("tp", 2), ("max_seqs", 2), ("prefix_cache", True), ("conv_tail_study", "bad")):
        with pytest.raises(ValueError):
            serve.serve_command(dict(trial, **{key: value}))
    cmd = serve.serve_command(dict(trial, prefix_cache=True, chunk_budget=4096),
                              max_model_len=serve.MINI_256K, retention=16384)
    assert "--enable-prefix-caching" in cmd and "--enable-hybrid-kv-cache-manager" in cmd


@pytest.mark.parametrize("phase", tail.PHASES)
def test_tail_verify(tmp_path, phase):
    long_run = phase == "256k"
    results = []
    for arm in ("control", "tail"):
        job = dict(phase=phase, arm=arm, build=arm, budget=4096 if long_run else 512)
        root = tmp_path / arm
        out = root / "engine"
        save(root / "job.json", job)
        save(out / "worker-0.json", dict(site_sha256=arm, kv="bfloat16", rocr="0",
             fusion_enabled=False, device_name="MI210"))
        (root / "hbm.jsonl").write_text('{"hbm_devices":[{"used_bytes":100,"bus":"x"}]}\n')
        if arm == "tail":
            for i in range(6):
                save(out / f"conv-tail-{i}.json", dict(group=i, prefix=long_run, block=8, pages=64,
                     null=47 if long_run else 63, checkpoints=16 if long_run else 0))
        def row(prompt):
            return dict(prompt_sha256=digest(prompt), generated_sha256=digest(prompt), generated=128,
                        ttft_s=1, tpot_s=1, raw_finish="length", passed=True)
        record = dict(admitted=True, checks=[row(p) for p in tail.prompts()], capacity=300000,
                      full_graph_counts={} if phase == "4k-eager" else {"1": 130})
        if long_run:
            record.update(alignment=32, length=serve.MINI_256K, retention=16384, chunk_budget=4096,
                          timings=[dict(row(i), cached_tokens=0, expected_hits=0, generated=256,
                                        phase="measured" if i >= 4 else "warmup") for i in range(14)],
                          checks=[dict(row(i), cached_tokens=32, expected_hits=32, token_match=True)
                                  for i in range(4)])
        save(out / "receipt.json", record)
        results.append(tail.verify(root, job))
    assert tail.compare(*results)["parity"]
    record["checks"][1]["generated_sha256"] = digest("changed")
    save(out / "receipt.json", record)
    with pytest.raises(ValueError):
        tail.compare(results[0], tail.verify(root, job))
    (out / "conv-tail-2.json").unlink()
    with pytest.raises(ValueError):
        tail.verify(root, job)


@pytest.mark.parametrize("args,n", [(["width"], 7), (["rotation"], 0), (["tail", "--phase", "256k"], 2)])
def test_dry_default(tmp_path, monkeypatch, args, n):
    monkeypatch.setattr(host.conv_tail_stage, "prepare", lambda p: dict(control="a", tail="b"))
    out = tmp_path / "uncreated"
    result = host.run(host.parse(["--output", str(out), *args]))
    assert result["engine_starts"] == n and not result["execute"] and not out.exists()


def test_rotation_matched():
    for s, n, k, _ in linear.shapes():
        budget = 64*rotation.MIB
        slots, size, launches = linear.rotation(s, n, k, budget)
        assert slots >= 2 and size >= budget and launches % slots == 0 and launches >= 32
        keys = ["-".join(map(str, p)) for p in linear.launches(s, n)]
        times = dict.fromkeys(keys, 2)
        hot = dict(streams=s, n=n, k=k, tokens=5, slots=slots, graph_launches=launches, control=keys[0],
                   rotation=False, weight_bytes=size//slots, dtype="bf16", rejected={}, median_us=times,
                   samples_us={key: [2]*15 for key in keys})
        cold = dict(hot, rotation=True, weight_bytes=size, median_us=dict(times, **{keys[1]: 1}),
                    samples_us=dict(hot["samples_us"], **{keys[1]: [1]*15}))
        assert rotation.compare(hot, cold, budget)["rotated_ratio"] == .5
        for change in (dict(tokens=8), dict(weight_bytes=size-1), dict(samples_us={}), dict(slots=1)):
            with pytest.raises(ValueError):
                rotation.compare(hot, dict(cold, **change), budget)
