"""Exercise generated launch paths without importing PyTorch, vLLM or Triton."""
import ast
import os
from pathlib import Path
import shutil
from types import SimpleNamespace as NS

import pytest

from cdna2 import stage
from cdna2.io import read
from cdna2.models import ROOT


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import prefill_bench
    import prefill_stage
    return NS(bench=prefill_bench, stage=prefill_stage)


def test_control(parity, tools, tmp_path):
    changes = tools.stage.adapt(parity)
    assert set(changes) == {"ops/cdna2.py", "moe.py"}
    stage.check_router(parity["model.py"], changes["moe.py"])
    for key, text in changes.items():
        compile(text, key, "exec")
    for name in ("_grouped_mm", "_quantize_rows", "_rn_div", "_e4m3"):
        def kernel(files):
            return next(ast.dump(n) for n in ast.parse(files["ops/cdna2.py"]).body
                        if getattr(n, "name", "") == name)
        assert kernel(changes) == kernel(parity)
    if os.getenv("MINI_PREFILL_BUILDS"):
        builds = Path(os.environ["MINI_PREFILL_BUILDS"])
        identities = tools.stage.verify(builds)
        assert identities["control"] != identities["pair"]
        copied = tmp_path / "copy"
        shutil.copytree(builds, copied)
        (copied / "pair/site/cdna2_inkling/ops/cdna2.py").write_bytes(b"# stale")
        with pytest.raises(ValueError):
            tools.stage.verify(copied)


def dispatch(sources, tokens, nv, case, pass_index, *, receipt=None):
    from test_mini_fusion import Tensor, layout
    layer = NS(gate=NS(topk=8, weight=Tensor((128, 2304)), bias=None, route_scale=8),
               routing_captures=[NS(capture_fn=None)]*3, experts=layout(nv), expert_map=None,
               _pair_enabled=case != "speculative")
    requests = tokens if case == "batched" else 2 if case == "mixed" else 1
    md = NS(max_query_len=1 if case == "batched" else tokens - int(case == "mixed"),
            num_actual_tokens=tokens - int(case == "padded"), query_start_loc=Tensor((requests+1,)),
            seq_lens=Tensor((requests,)))
    conv = NS(query_start=Tensor((tokens,)), seq_idx=Tensor((tokens,)))
    ctx = NS(attn_metadata={"conv": conv, "attention": md}, is_padding=Tensor((tokens,)),
             cudagraph_runtime_mode=NS(name="FULL" if case == "graph" else "NONE"))
    if case in ("padded-first", "padded-last", "agreement", "incomplete"):
        other = NS(**vars(md))
        if case.startswith("padded-"):
            other.num_actual_tokens = other.max_query_len = tokens - 1
        elif case == "incomplete":
            del other.query_start_loc
        left, right = (other, md) if case == "padded-first" else (md, other)
        ctx.attn_metadata = {"attention": left, "conv": conv, "other": right}
    if case == "conv-only":
        del ctx.attn_metadata["attention"]
    if case == "microbatch":
        ctx.attn_metadata = [ctx.attn_metadata]
    if case == "unsupported":
        layer.experts.w2_weight_scale.dense = False
    calls = []

    class Launch:
        def __init__(self, name):
            self.name = name
            self.fn = NS(__name__=name)

        def __getitem__(self, grid):
            def record(*args, **kwargs):
                calls.append(self.name)
                if self.name == "_pair_plan":
                    assert grid == (1,) and args[3] == min(376, 128 + (tokens*8-128)//16)
                    self.widths = args[2]
                elif self.name in ("_grouped_mm", "_paired_mm", "_prefill_next"):
                    if self.name == "_paired_mm":
                        assert args[0] is ns["_pair_plan"].widths
                        args = args[1:]
                    assert args[13] == (8 if calls.count(self.name) == 1 else 1)
                    assert args[15:18] == (16, 32, 128 if nv else 64)
                    assert kwargs["LOADER"] == 2 and kwargs["enable_fp_fusion"] is False
                    assert kwargs.get("waves_per_eu") == (3 if tokens == 1 else None)
                    assert kwargs["num_stages"] == 1 and kwargs["num_warps"] == 2 and "kpack" not in kwargs
            return record

    torch = NS(Tensor=Tensor, float8_e4m3fn="float8", bfloat16="bfloat16", float16="float16",
               float32="float32", uint8="uint8", empty_like=lambda t, dtype: Tensor(t.shape, dtype),
               argsort=lambda x, **kwargs: x, nn=NS(functional=NS(logsigmoid=lambda x: x)))
    ns = dict(torch=torch, triton=NS(next_power_of_2=lambda n: 1 << (n-1).bit_length()),
              get_forward_context=lambda: ctx, is_forward_context_available=lambda: case != "missing",
              linear_k_groups=lambda x, w: Tensor((tokens, 128)), envs=NS(VLLM_MOE_SKIP_PADDING=True),
              moe_align_block_size=lambda *a, **kw: (None, Tensor((376,), "int32"), None))
    ops = ast.parse(sources["ops/cdna2.py"])
    for fn in ops.body:
        if isinstance(fn, ast.FunctionDef) and fn.decorator_list:
            ns[fn.name] = Launch(fn.name)
    ops.body = [n for n in ops.body if isinstance(n, ast.FunctionDef) and not n.decorator_list]
    exec(compile(ops, "<ops>", "exec"), ns)
    ns["_obs"] = NS(chunk_calls=receipt)
    ns["cdna2"] = NS(**ns, verifier_launches=NS(expert=lambda *a: "control", seen=set()),
                     dispatch=NS(PLANNED=()))
    tree = ast.parse(sources["moe.py"])
    cls = next(n for n in tree.body if getattr(n, "name", "") == "Cdna2MoE")
    forward = next(n for n in cls.body if getattr(n, "name", "") == "forward")
    tree.body = [n for n in tree.body if getattr(n, "name", "") in ("_mini_layout", "_solo_prefill")] + [forward]
    exec(compile(tree, "<moe>", "exec"), ns)
    result = ns["forward"](layer, Tensor((tokens, 2304)), pass_index)
    assert result.padded is (case != "missing") and result.shape == (tokens, 2304)
    return calls


@pytest.mark.parametrize("nv", [True, False])
def test_guard_and_all_passes(parity, tools, nv):
    changed = tools.stage.adapt(parity)
    control = ["_quantize_rows", "_grouped_mm"] * 2
    pair = ["_pair_plan"] + ["_quantize_rows", "_paired_mm"] * 2
    for n in [1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513]:
        assert dispatch(parity, n, nv, "solo", 0) == control
        assert dispatch(changed, n, nv, "solo", 0) == (pair if 256 <= n <= 512 else control)
    for idx in range(3):
        assert dispatch(changed, 512, nv, "solo", idx) == pair
        assert dispatch(changed, 512, nv, "agreement", idx) == pair
        for case in ("batched", "mixed", "padded", "microbatch", "missing", "graph", "unsupported", "speculative",
                     "padded-first", "padded-last", "incomplete", "conv-only"):
            assert dispatch(changed, 512, nv, case, idx) == control


def test_dry_and_invalid_receipts(tmp_path, tools, monkeypatch):
    bench = tools.bench
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected remote or local runtime operation")
    monkeypatch.setattr(bench.serve, "serving", forbidden)
    monkeypatch.setattr(bench.job.urllib.request, "urlopen", forbidden)
    root = tmp_path / "dry"
    sites = {"control": "1"*64, "pair": "2"*64}
    summary = bench.rehearse(root, sites)
    assert summary["synthetic"] and summary["streams"] == 160 and len(summary["faults_rejected"]) == 5
    with pytest.raises(FileNotFoundError):
        bench.prerequisites(root, sites, tmp_path / "ref")
    with pytest.raises(ValueError):
        bench.check_isolation([], 0)
    with pytest.raises(ValueError):
        bench.compare([])
    sample = dict(tokens=512, layer=0, exact=True, isolated=True, changed_replay=True,
                  initial=["a"*64]*3, changed=["b"*64]*3, stages=dict.fromkeys(
                      ["w13", "activation", "w2", "result"], "c"*64),
                  samples_ms=dict(control=[1.0]*20, candidate=[1.0]*20))
    receipt = dict(job="components", device=dict(name="MI210", arch="gfx90a"), site=sites["pair"],
                   results=[dict(sample, tokens=n, layer=i) for n in (512, 511, 256) for i in (0, 20)])
    bench.check_components(receipt, sites["pair"])
    for key, bad in (("changed", sample["initial"]), ("exact", False), ("isolated", False),
                     ("changed_replay", False), ("samples_ms", {}), ("stages", {})):
        receipt["results"][0] = dict(sample, **{key: bad})
        with pytest.raises(ValueError):
            bench.check_components(receipt, sites["pair"])


def test_profile_dispatch(tools):
    phases = {}
    for name, steps, tokens, replay in (("prefill", 2, 512, 0), ("decode", 127, 1, 1)):
        counts = {"_quantize_rows": 2, "_pair_plan": 1-replay, "_paired_mm": 2*(1-replay),
                  "_grouped_mm": replay*2}
        phases[name] = dict(scheduled_steps=[dict(tokens=tokens, launches=replay)]*steps,
                            graph_launches=steps*replay, scheduled_replays=steps*replay,
                            kernels=[dict(name=n+".kd", calls=c*48*steps) for n, c in counts.items()])
    record = dict(input_tokens=1024, output_tokens=128, repeats=5, phases=phases)
    tools.bench.trace(record, "pair")
    with pytest.raises(ValueError):
        tools.bench.trace(record, "control")
    phases["decode"]["kernels"][2]["calls"] += 1
    with pytest.raises(ValueError):
        tools.bench.trace(record, "pair")


def test_counter_sources(tools):
    sample = 'vllm:request_prefill_time_seconds_sum{model_name="mini"} 0.32\n'
    for src in tools.bench.job.SOURCES:
        sample += f'vllm:prompt_tokens_by_source_total{{engine="0",source="{src}"}} 512.0\n'
    result = tools.bench.job.counters(sample)
    assert result["local_compute"] == 512 and result["request_prefill_time_sum"] == .32
    with pytest.raises(ValueError):
        tools.bench.job.counters(sample + sample)
    with pytest.raises(ValueError):
        tools.bench.job.counters("")


def test_memory_evidence(tools):
    data = [dict(start=3, end=6)]
    samples = [dict(clock=t) for t in range(2, 8)]
    assert tools.bench.telemetry(samples, data, 1) == 7
    for bad in ([], samples[:3], samples[2:], samples[::5], [dict(clock=2, synthetic=True), *samples[1:]]):
        with pytest.raises(ValueError):
            tools.bench.telemetry(bad, data, 1)
    with pytest.raises(ValueError):
        tools.bench.telemetry(samples, data, 3)


def test_gfx90a_artifacts():
    # Optional offline audit of the binary artefacts. The ordinary CPU tier
    # does not require Triton or a build tree.
    import re
    from cdna2.io import sha
    if not os.getenv("MINI_PREFILL_GFX90A"):
        return
    root = Path(os.environ["MINI_PREFILL_GFX90A"])
    report = read(root / "summary.json")
    assert report["target"] == "hip:gfx90a:64" and report["compiler"] == "3.9.0"
    records = report["kernels"]
    assert len(records) == 34
    for key, row in records.items():
        assert row["hsaco"] == sha(root / (key + ".hsaco"))
        stats = row["stats"]
        assert stats["wavefront_size"] == 64
        assert not any(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count", "scratch",
                                          "private_segment_fixed_size"))
    for shape in ("nv13", "nv2", "mx13", "mx2"):
        assert len({records[shape+"decode"+arm]["stats"]["text_sha256"] for arm in ("control", "pair")}) == 1
        for parity in ("odd", "even"):
            key = shape + parity
            base, pair = (records[k]["stats"] for k in (key, key+"pair"))
            assert base["instructions"] == pair["instructions"] and base["mfma"]*3 == pair["mfma"]
            assert base["shared"] == pair["shared"]
            old, = base["loops"]
            small, large = sorted(pair["loops"], key=lambda r: r["mfma"])
            assert large["mfma"] == 2*old["mfma"] == 2*small["mfma"]
            assert large["loads"] == old["loads"] == 2
            assert large["conversions"] == old["conversions"] > 0
            ir = (root / (key + "pair.ttir")).read_text(encoding="utf8").split("scf.for")[-1]
            assert len(re.findall(r"tt.load .*tt.ptr<i8>", ir)) == 2
            a, b = re.findall(r"tt.dot (%\w+), (%\w+), (%\w+) :", ir)
            assert a[0] != b[0] and a[1] == b[1] and a[2] != b[2]
