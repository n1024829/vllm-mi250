import io
import json
import math
from types import SimpleNamespace as NS

import pytest

from vllm_cdna2 import serve
from vllm_cdna2.catalog import DATA, MINI, git_blob_id
from vllm_cdna2.io import read, sha
from vllm_cdna2.models.ergo import ergo_dspark
from vllm_cdna2.models.inkling2 import cpu_drafts, dspark
from vllm_cdna2.models.inkling2_mini.draft_evidence import DraftExecution
from vllm_cdna2.plugin import METHOD


@pytest.mark.parametrize(
    "change",
    [
        dict(method="none"),
        dict(method="unknown"),
        dict(method="dflash2"),
        dict(draft="/other"),
        dict(tp=2),
        dict(mode="graph"),
        dict(prefix_cache=True),
        dict(temperature=0.1),
        dict(mtp=None),
        dict(mtp="relative"),
        dict(num_speculative_tokens=8),
        dict(kv_cache_dtype="fp8"),
        dict(runtime="legacy"),
        dict(model=dspark.SMALL),
        dict(model="Amazon-FMR/Ergo"),
    ],
)
def test_incompatible(change, tmp_path):
    trial = dict(runtime="plugin", method="dspark", mtp=str(tmp_path))
    args = json.loads(serve.serve_command(trial)[-1])
    assert (
        args["model"] == str(tmp_path) and args["method"] == "dspark" and args["num_speculative_tokens"] == 7
    )
    assert "quantization" not in args and args["kv_cache_dtype"] == "bfloat16"
    with pytest.raises(ValueError):
        serve.serve_command(dict(trial, **change))


def test_mtp_alone_cannot_select_a_method(tmp_path):
    with pytest.raises(ValueError):
        serve.serve_command(dict(runtime="plugin", mtp=str(tmp_path)))
    assert "--speculative-config" not in serve.serve_command(dict(runtime="plugin", method="none"))


def test_locked_geometry():
    small = dspark.profile(dspark.SMALL)
    mini = dspark.profile()
    assert mini["target_layer_ids"] == [5, 23, 41, 48]
    assert small["target_layer_ids"] == [5, 11, 17, 23, 29, 35, 41, 48]
    for c, width, layers, count in ((mini, 2304, 3, 54), (small, 4608, 5, 84)):
        assert c["hidden_size"] == width and c["num_hidden_layers"] == layers
        assert c["block_size"] - 1 == 7 and c["intermediate_size"] == 4 * width
        shapes = dspark.shapes(c)
        assert len(shapes) == count
        assert shapes["fuse_weight"] == (layers + 1, len(c["target_layer_ids"]))
        assert shapes["layers.1.self_attn.k_proj_ctx.weight"] == (1024, width)
        assert shapes["layers.1.self_attn.q_proj.weight"] == (width * 4 // 3, width)
        assert shapes["markov_head.rnn_proj.weight"] == (768, 512 + width * 2)
    assert sum(math.prod(d) * 2 for d in dspark.shapes(mini).values()) + 5672 == dspark.LIMIT


@pytest.mark.parametrize("bad", ["names", "shape", "dtype", "offsets", "length"])
def test_corrupt_header(tmp_path, bad):
    path = tmp_path / "mtp"
    tensor = dict(dtype="BF16", shape=[2], data_offsets=[0, 4])
    header = {"w": tensor}
    if bad == "names":
        header["extra"] = tensor
    elif bad == "shape":
        tensor["shape"] = [1, 2]
    elif bad == "dtype":
        tensor["dtype"] = "F16"
    elif bad == "offsets":
        tensor["data_offsets"] = [1, 5]
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(3 if bad == "length" else 4))
    with pytest.raises(ValueError):
        dspark.check_header(path, {"w": (2,)})


def test_staging_cap_hash_revision_and_atomic_publish(tmp_path, monkeypatch):
    cfg, dst = tmp_path / "target", tmp_path / "draft"
    cfg.mkdir()
    (cfg / "config.json").write_bytes(b"mini")
    header = b'{"w":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}}'
    data = len(header).to_bytes(8, "little") + header + bytes(4)
    original = tmp_path / "source"
    original.write_bytes(data)
    lock = dict(
        revision=dspark.REVISION,
        files=[
            dict(name=dspark.WEIGHT, sha256=sha(original), size=len(data)),
            dict(name="config.json", git_blob=git_blob_id(b"mini")),
        ],
    )
    monkeypatch.setattr(dspark, "models", lambda: {MINI: lock})
    monkeypatch.setattr(dspark, "LIMIT", len(data))
    monkeypatch.setattr(dspark, "profile", lambda: {})
    monkeypatch.setattr(dspark, "shapes", lambda c: {"w": (2,)})
    calls = []

    def urlopen(url, **kwargs):
        calls.append(url)
        src = io.BytesIO(data + b"must not read")
        src.status, src.headers = 200, {}
        return src

    monkeypatch.setattr(dspark.urllib.request, "urlopen", urlopen)
    with pytest.raises(ValueError):
        dspark.stage(cfg, dst, cap_bytes=len(data) - 1)
    assert not dst.exists() and not calls
    original.write_bytes(data[:-1] + b"z")
    with pytest.raises(ValueError, match="SHA-256"):
        dspark.stage(cfg, dst, original)
    assert not dst.exists() and not calls
    dspark.stage(cfg, dst, cap_bytes=len(data))
    assert calls == [f"https://huggingface.co/{MINI}/resolve/{dspark.REVISION}/mtp.safetensors"]
    assert not (cfg / dspark.WEIGHT).exists() and (dst / dspark.WEIGHT).read_bytes() == data
    lock["revision"] = "drift"
    with pytest.raises(ValueError, match="revision"):
        dspark.verify_draft(dst)


def test_ergo_header_before_torch(tmp_path, monkeypatch):
    pin = cpu_drafts.spec("ergo")
    layout = ergo_dspark.shapes(pin["config"])
    assert len(layout) == 62 and layout["layers.4.self_attn.k_proj.weight"] == (1024, 8192)
    assert not any("_ctx." in name for name in layout)
    path = tmp_path / "model.safetensors"
    header = b'{"fc.weight":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}}'
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    pin["files"] = {path.name: dict(size=path.stat().st_size, sha256=sha(path))}
    monkeypatch.setattr(cpu_drafts, "spec", lambda name: pin)
    with pytest.raises(ValueError, match="draft names"):
        cpu_drafts.verify("ergo", tmp_path)
    monkeypatch.setattr(ergo_dspark, "shapes", lambda config: {"fc.weight": (2,)})
    assert cpu_drafts.verify("ergo", tmp_path)["files"] == pin["files"]


def test_ergo_separate_draft():
    lock = read(DATA / "ergo-dspark.lock.json")
    result = ergo_dspark.configuration(lock)
    assert result["num_speculative_tokens"] == 8 and not result["serving"]
    assert result["architecture"] == "Qwen3DSparkModel"
    assert lock["files"]["model.safetensors"]["size"] == 6476228114
    for invalid in [
        dict(lock, target_revision="changed"),
        dict(lock, target=MINI),
        dict(lock, config=dict(lock["config"], block_size=7)),
        dict(lock, config=dict(lock["config"], architectures=["Inkling2DSparkModel"])),
    ]:
        with pytest.raises(ValueError):
            ergo_dspark.configuration(invalid)
    with pytest.raises(ValueError):
        ergo_dspark.check_registry("ErgoForCausalLM", "")


def test_config_and_worker_contract():
    c = dspark.profile()
    hf = NS(
        **c,
        architectures=[dspark.ARCH],
        is_causal=False,
        sample_from_anchor=False,
        draft_block_size=8,
        dspark_block_size=7,
    )
    spec = NS(
        target_model_config=NS(
            quantization=METHOD, hf_config=NS(model_type="inkling2_loop", text_config=NS(num_loop_passes=3))
        ),
        draft_model_config=NS(hf_config=hf, dtype="bfloat16", quantization=None),
        target_parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        draft_tensor_parallel_size=1,
        num_speculative_tokens=7,
        method="dspark",
        rejection_sample_method="standard",
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
        quantization=None,
        kv_cache_dtype="bfloat16",
    )
    capture = tuple(c["target_layer_ids"])
    dspark.validate_spec(spec, capture)
    for ids in ((6, 24, 42, 49), (5, 41, 23, 48), (5.0, 23, 41, 48), None):
        with pytest.raises(ValueError):
            dspark.validate_spec(spec, ids)
    for obj, key, value in [
        (spec.draft_model_config, "quantization", METHOD),
        (spec.target_model_config, "quantization", None),
        (spec, "method", "mtp"),
        (spec, "draft_sample_method", "probabilistic"),
        (hf, "quantization_config", {}),
        (hf, "is_causal", True),
        (hf, "hidden_size", 4608),
    ]:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(obj, key, value, raising=False)
            with pytest.raises(ValueError):
                dspark.validate_spec(spec, capture)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_tp_parallel_contract(tp, monkeypatch):
    c = dspark.profile()
    hf = NS(
        **c,
        architectures=[dspark.ARCH],
        is_causal=False,
        sample_from_anchor=False,
        draft_block_size=8,
        dspark_block_size=7,
    )
    parallel = NS(
        tensor_parallel_size=tp,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    spec = NS(
        target_model_config=NS(
            quantization=METHOD,
            max_model_len=4096,
            hf_config=NS(model_type="inkling2_loop", text_config=NS(num_loop_passes=3)),
        ),
        draft_model_config=NS(hf_config=hf, dtype="bfloat16", quantization=None),
        target_parallel_config=parallel,
        draft_tensor_parallel_size=tp,
        num_speculative_tokens=7,
        method="dspark",
        rejection_sample_method="standard",
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
        quantization=None,
        kv_cache_dtype="bfloat16",
    )
    capture = tuple(c["target_layer_ids"])
    dspark.validate_spec(spec, capture)
    for owner, key, value in [
        (parallel, "tensor_parallel_size", 3),
        (parallel, "tensor_parallel_size", 4.0),
        (parallel, "tensor_parallel_size", 8),
        (parallel, "tensor_parallel_size", 16),
        (parallel, "pipeline_parallel_size", 2),
        (parallel, "decode_context_parallel_size", 2),
        (parallel, "prefill_context_parallel_size", 2),
        (parallel, "data_parallel_size", 2),
        (spec, "draft_tensor_parallel_size", 1 if tp != 1 else 2),
        (spec, "kv_cache_dtype", "int8"),
        (spec, "kv_cache_dtype", "fp8"),
    ]:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(owner, key, value)
            with pytest.raises(ValueError):
                dspark.validate_spec(spec, capture)
    monkeypatch.setattr(spec.target_model_config, "max_model_len", 262928)
    if tp == 1:
        dspark.validate_spec(spec, capture)
    else:
        with pytest.raises(ValueError):
            dspark.validate_spec(spec, capture)
        monkeypatch.setenv("VLLM_CDNA2_MINI_PROFILE", "256k-shared")
        if tp == 2:
            dspark.validate_spec(spec, capture)
        else:
            with pytest.raises(ValueError):
                dspark.validate_spec(spec, capture)


def binding_fixture():
    norm = type("Inkling2RMSNorm", (), {})()
    model = NS(embed_tokens=object(), embed_norm=norm, aux_hidden_state_layers=(5, 23, 41, 48))
    target = NS(model=model, lm_head=object())
    worker = type(
        "MiniDSparkSpeculator", (), dict(num_speculative_steps=7, requires_non_causal=True, dtype="bfloat16")
    )()
    owners = [
        NS(
            layer_name=str(i),
            sliding_window=w,
            kv_cache_dtype="auto",
            get_attn_backend=lambda: NS(get_name=lambda: "TRITON_ATTN"),
        )
        for i, w in enumerate([1024, None, 1024])
    ]
    draft = type(dspark.ARCH, (), dict(__module__="vllm_cdna2.models.inkling2.backend.dspark"))()
    draft.model = NS(
        embed_tokens=model.embed_tokens, embed_norm=norm, layers=[NS(self_attn=NS(attn=a)) for a in owners]
    )
    return target, draft, worker, owners


def test_actual_binding_identity():
    target, draft, worker, owners = binding_fixture()
    draft.lm_head, draft.valid_vocab = target.lm_head, 200058
    assert dspark.bindings(target, draft, worker) == dspark.expected_dispatch()
    for obj, key in (
        (draft, "lm_head"),
        (draft.model, "embed_tokens"),
        (draft.model, "embed_norm"),
        (owners[0], "sliding_window"),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(obj, key, object())
            with pytest.raises(ValueError):
                dspark.bindings(target, draft, worker)


def test_sharded_binding_uses_global_vocab_from_config():
    target, draft, worker, _ = binding_fixture()
    draft.lm_head, draft.valid_vocab = target.lm_head, 49290
    draft.config = NS(vocab_size=200058)
    assert dspark.bindings(target, draft, worker) == dspark.expected_dispatch()
    assert draft.valid_vocab == 49290
    for config in (NS(vocab_size=201024), NS(), None):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(draft, "config", config)
            with pytest.raises(ValueError):
                dspark.bindings(target, draft, worker)


def test_graph_observation_separate_from_dummy(tmp_path, monkeypatch):
    class Stock:
        def propose(self, *a, **kw):
            self._prepare_graph_replay()

        def _prepare_graph_replay(self):
            pass

    class TestDraft(DraftExecution, Stock):
        num_query_per_req = 8

    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(tmp_path))
    batch = NS(num_reqs=1, num_tokens=8)
    spec = TestDraft()
    spec.propose(batch, dummy_run=True)
    assert not list(tmp_path.iterdir())
    spec.propose(batch)
    assert read(tmp_path / "draft-execution.json")["modes"] == ["decode-graph"]
