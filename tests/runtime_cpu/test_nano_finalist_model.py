"""Pinned-runtime admission, metadata fallback and C1 kernel compilation checks."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture(autouse=True)
def clean_flags(monkeypatch):
    for key in list(os.environ):
        if key.startswith("VLLM_CDNA2_NANO_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")


def config(depth=0):
    return NS(
        model_config=NS(enforce_eager=True, dtype=__import__("torch").bfloat16, max_model_len=4096),
        cache_config=NS(enable_prefix_caching=False, use_replayssm=False),
        parallel_config=NS(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        num_speculative_tokens=depth,
        scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=2),
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )


def patch_runtime(monkeypatch, *, bank=None):
    import torch

    from vllm_cdna2.models.mistral5_nano import integration

    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: NS(gcnArchName="gfx90a:sramecc+"))
    monkeypatch.setattr(integration, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(integration, "get_tensor_model_parallel_rank", lambda: 0)
    if bank is None:
        monkeypatch.setattr(integration, "Bank", lambda *args, **kwargs: NS())
    else:
        monkeypatch.setattr(integration, "Bank", bank)
    return integration


def test_off_path_skips_finalist_import_and_objects(monkeypatch):
    integration = patch_runtime(monkeypatch)
    name = "vllm_cdna2.models.mistral5_nano.finalist_model"
    saved = sys.modules.pop(name, None)
    try:
        target = integration.CDNA2NanoForCausalLM(vllm_config=config())
        assert not hasattr(target, "finalist_plan")
        assert target.decode_graph is None
        assert name not in sys.modules
    finally:
        if saved is not None:
            sys.modules[name] = saved


def test_c1_admission_before_bank_and_graph_off(monkeypatch):
    integration = patch_runtime(monkeypatch)
    monkeypatch.setenv("VLLM_CDNA2_NANO_FINALIST", "c1")
    target = integration.CDNA2NanoForCausalLM(vllm_config=config())
    assert target.finalist_plan.name == "c1" and target.finalist_plan.rows == 1
    assert target.decode_graph is None
    monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_4K", "1")
    target = integration.CDNA2NanoForCausalLM(vllm_config=config())
    assert target.prefill and target.finalist_plan.key.endswith("w2-w2-b8")


@pytest.mark.parametrize(
    "flags,depth,match",
    [
        ({"VLLM_CDNA2_NANO_FINALIST": "c4-wide"}, 0, "#69"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c4"}, 0, "#69"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c4-narrow"}, 0, "#69"),
        ({"VLLM_CDNA2_NANO_FINALIST": "unknown"}, 0, "Unknown"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_GRAPH_4K": "1"}, 0, "GRAPH_4K=0"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_CONV_SILU": "1"}, 0, "GRAPH_4K|finalist"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_PETIT_W1": "8"}, 0, "row-major"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_EXPERT_TILE": "32"}, 0, "row-major"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_EXPERT_REUSE": "1"}, 0, "row-major"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_MXFP4_FP16": "1"}, 0, "arithmetic"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_MXFP4_STREAM": "1"}, 0, "#68"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_STACK_GDP": "1"}, 0, "#64"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1", "VLLM_CDNA2_NANO_FUSED_ROUTER": "1"}, 0, "#64|GRAPH_4K"),
        ({"VLLM_CDNA2_NANO_FINALIST": "c1"}, 1, "speculation off"),
    ],
)
def test_incompatible_flags_fail_before_bank(monkeypatch, flags, depth, match):
    integration = patch_runtime(
        monkeypatch, bank=lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    for key, value in flags.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=match):
        integration.CDNA2NanoForCausalLM(vllm_config=config(depth))


@pytest.mark.parametrize("slots, match", [(2, "C4 isolation"), (4, "four-request admission")])
def test_c1_finalist_rejects_c4_before_bank(monkeypatch, slots, match):
    integration = patch_runtime(
        monkeypatch, bank=lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    monkeypatch.setenv("VLLM_CDNA2_NANO_FINALIST", "c1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", "1")
    cfg = config()
    cfg.scheduler_config.max_num_seqs = slots
    with pytest.raises(ValueError, match=match):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)


def test_metadata_eligibility_uses_real_layers_and_decode_batch():
    import torch

    from vllm_cdna2.models.mistral5_nano import finalist_model as fm
    from vllm_cdna2.models.mistral5_nano import layout
    from vllm_cdna2.models.mistral5_nano.sparse import Batch

    plan = fm.Plan("c1", 1, fm.WIDE)
    names = {i: f"layer.{i}" for i, kind, _ in layout.layers() if kind != "-"}
    recurrent = NS(
        num_prefills=0,
        num_decodes=1,
        non_spec_state_indices_tensor=torch.tensor([2]),
        spec_state_indices_tensor=None,
        non_spec_query_start_loc=torch.tensor([0, 1]),
        non_spec_token_indx=None,
        has_initial_state=torch.tensor([True]),
    )
    batch = Batch(
        torch.zeros(1, 4, dtype=torch.int32),
        torch.tensor([3]),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([12], dtype=torch.int32),
        16,
    )
    batch.is_prefilling = torch.tensor([False])
    metas = {names[i]: recurrent if kind == "M" else batch for i, kind, _ in layout.layers() if kind != "-"}
    target = NS(names=names)
    context = NS(attn_metadata=metas)
    assert fm.metadata_eligible(target, plan, context)
    batch.is_prefilling.fill_(True)
    assert not fm.metadata_eligible(target, plan, context)
    batch.is_prefilling.fill_(False)
    batch.ends.fill_(1)
    assert not fm.metadata_eligible(target, plan, context)


def test_c1_launches_compile_for_gfx90a():
    from vllm_cdna2.models.mistral5_nano import finalist_model as fm
    from vllm_cdna2.models.mistral5_nano import search_compile

    plan = fm.Plan("c1", 1, fm.WIDE)
    for op in ("score", "mix", "w1", "w2"):
        choice = plan.choice(op)
        resources = search_compile.compile_choice(choice)
        assert resources["objects"] > 0
        assert resources["spills"] == resources["scratch"] == 0


def test_interpreter_sparse_and_expert_parity():
    path = Path(__file__).parents[1] / "helpers" / "nano_finalist.py"
    subprocess.run(
        [sys.executable, str(path)],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=180,
    )


def test_finalist_helpers_are_lazy_in_cpu_environment():
    code = """
import sys
from vllm_cdna2.models.mistral5_nano import finalist_model, run_finalist_model
assert not {'torch', 'triton', 'vllm'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
