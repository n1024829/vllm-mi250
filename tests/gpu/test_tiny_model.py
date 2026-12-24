# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end smoke test of a tiny random-weight Inkling2 model (TP=1)."""

import json

import pytest
import torch
from vllm import LLM, SamplingParams
from vllm.platforms import current_platform

if not (
    current_platform.is_device_capability_family(100)
    or (
        current_platform.is_rocm()
        and (current_platform.is_device_capability(90) or current_platform.is_device_capability(95))
    )
):
    pytest.skip("Inkling2 requires Blackwell, gfx90a or gfx950", allow_module_level=True)

_gfx90a = current_platform.is_rocm() and current_platform.is_device_capability(90)

NUM_LAYERS = 2
TINY_CONFIG = {
    "architectures": ["Inkling2ForConditionalGeneration"],
    "model_type": "inkling2",
    "eos_token_id": 1,
    "text_config": {
        "torch_dtype": "bfloat16",
        "hidden_size": 512,
        "num_hidden_layers": NUM_LAYERS,
        "local_layer_ids": [0],
        "sliding_window_size": 128,
        "vocab_size": 1024,
        "unpadded_vocab_size": 1000,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "n_routed_experts": 16,
        "num_experts_per_tok": 8,
        "intermediate_size": 256,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
    },
    "mtp_config": {
        "hidden_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "max_position_embeddings": 4096,
        "local_layer_ids": [0],
        "sliding_window_size": 128,
        "block_size": 8,
        "markov_rank": 32,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [1, 2],
    },
}


def _mxfp8_quant_config(num_layers: int) -> dict:
    return {
        "quant_method": "inkling2",
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "mxfp8",
                    "output_dtype": "float8_e4m3fn",
                    "required_activation_quantization": {
                        "block_size": 32,
                        "format": "mxfp8_e4m3",
                        "rounding": "nearest",
                        "scale_dtype": "ue8m0",
                    },
                    "weight_block_shape": [32, 32],
                    "weight_transform": "mxfp8_nearest",
                    "tensors": [
                        f"model.llm.layers.{layer}.mlp.experts.{name}"
                        for layer in range(num_layers)
                        for name in ("w13_weight", "w2_weight")
                    ],
                }
            ]
        },
    }


TINY_LOOP_CONFIG = {
    **TINY_CONFIG,
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "text_config": {
        **TINY_CONFIG["text_config"],
        "num_key_value_heads": 8,
        "num_hidden_layers": 4,
        "local_layer_ids": [0, 1, 3],
        "n_layers_per_attn_res_block": 1,
        "loop_config": {
            "core_start": 1,
            "core_end": 3,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": True,
        },
    },
    "mtp_config": {
        **TINY_CONFIG["mtp_config"],
        "num_key_value_heads": 8,
        "target_layer_ids": [3, 8],
    },
}


def _write_loop_model(path, config: dict | None = None) -> str:
    config = TINY_LOOP_CONFIG if config is None else config
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    if current_platform.is_rocm():
        (path / "hf_quant_config.json").write_text(
            json.dumps(_mxfp8_quant_config(config["text_config"]["num_hidden_layers"]))
        )
    return str(path)


def _tiny_loop_llm(tmp_path, config: dict | None = None, **kwargs) -> LLM:
    options = {"enforce_eager": True, "max_num_seqs": 4, **kwargs}
    return LLM(
        model=_write_loop_model(tmp_path, config),
        model_impl="vllm",
        quantization="cdna2_inkling2",
        dtype="bfloat16",
        load_format="dummy",
        skip_tokenizer_init=True,
        tokenizer_mode="hf",
        gpu_memory_utilization=0.035,
        max_num_batched_tokens=256,
        max_model_len=2048,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0},
        # The gfx90a stack hangs in the extensible-KV VMM probe during
        # _initialise_kv_caches; keep it off, as in every other engine this
        # tree gates (2026-12-02-t2-moe-gate-and-extensible-kv.md). The T2
        # tiny-loop gate and the T3 tiny-tp gate both build through this
        # helper, so the disable covers both tiers.
        enable_extensible_kv_cache=False,
        **options,
    )


def test_nonloop_mixed_prefill_graph_matches_eager(tmp_path):
    prompts = [[7, 8, 9], [5, 5, 5], list(range(2, 702))]
    params = SamplingParams(
        max_tokens=24, temperature=0, ignore_eos=True, detokenize=False, prompt_logprobs=0
    )

    def run(eager):
        llm = _tiny_loop_llm(
            tmp_path,
            TINY_CONFIG,
            enforce_eager=eager,
            max_num_seqs=16,
            seed=7,
            compilation_config={"cudagraph_capture_sizes": [8, 16, 256]},
        )
        responses = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        scores = []
        for prompt, response in zip(prompts, responses, strict=True):
            tokens = response.outputs[0].token_ids
            assert len(tokens) == 24 and all(0 <= token < 1000 for token in tokens)
            scores.append(
                torch.tensor(
                    [
                        row[token].logprob
                        for row, token in zip(response.prompt_logprobs[1:], prompt[1:], strict=True)
                    ]
                )
            )
        return scores

    graph = run(False)
    for actual, expected in zip(graph, run(True), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-2)


@pytest.fixture
def _in_process_engine_core(monkeypatch):
    """Run the engine core in-process for tests that ship callables.

    LLM.apply_model sends the callable to the engine core; with the V1
    multiprocessing default it must cross the EngineCore IPC, and the
    codec refuses functions (vllm/v1/serial_utils.py enc_hook raises
    "Object of type <class 'function'> is not serializable") unless
    pickle fallback is enabled. This tree keeps
    VLLM_ALLOW_INSECURE_SERIALIZATION off (the tp-matrix module pins it
    to 0; validate_local.py documents the same boundary for its named
    RPCs), so these tests run the engine core in-process instead:
    apply_model is then a direct call with no serialization. Same mode
    the R20 probe already ran on gfx90a
    (2026-12-03-r20-dflash2-probe.md); see
    2026-12-05-apply-model-ipc-boundary.md.
    """
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def _guard_local_attention_tau(model) -> None:
    def check_tau(_module, args, kwargs):
        tau = args[4] if len(args) > 4 else kwargs.get("tau")
        assert tau is None

    for layer in model.model.layers:
        if layer.is_local:
            layer.attn.register_forward_pre_hook(check_tau, with_kwargs=True)


@pytest.mark.skipif(not _gfx90a, reason="Inkling 2 Mini requires gfx90a")
def test_tiny_looped_local_layers_ignore_log_scaling(tmp_path, _in_process_engine_core):
    """Local q/k/v streams must not receive full-attention log scaling."""
    config = {
        **TINY_LOOP_CONFIG,
        "text_config": {
            **TINY_LOOP_CONFIG["text_config"],
            "log_scaling_n_floor": 8,
            "log_scaling_alpha": 1.0,
        },
    }
    llm = _tiny_loop_llm(tmp_path, config=config)
    llm.apply_model(_guard_local_attention_tau)
    output = llm.generate(
        [{"prompt_token_ids": list(range(2, 66))}],
        SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False),
        use_tqdm=False,
    )[0].outputs[0]
    assert len(output.token_ids) == 1


@pytest.mark.skipif(not _gfx90a, reason="Inkling 2 Mini requires gfx90a")
def test_tiny_looped_model_decode_matches_prefill(tmp_path):
    """Each pass owns its KV and conv state; decode matches one full prefill."""
    llm = _tiny_loop_llm(tmp_path)
    prompt = list(range(2, 202))
    decoded = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(max_tokens=16, temperature=0, logprobs=0, ignore_eos=True, detokenize=False),
    )[0].outputs[0]
    full = llm.generate(
        [{"prompt_token_ids": prompt + list(decoded.token_ids)}],
        SamplingParams(max_tokens=1, prompt_logprobs=0, ignore_eos=True, detokenize=False),
    )[0]
    assert full.prompt_logprobs is not None and decoded.logprobs is not None
    for step, token in enumerate(decoded.token_ids):
        step_logprob = decoded.logprobs[step][token].logprob
        prefill = full.prompt_logprobs[len(prompt) + step]
        assert prefill is not None and token in prefill
        assert prefill[token].rank == 1
        assert abs(prefill[token].logprob - step_logprob) < 2e-2


@pytest.mark.skipif(not _gfx90a, reason="Inkling 2 Mini requires gfx90a")
def test_tiny_looped_model_batch_isolation(tmp_path):
    """Mixed-length requests keep independent per-pass KV and conv states."""
    llm = _tiny_loop_llm(tmp_path)
    prompts = [
        {"prompt_token_ids": [151 + i, 181 + i] * size + [200 + i]}
        for i, size in enumerate((32, 510, 513, 630))
    ]
    sampling = SamplingParams(temperature=0, max_tokens=1, logprobs=8)
    single = [llm.generate([p], sampling, use_tqdm=False)[0] for p in prompts]
    batch = llm.generate(prompts, sampling, use_tqdm=False)
    for ref, res in zip(single, batch, strict=True):
        ref_probs, res_probs = ref.outputs[0].logprobs, res.outputs[0].logprobs
        assert ref_probs is not None and res_probs is not None
        token = ref.outputs[0].token_ids[0]
        assert token in res_probs[0]
        assert res_probs[0][token].logprob == pytest.approx(ref_probs[0][token].logprob, abs=0.10)


@pytest.mark.skipif(not _gfx90a, reason="Inkling 2 Mini requires gfx90a")
def test_tiny_looped_model_owns_every_pass_cache(tmp_path, _in_process_engine_core):
    """The 4-layer/3-pass fixture has 8 KV and 8 conv-state caches."""
    llm = _tiny_loop_llm(tmp_path)

    def inspect(model):
        layers = model.model.layers
        assert model.logits_processor.head_dtype == torch.float32
        kv = sum(1 + len(layer.attn.pass_caches) for layer in layers)
        conv = sum(len(layer.conv_states) for layer in layers)
        prefixes = [state.prefix for layer in layers for state in layer.conv_states]
        return kv, conv, prefixes

    kv, conv, prefixes = llm.apply_model(inspect)[0]
    assert kv == conv == 8
    assert len(prefixes) == len(set(prefixes)) == 8
    assert sum(prefix.endswith(".pass1") for prefix in prefixes) == 2
    assert sum(prefix.endswith(".pass2") for prefix in prefixes) == 2


@pytest.mark.skipif(not _gfx90a, reason="Inkling 2 Mini requires gfx90a")
def test_tiny_looped_model_selected_tp_generates(tmp_path, pytestconfig):
    """Run the loop on the requested number of visible dies."""
    llm = _tiny_loop_llm(
        tmp_path,
        tensor_parallel_size=pytestconfig.getoption("--tp"),
        distributed_executor_backend="mp",
        disable_custom_all_reduce=True,
    )
    if pytestconfig.getoption("--tp") == 2:

        def probe(_model):
            from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
            from vllm.distributed.parallel_state import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            rank = get_tensor_model_parallel_rank()
            value = torch.tensor([rank + 1.0], device="cuda")
            total = tensor_model_parallel_all_reduce(value).item()
            return rank, get_tensor_model_parallel_world_size(), torch.cuda.current_device(), total

        assert sorted(llm.apply_model(probe)) == [(0, 2, 0, 3.0), (1, 2, 1, 3.0)]

    out = llm.generate(
        [{"prompt_token_ids": list(range(2, 130))}],
        SamplingParams(max_tokens=8, temperature=0, ignore_eos=True, detokenize=False),
        use_tqdm=False,
    )[0]
    assert len(out.outputs[0].token_ids) == 8
    assert all(0 <= token < 1000 for token in out.outputs[0].token_ids)


pytestmark = pytest.mark.architecture
