"""Exercise the installed vLLM parser, DSpark hooks and safetensors iterator without a device."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import LoadConfig, SpeculativeConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.models.inkling2.configs import Inkling2LoopMMConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors_params_validator

from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import dspark_config
from vllm_cdna2.plugin import METHOD


@pytest.mark.parametrize(
    ("profile", "sampler"),
    [
        ("4k", "greedy"),
        ("4k", "probabilistic"),
        ("shared", "probabilistic"),
        ("chats", "probabilistic"),
        ("image", "greedy"),
        ("image", "probabilistic"),
    ],
)
def test_serve_minimal_json(tmp_path, monkeypatch, profile, sampler):
    import vllm.config

    from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

    root = Path(__file__).resolve().parents[2]
    long = profile in ("shared", "chats")
    if long:
        options = [
            "--config",
            str(root / ("configs/mini-256k.yaml" if profile == "chats" else "configs/mini-shared-256k.yaml")),
        ]
    else:
        options = [
            "--config",
            str(root / ("configs/mini-image-4k.yaml" if profile == "image" else "configs/mini-4k.yaml")),
            "--speculative-config",
            json.dumps(dict(method="dspark", draft_sample_method=sampler)),
        ]
    if profile == "image":
        options.extend(["--mm-processor-cache-gb", "0"])
    args = make_arg_parser(FlexibleArgumentParser()).parse_args([str(tmp_path), *options])
    validate_parsed_serve_args(args)
    assert args.model_tag == str(tmp_path) and args.enable_prefix_caching is long
    if profile == "image":
        assert args.limit_mm_per_prompt == {"image": dict(count=1, width=640, height=640)}
        assert args.tensor_parallel_size == 1 and args.enable_chunked_prefill
        assert args.kv_cache_dtype == "bfloat16" and args.block_size == 32
    else:
        assert args.limit_mm_per_prompt == {"image": 0}
    expected = {"shared": (262928, 4096, 4), "chats": (262928, 4096, 2)}.get(profile, (4096, 512, 4))
    assert (args.max_model_len, args.max_num_batched_tokens, args.max_num_seqs) == expected
    assert args.override_generation_config == dict(temperature=1, top_p=1, top_k=-1)
    assert args.speculative_config["draft_sample_method"] == sampler
    if profile == "chats":
        assert args.scheduler_cls is None and args.async_scheduling and args.enable_chunked_prefill
        assert args.prefix_cache_retention_interval == 0 and args.gpu_memory_utilization == 0.92
        assert args.enable_prompt_tokens_details and not args.enable_extensible_kv_cache
    if profile == "shared":
        from vllm.config import SchedulerConfig

        from vllm_cdna2.models.inkling2_mini.mini_shared import SharedPrefixScheduler

        assert args.async_scheduling and args.prefix_cache_retention_interval == 16384
        assert args.enable_prompt_tokens_details and args.scheduler_cls == joint.SHARED_SCHEDULER
        assert SchedulerConfig.get_scheduler_cls(args) is SharedPrefixScheduler
    hf = Inkling2LoopMMConfig(**models()[MINI]["config"])
    target = NS(
        model=args.model_tag,
        hf_config=hf,
        hf_text_config=hf.text_config,
        hf_overrides={},
        max_model_len=args.max_model_len,
        quantization=METHOD,
        logits_processors=None,
        multimodal_config=MultiModalConfig(
            limit_per_prompt=args.limit_mm_per_prompt, mm_processor_cache_gb=args.mm_processor_cache_gb
        ),
        dtype=torch.bfloat16,
        seed=0,
        tokenizer=args.model_tag,
        tokenizer_mode="inkling",
        trust_remote_code=False,
        allowed_local_media_path="",
        allowed_media_domains=None,
        tokenizer_revision=None,
        enforce_eager=False,
        max_logprobs=20,
        config_format="auto",
    )
    parallel = NS(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
        eplb_config=NS(draft_num_redundant_experts=None),
    )

    # Only stand in for hardware-dependent ModelConfig and topology discovery.
    def draft(**kwargs):
        assert kwargs["quantization"] == METHOD
        cfg = kwargs["hf_overrides"](Inkling2LoopMMConfig(**models()[MINI]["config"]))
        return NS(
            model=kwargs["model"],
            hf_config=cfg,
            hf_text_config=cfg,
            architectures=cfg.architectures,
            quantization=kwargs["quantization"],
            dtype=kwargs["dtype"],
            max_model_len=1048576,
            speculator_config_class="vllm_cdna2.models.inkling2_mini.dspark_config.MiniDSparkConfig",
            use_mla=False,
            verify_with_parallel_config=lambda p: None,
        )

    monkeypatch.setattr(vllm.config, "ModelConfig", draft)
    monkeypatch.setattr(
        SpeculativeConfig, "create_draft_parallel_config", staticmethod(lambda *a, **kw: parallel)
    )
    verified = []
    monkeypatch.setattr(dspark_config, "runtime_draft", verified.append)
    spec = SpeculativeConfig(
        target_model_config=target, target_parallel_config=parallel, **args.speculative_config
    )
    assert verified == [str(tmp_path)] and spec.model == str(tmp_path)
    assert spec.num_speculative_tokens == 7 and spec.attention_backend.name == "TRITON_ATTN"
    assert spec.draft_model_config.quantization is spec.quantization is None and target.quantization == METHOD
    assert type(spec.speculator_config) is dspark_config.MiniDSparkConfig
    assert spec.draft_sample_method == sampler and spec.rejection_sample_method == "standard"
    assert joint.settings(spec) == sampler
    if sampler == "greedy" and profile == "4k":
        assert target.logits_processors is None
        return
    validate = build_custom_logits_processors_params_validator(target.logits_processors)
    temperature = 0 if sampler == "greedy" else 1
    validate(SamplingParams(temperature=temperature, top_p=1, top_k=-1, bad_words=[]))
    with pytest.raises(VLLMValidationError, match="temperature"):
        validate(SamplingParams(temperature=1 - temperature))
    with pytest.raises(VLLMValidationError, match="presence_penalty"):
        validate(SamplingParams(temperature=temperature, presence_penalty=0.5))
    if profile == "image":
        from vllm.multimodal.cache import engine_receiver_cache_from_config, processor_cache_from_config

        model = NS(supports_multimodal_inputs=True, get_multimodal_config=lambda: target.multimodal_config)
        config = NS(model_config=model)
        assert processor_cache_from_config(config) is None
        assert engine_receiver_cache_from_config(config) is None
        target.multimodal_config = MultiModalConfig(limit_per_prompt=args.limit_mm_per_prompt)
        with pytest.raises(ValueError, match="--mm-processor-cache-gb 0"):
            joint.configure_admission(spec)
        for image in (1, dict(count=2, width=640, height=640), dict(count=1, width=640, height=641)):
            target.multimodal_config = MultiModalConfig(limit_per_prompt={"image": image})
            with pytest.raises(ValueError, match="one-image"):
                joint.configure_admission(spec)


def test_snapshot_files_opened(tmp_path, monkeypatch):
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    config = NS(model=str(tmp_path), revision=None)
    for name in (dspark.TARGET_WEIGHT, dspark.WEIGHT):
        save_file({name: torch.zeros(1)}, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {"target": dspark.TARGET_WEIGHT},
            }
        )
    )
    opened = []
    safe_open = weight_utils.safe_open

    def observe(path, *args, **kwargs):
        opened.append(Path(path))
        return safe_open(path, *args, **kwargs)

    monkeypatch.setattr(weight_utils, "safe_open", observe)
    for name in (dspark.TARGET_WEIGHT, dspark.WEIGHT):
        model = NS(allow_patterns_overrides=[name])
        opened.clear()
        assert list(dict(loader.get_all_weights(config, model))) == [name]
        assert opened == [tmp_path / name]


@pytest.mark.parametrize("profile", ["mini-4k", "mini-image-4k"])
def test_mini_target_profile(tmp_path, monkeypatch, profile):
    from vllm_cdna2 import serve
    from vllm_cdna2.models.mistral5_nano.mini_4k import trial

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    settings = dict(trial(tmp_path), mode="decode-graph", target_profile=profile)
    argv = serve.serve_command(settings)
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv[2:])
    validate_parsed_serve_args(args)
    assert args.limit_mm_per_prompt == {
        "image": 0 if profile == "mini-4k" else dict(count=1, width=640, height=640)
    }
    assert (
        args.tensor_parallel_size,
        args.max_model_len,
        args.max_num_batched_tokens,
        args.max_num_seqs,
    ) == (1, 4096, 512, 4)
    assert not args.speculative_config and not args.enable_prefix_caching
    for changes in (
        dict(tp=2),
        dict(tp=True),
        dict(kv_cache_dtype="fp8"),
        dict(method="dspark", mtp="/mtp"),
        dict(num_speculative_tokens=7),
        dict(prefix_cache=True),
    ):
        with pytest.raises(ValueError):
            serve.serve_command(settings | changes)
    with pytest.raises(ValueError):
        serve.serve_command(settings, max_model_len=serve.MINI_256K)


def test_mini_long_image_control(tmp_path):
    from vllm_cdna2.models.inkling2_mini import mini_long

    command = mini_long.image_target_contract(23456, model=str(tmp_path))["command"]
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(command[2:])
    validate_parsed_serve_args(args)
    assert args.middleware == [mini_long.IMAGE_ADMISSION]
    assert args.model_tag == str(tmp_path) and not args.speculative_config
    assert args.limit_mm_per_prompt == {"image": dict(count=1, width=640, height=640)}
    assert args.mm_processor_cache_gb == 0 and args.tensor_parallel_size == 1
    assert args.kv_cache_dtype == "bfloat16" and args.block_size == 32
    assert args.max_model_len == 262928 and args.max_num_seqs == 2
    assert args.max_num_batched_tokens == 4096 and args.long_prefill_token_threshold == 64
    assert args.enable_chunked_prefill and args.async_scheduling and args.async_scheduling_depth == 2
    assert args.scheduler_cls is None and args.gpu_memory_utilization == 0.92
    assert args.enable_prefix_caching and args.prefix_cache_retention_interval == 0
    assert args.enable_prompt_tokens_details and not args.enable_extensible_kv_cache


def test_mini_long_image_admission():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.exception_handling.register import init_exception_handler

    from vllm_cdna2.models.inkling2_mini.image_admission import ImageChatAdmission

    app = FastAPI()
    app.state.args = NS(log_error_stack=False)
    init_exception_handler(app)
    app.add_middleware(ImageChatAdmission)
    history = [42] * 64 + [200005] + [200054] * 256 + [42] * (262144 - 321)
    suffix = [200001] + [42] * 511
    prompt = dict(
        prompt_token_ids=history + suffix,
        mm_placeholders={"image": [NS(offset=64, length=257)]},
        mm_hashes={"image": ["content:fixture"]},
    )
    dispatched = []

    async def render(request):
        return [], [prompt]

    app.state.openai_serving_chat = NS(render_chat_request=render)

    @app.post("/v1/chat/completions")
    async def chat(request: ChatCompletionRequest):
        await app.state.openai_serving_chat.render_chat_request(request)
        dispatched.append(True)
        return {}

    with TestClient(app) as client:

        def post(**params):
            body = dict(messages=[dict(role="user", content="fixture")], **params)
            return client.post("/v1/chat/completions", json=body).status_code

        assert post(max_tokens=256) == 200
        assert post(max_tokens=257) == post(max_completion_tokens=257) == 400
        assert post(max_tokens=256, max_completion_tokens=1) == 400
        assert post() == post(max_tokens=0) == 400
        assert post(max_tokens=1, truncate_prompt_tokens=-1) == 400
        assert post(max_tokens=1, n=2) == 400
        assert client.post("/v1/chat/completions/batch").status_code == 400
        for ids in (history + [42], history + suffix + [42], history + [42] + suffix[:-1]):
            prompt["prompt_token_ids"] = ids
            assert post(max_tokens=1) == 400
        prompt["prompt_token_ids"] = history
        prompt["mm_hashes"]["image"] = ["uuid:fixture"]
        assert post(max_tokens=1) == 400
        prompt["mm_hashes"]["image"] = ["content:fixture"]
        assert post(max_completion_tokens=256) == 200
        assert len(dispatched) == 2
