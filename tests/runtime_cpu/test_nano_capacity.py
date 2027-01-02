"""Drive the pinned scheduler with real Nano cache specs and synthetic completions."""

from types import SimpleNamespace as NS

import pytest

from scripts.nano_capacity import Slot


def cache_inputs(chunk):
    from vllm.config import CacheConfig, SchedulerConfig
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_cdna2.models.mistral5_nano import integration as api

    length = 262144
    cfg = NS(
        cache_config=CacheConfig(enable_prefix_caching=False, mamba_block_size=length),
        model_config=NS(
            max_model_len=length,
            original_max_model_len=length,
            uses_mrope=False,
            multimodal_config=None,
            is_encoder_decoder=False,
            runner_type="generate",
            is_diffusion=False,
            supports_multimodal_inputs=False,
            return_sampling_mask=False,
        ),
        attention_config=NS(hisparse_config=None),
        parallel_config=NS(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_index=0,
        ),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_model_len=length,
            max_num_batched_tokens=chunk,
            max_num_seqs=1,
            enable_chunked_prefill=True,
            async_scheduling=False,
        ),
        observability_config=NS(per_request_spec_decode_metrics=False, kv_cache_metrics=False),
        ec_manager_config=NS(get_encoder_cache_manager_obj=lambda: None),
        aux_output_config=NS(enabled=False),
        is_mm_encoder_only=False,
        profiler_config=NS(profiler=None),
        watermark_config=None,
        num_speculative_tokens=0,
        num_scheduled_spec_tokens=0,
        num_hash_lookahead_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        max_in_flight_tokens=chunk,
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        kv_events_config=None,
        ec_events_config=None,
    )
    cache = cfg.cache_config
    cache.kv_cache_layout = "BLHNC"
    cache.block_size = api.CDNA2NanoForCausalLM.get_packed_hybrid_block_size(cfg, 660, 887808, 16)
    groups = []
    configs = {}
    for group in range(5):
        layers = {}
        for index in range(8):
            layer = api.RecurrentLayer(0) if group else api.SparseLayer(False)
            layers[f"layer.{group}.{index}"] = layer.get_kv_cache_config(cfg)
        configs.update(layers)
        groups.append(KVCacheGroup.from_layers(layers))
    assert [g.page_size_bytes for g in groups] == [7434240] + [7102464] * 4
    return cfg, configs, groups


@pytest.mark.parametrize("chunk", [512, 256])
def test_planner_block_override(chunk):
    from vllm.v1.core.kv_cache_planning import get_kv_cache_configs

    cfg, layers, groups = cache_inputs(chunk)
    # Give the planner ample memory so only the explicit cap limits admission.
    available = [5 * 2**30]
    cfg.cache_config.num_gpu_blocks_override = 191
    with pytest.raises(ValueError, match="larger than the available KV cache memory"):
        get_kv_cache_configs(cfg, [layers], available, groups)

    cfg.cache_config.num_gpu_blocks_override = 192
    (spec,) = get_kv_cache_configs(cfg, [layers], available, groups)
    assert spec.num_blocks == 192
    # Five views alias the same block-outer allocation, including block zero.
    views = spec.kv_cache_tensors
    assert len(views) == 5
    assert {name for view in views for name in view.layers} == set(layers)
    for view in views:
        assert len(view.layers) == 8 and view.offset == 0
        assert view.block_stride == 7434240
        assert view.size == 192 * view.block_stride


def scheduler(chunk, blocks):
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import KVCacheConfig

    # Bypass startup admission to exercise a scheduler with one block missing.
    cfg, _, groups = cache_inputs(chunk)
    cfg.cache_config.num_gpu_blocks = blocks
    spec = KVCacheConfig(blocks, [], groups)
    return Scheduler(
        cfg, spec, NS(accept_tokens=lambda *args, **kwargs: True), *resolve_kv_cache_block_sizes(spec, cfg)
    )


def request(rid, token, length=262016):
    from vllm import SamplingParams
    from vllm.v1.request import Request

    return Request(rid, [token] * length, SamplingParams(max_tokens=128, ignore_eos=True), None)


@pytest.mark.parametrize("chunk", [512, 256])
def test_one_block_short(chunk):
    from vllm.v1.request import RequestStatus

    engine = scheduler(chunk, 191)
    slot = Slot(engine)
    req = request("oversize", 3)
    engine.add_request(req)
    assert not engine.schedule().num_scheduled_tokens
    assert req.num_computed_tokens == 0
    engine.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    slot.release()
    small = request("small", 4, 512)
    engine.add_request(small)
    slot.step(engine.schedule(), small.request_id)
    engine.finish_requests(small.request_id, RequestStatus.FINISHED_ABORTED)
    slot.release()


@pytest.mark.parametrize("chunk", [512, 256])
def test_abort_and_queued_refill(chunk):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    engine = scheduler(chunk, 192)
    slot = Slot(engine)
    requests = [request(rid, token) for token, rid in enumerate(("prefill", "decode", "refill"), 3)]
    for req in requests:
        engine.add_request(req)
    chunks = (262016 + chunk - 1) // chunk
    for req, steps in zip(requests, (chunks - 1, chunks + 3, chunks + 127), strict=True):
        rid = req.request_id
        for i in range(steps):
            output = engine.schedule()
            slot.step(output, rid)
            assert slot.end == min((i + 1) * chunk, 262016) + max(0, i + 1 - chunks)
            tokens = [7] if i >= chunks - 1 else []
            engine.update_from_output(output, ModelRunnerOutput([rid], [tokens]))
        if req is requests[-1]:
            assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
            assert list(req.output_token_ids) == [7] * 128
        else:
            assert req.num_output_tokens == (0 if req is requests[0] else 4)
            engine.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
            assert req.status == RequestStatus.FINISHED_ABORTED
        slot.release()
    assert not engine.requests


def test_block_override_disables_extensible_cache(monkeypatch):
    """The capped pressure worker uses a different allocator from the uncapped control."""
    from vllm import platforms
    from vllm.config import CacheConfig, VllmConfig

    monkeypatch.setattr(platforms, "current_platform", NS(is_cuda_alike=lambda: True, is_rocm=lambda: True))

    def resolve(blocks, requested=None):
        cache = CacheConfig(num_gpu_blocks_override=blocks, enable_extensible_kv_cache=requested)
        cfg = NS(cache_config=cache, kv_transfer_config=None, parallel_config=NS(enable_elastic_ep=False))
        VllmConfig._resolve_extensible_kv_cache(cfg)
        return cache.enable_extensible_kv_cache

    assert resolve(None) is True
    assert resolve(192) is False
    with pytest.raises(ValueError, match="num_gpu_blocks_override"):
        resolve(192, True)


def test_capped_rocm_storage_is_page_aligned(monkeypatch):
    """Check backing bytes without allocating the pressure fixture on a device."""
    import torch
    from vllm.v1.worker import utils

    from scripts.nano_cache_budget import plan

    monkeypatch.setattr(utils, "current_platform", NS(is_rocm=lambda: True))
    raw = plan([262144])["pool_bytes"]
    assert raw == 1427374080
    for requested, size in ((raw, raw), (raw + 1, raw + 4096)):
        buf = utils._allocate_kv_cache_buffer(requested, torch.device("meta"))
        assert buf.dtype == torch.int8
        assert buf.untyped_storage().nbytes() == size
