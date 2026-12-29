"""CPU contract tests for the Mini hybrid conv/attention and DSpark layout."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.helpers import mini_mooncake as helper
from vllm_cdna2 import mooncake as contract


def mini(depth=7, **kwargs):
    return helper.layout_config(depth=depth, **kwargs)


def test_mini_target_only_4k_layout_matches_vllm_groups():
    c = mini(0, max_model_len=4096)
    assert c.family == "mini"
    assert c.architecture == contract.MINI_TARGET
    assert c.version == contract.CONTRACT_VERSION
    assert c.depth == 0
    assert c.block_size == contract.MINI_SCHEDULER_BLOCK_SIZE == 32
    assert c.hash_block_size == contract.MINI_HASH_BLOCK_SIZE == 8
    assert c.cache_hit_alignment_tokens == contract.MINI_CACHE_HIT_ALIGNMENT == 32
    assert c.hash_lookahead_tokens == 0
    assert c.kv_cache_layout == "LBNHC"
    assert len(c.groups) == 12
    assert [group.kind for group in c.groups] == ["conv"] * 6 + ["attention"] * 6
    assert [group.manager for group in c.groups] == (["SlidingWindowManager"] * 11 + ["FullAttentionManager"])
    for group in c.groups[:6]:
        assert group.role == "target" and group.kind == "conv"
        assert group.block_size == 8
        assert len(group.layers) == len(group.states) == 8
        assert group.page_bytes == 8 * contract.MINI_PAGE_BYTES
        assert group.options == contract.MINI_CONV_MANAGER_OPTIONS
        assert all(
            state.kind == "conv" and state.role == "target" and state.page_bytes == contract.MINI_PAGE_BYTES
            for state in group.states
        )
    for group in c.groups[6:11]:
        assert group.role == "target" and group.kind == "attention"
        assert group.block_size == 32
        assert group.manager == "SlidingWindowManager"
        assert group.options == contract.MINI_LOCAL_MANAGER_OPTIONS
        assert len(group.layers) == 8
        assert group.page_bytes == 8 * contract.MINI_PAGE_BYTES
    full = c.groups[-1]
    assert full.role == "target" and full.kind == "attention"
    assert full.manager == "FullAttentionManager"
    assert full.options == ()
    assert len(full.layers) == 8
    assert full.layers == (
        "model.layers.5.attn",
        "model.layers.11.attn.pass1",
        "model.layers.11.attn.pass2",
        "model.layers.11.attn",
        "model.layers.17.attn.pass1",
        "model.layers.17.attn.pass2",
        "model.layers.17.attn",
        "model.layers.23.attn",
    )
    assert len(c.states) == 96
    layers = [state.layer for state in c.states]
    assert len(set(layers)) == 96
    assert sum(".conv_state" in layer for layer in layers) == 48
    assert sum(layer.endswith(".self_attn.attn") for layer in layers) == 0
    assert c.max_model_len == 4096


@pytest.mark.parametrize("max_model_len", [4096, 262928])
def test_mini_dspark_layout_has_separate_draft_state_and_groups(max_model_len):
    c = mini(7, max_model_len=max_model_len)
    assert c.depth == 7
    assert c.max_model_len == max_model_len
    assert c.hash_lookahead_tokens == 0
    assert len(c.groups) == 13
    assert len(c.states) == 99
    conv_layers = {state.layer for group in c.groups[:6] for state in group.states}
    local_layers = {state.layer for group in c.groups[6:11] for state in group.states}
    assert len(conv_layers) == 48 and len(local_layers) == 40
    mixed = c.groups[11]
    assert mixed.role == "mixed" and mixed.kind == "attention"
    assert mixed.manager == "FullAttentionManager"
    assert mixed.page_bytes == 9 * contract.MINI_PAGE_BYTES
    assert len(mixed.layers) == len(mixed.states) == 9
    target_states = [state for state in mixed.states if state.role == "target"]
    draft_states = [state for state in mixed.states if state.role == "draft"]
    assert len(target_states) == 8 and len(draft_states) == 1
    draft_full = draft_states[0]
    assert draft_full.layer == contract.MINI_DRAFT_LAYER_NAMES[1]
    assert draft_full.kind == "attention"
    assert draft_full.page_bytes == contract.MINI_PAGE_BYTES
    assert draft_full.signature != target_states[0].signature
    assert draft_full.signature == next(
        state.signature for state in c.groups[12].states if state.layer == contract.MINI_DRAFT_LAYER_NAMES[0]
    )
    draft_group = c.groups[12]
    assert draft_group.role == "draft" and draft_group.kind == "attention"
    assert draft_group.manager == "DFlashSlidingWindowManager"
    assert draft_group.block_size == 32
    assert draft_group.layers == (
        contract.MINI_DRAFT_LAYER_NAMES[0],
        contract.MINI_DRAFT_LAYER_NAMES[2],
    )
    assert draft_group.page_bytes == 2 * contract.MINI_PAGE_BYTES
    assert draft_group.options == contract.MINI_DFLASH_MANAGER_OPTIONS
    assert all(state.role == "draft" for state in draft_group.states)
    assert all(group.prefix_cacheable for group in c.groups)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"depth": 1}, "depth"),
        ({"depth": 8}, "depth"),
        ({"depth": True}, "depth"),
        ({"depth": 0, "max_model_len": 262928}, "target-only"),
        ({"depth": 0, "max_model_len": 8192}, "4K"),
        ({"depth": 7, "max_model_len": 8192}, "4K"),
        ({"depth": 7, "tp_size": 2}, "TP1"),
        ({"depth": 7, "block_size": 64}, "block_size=32"),
        ({"depth": 7, "hash_algo": "xxhash"}, "reproducible hash"),
        ({"depth": 7, "build_identity": ""}, "build identity"),
        ({"depth": 7, "model_name": "bad name"}, "model name"),
    ],
)
def test_mini_layout_rejects_unsupported_profiles(kwargs, error):
    params = dict(depth=7, model_name=helper.MODEL, build_identity="build")
    params.update(kwargs)
    with pytest.raises(contract.MooncakeContractError, match=error):
        contract.mini_contract(**params)


def test_mini_layout_validation_rejects_every_mutation():
    c = mini(7, max_model_len=262928)
    contract.validate_layout(c, list(c.groups))
    with pytest.raises(contract.MooncakeContractError, match="group count"):
        contract.validate_layout(c, c.groups[:-1])
    mutations = [
        (0, replace(c.groups[0], block_size=32), "block size"),
        (0, replace(c.groups[0], page_bytes=1), "page bytes"),
        (0, replace(c.groups[0], manager="FullAttentionManager"), "manager"),
        (0, replace(c.groups[0], prefix_cacheable=False), "prefix-cacheable"),
        (0, replace(c.groups[0], layers=tuple(reversed(c.groups[0].layers))), "layer order"),
        (0, replace(c.groups[0], options=(("sliding_window", 8),)), "manager options"),
        (0, replace(c.groups[0], kind="attention"), "role/kind"),
        (11, replace(c.groups[11], role="target"), "role/kind"),
        (12, replace(c.groups[12], role="target"), "role/kind"),
    ]
    for index, mutated, message in mutations:
        changed = list(c.groups)
        changed[index] = mutated
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_layout(c, changed)
    mixed = c.groups[11]
    # Draft state cannot vanish, move or share the target signature.
    no_draft = replace(
        mixed,
        role="target",
        page_bytes=8 * contract.MINI_PAGE_BYTES,
        layers=mixed.layers[:-1],
        states=mixed.states[:-1],
    )
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_layout(c, [*c.groups[:11], no_draft, c.groups[12]])
    moved = replace(
        mixed,
        layers=(mixed.layers[-1], *mixed.layers[:-1]),
        states=(mixed.states[-1], *mixed.states[:-1]),
    )
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_layout(c, [*c.groups[:11], moved, c.groups[12]])
    bad_signature = replace(mixed.states[-1], signature=mixed.states[0].signature)
    changed = [*c.groups[:11], replace(mixed, states=(*mixed.states[:-1], bad_signature)), c.groups[12]]
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_layout(c, changed)
    bad_page = replace(mixed.states[-1], page_bytes=1)
    changed = [*c.groups[:11], replace(mixed, states=(*mixed.states[:-1], bad_page)), c.groups[12]]
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_layout(c, changed)
    # Splitting the mixed full group apart is not the pinned vLLM partition.
    target_only = replace(
        mixed,
        role="target",
        layers=mixed.layers[:-1],
        states=mixed.states[:-1],
        page_bytes=8 * contract.MINI_PAGE_BYTES,
    )
    split_draft = contract.GroupSpec(
        role="draft",
        kind="attention",
        layers=(contract.MINI_DRAFT_LAYER_NAMES[1],),
        block_size=32,
        page_bytes=contract.MINI_PAGE_BYTES,
        manager="FullAttentionManager",
        prefix_cacheable=True,
        states=(mixed.states[-1],),
    )
    with pytest.raises(contract.MooncakeContractError, match="group count"):
        contract.validate_layout(c, [*c.groups[:11], target_only, split_draft, c.groups[12]])


def test_options_and_profile_are_bound_into_the_fingerprint():
    base = mini(7, max_model_len=262928)
    other_options = contract.LayoutContract(
        family=base.family,
        architecture=base.architecture,
        version=base.version,
        model_name=base.model_name,
        model_identity=base.model_identity,
        build_identity=base.build_identity,
        tp_size=base.tp_size,
        depth=base.depth,
        block_size=base.block_size,
        hash_block_size=base.hash_block_size,
        hash_algo=base.hash_algo,
        hash_lookahead_tokens=base.hash_lookahead_tokens,
        groups=(
            *base.groups[:-1],
            replace(
                base.groups[-1],
                options=(("sliding_window", 1024), ("max_in_flight_steps", 1)),
            ),
        ),
        kv_cache_layout=base.kv_cache_layout,
        cache_hit_alignment_tokens=base.cache_hit_alignment_tokens,
        max_model_len=base.max_model_len,
    )
    assert other_options.fingerprint != base.fingerprint
    four_k = mini(7, max_model_len=4096)
    target = mini(0, max_model_len=4096)
    assert len({base.fingerprint, four_k.fingerprint, target.fingerprint}) == 3
    assert contract.effective_namespace(base, "tenant-a") != contract.effective_namespace(four_k, "tenant-a")
    assert contract.effective_namespace(base, "tenant-a") != contract.effective_namespace(target, "tenant-a")


def test_nano_fingerprint_is_unchanged_by_mini_extension():
    c = contract.nano_contract(
        depth=1,
        model_name="NanoChonk-Nano-95B-A7B-Preview",
        model_identity="rev-1",
        build_identity="b",
    )
    assert c.fingerprint == "388fa46e4943991c900071f32119b12919dc6f4a04ec494797d84d66d01ec237"
    assert contract.effective_namespace(c, "tenant-a") == (
        "cdna2.nano.v1.388fa46e4943991c900071f32119b129.tenant-a"
    )


def test_mini_block_hashes_are_reproducible_and_tamper_evident():
    c0 = mini(0, max_model_len=4096)
    c7 = mini(7, max_model_len=262928)
    tokens = tuple(range(17))
    h0 = contract.block_hash_chain(c0.hash_algo, tokens, c0.hash_block_size)
    h7 = contract.block_hash_chain(c7.hash_algo, tokens, c7.hash_block_size)
    assert len(h0) == len(h7) == 2
    assert h0 == h7  # Mini DSpark has no hash lookahead; layout namespaces separate drafts.
    assert contract.validate_request_hashes(c0, tokens, list(h0)) == h0
    assert contract.validate_request_hashes(c7, tokens, list(h7)) == h7
    code = (
        "from vllm_cdna2 import mooncake as m;"
        "print(m.block_hash_chain('sha256_cbor', tuple(range(64)), 8)[0].hex())"
    )
    root = Path(__file__).resolve().parents[2] / "src"
    env = {**os.environ, "PYTHONPATH": str(root)}
    outputs = {
        subprocess.check_output(
            [sys.executable, "-c", code], env={**env, "PYTHONHASHSEED": seed}, text=True
        ).strip()
        for seed in ("1", "2", "random")
    }
    assert outputs == {contract.block_hash_chain("sha256_cbor", tuple(range(64)), 8)[0].hex()}
    for corrupt in (
        [h0[0][:-1] + bytes([h0[0][-1] ^ 1]), h0[1]],
        h0[:1],
        [*h0, bytes(32)],
        [1, 2],
        [h0[0], b"short"],
    ):
        with pytest.raises(contract.MooncakeContractError):
            contract.validate_request_hashes(c0, tokens, corrupt)
    with pytest.raises(contract.MooncakeContractError, match="mismatch"):
        contract.validate_request_hashes(c0, (999, *tokens[1:]), list(h0))
    with pytest.raises(contract.MooncakeContractError):
        contract.block_hash_chain(c0.hash_algo, (-1, *tokens[1:]), 8)
    # Both pinned reproducible algorithms are accepted; xxhash fails closed.
    for algo in ("sha256_cbor", "sha256"):
        chain = contract.block_hash_chain(algo, tokens, 8)
        assert len(chain) == 2 and all(len(item) == 32 for item in chain)
    with pytest.raises(contract.MooncakeContractError):
        contract.block_hash_chain("xxhash", tokens, 8)


def test_mini_namespace_and_state_key_isolation():
    c4 = mini(0, max_model_len=4096)
    c7 = mini(7, max_model_len=4096)
    c256 = mini(7, max_model_len=262928)
    ns = contract.effective_namespace(c7, "tenant-a")
    assert contract.effective_namespace(mini(7, max_model_len=4096), "tenant-a") == ns
    variations = [
        mini(7, max_model_len=4096, user_build="build-b"),
        mini(7, max_model_len=4096, hash_algo="sha256"),
        mini(7, max_model_len=4096, model_name="other"),
        c4,
        c256,
    ]
    for other in variations:
        assert contract.effective_namespace(other, "tenant-a") != ns
    assert contract.effective_namespace(c7, "tenant-b") != ns
    assert "@" not in ns and len(ns) <= 160
    for bad in ("", "auto", "AUTO", "bad namespace", "a@b", "a" * 65, None, 1, "a."):
        with pytest.raises(contract.MooncakeContractError):
            contract.validate_namespace(bad)

    chunk = bytes(range(32))
    conv = c7.groups[0].layers[0]
    local = c7.groups[6].layers[0]
    full = c7.groups[11].layers[0]
    draft_local = contract.MINI_DRAFT_LAYER_NAMES[0]
    draft_full = contract.MINI_DRAFT_LAYER_NAMES[1]
    keys = {
        name: contract.state_key(c7, "tenant-a", layer=name, chunk_hash=chunk)
        for name in (conv, local, full, draft_local, draft_full)
    }
    assert contract.group_index(c7, layer=conv) == 0
    assert contract.group_index(c7, layer=local) == 6
    assert contract.group_index(c7, layer=full) == 11
    assert contract.group_index(c7, layer=draft_local) == 12
    assert contract.group_index(c7, layer=draft_full) == 11
    assert "group:0@" in keys[conv] and "group:6@" in keys[local]
    assert "group:11@" in keys[full] and "group:12@" in keys[draft_local]
    assert keys[draft_full] == keys[full]
    assert keys[draft_local] != keys[local]
    assert keys[draft_local] != keys[full]
    assert contract.state_key(c7, "tenant-b", layer=conv, chunk_hash=chunk) != keys[conv]
    assert contract.state_key(c7, "tenant-a", layer=conv, chunk_hash=bytes(32)) != keys[conv]
    assert contract.state_key(c4, "tenant-a", layer=conv, chunk_hash=chunk) != keys[conv]
    assert contract.state_key(c256, "tenant-a", layer=conv, chunk_hash=chunk) != keys[conv]
    with pytest.raises(contract.MooncakeContractError):
        contract.state_key(c4, "tenant-a", layer=draft_local, chunk_hash=chunk)
    with pytest.raises(contract.MooncakeContractError):
        contract.state_key(c7, "tenant-a", layer="model.layers.999.attn", chunk_hash=chunk)
    with pytest.raises(contract.MooncakeContractError):
        contract.state_key(c7, "tenant-a", layer=conv, chunk_hash=b"short")
    # Every laid-out layer maps to exactly one contracted group.
    for group in c7.groups:
        for layer in group.layers:
            assert isinstance(contract.state_key(c7, "tenant-a", layer=layer, chunk_hash=chunk), str)
    # Draft/target state signatures differ even in the shared mixed group.
    mixed = c7.groups[11]
    assert mixed.states[-1].role == "draft"
    assert mixed.states[-1].signature not in {state.signature for state in mixed.states[:-1]}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(depth=0, max_model_len=4096),
        dict(depth=7, max_model_len=4096),
        dict(depth=7, max_model_len=262928, max_seqs=4),
        dict(depth=7, max_model_len=262928, max_seqs=2),
    ],
)
def test_mini_model_config_admission_accepts_official_profiles(kwargs):
    max_seqs = kwargs.pop("max_seqs", None)
    config = helper.mini_config(**kwargs)
    if max_seqs is not None:
        config.scheduler_config.max_num_seqs = max_seqs
        if max_seqs == 4:
            config.scheduler_config.scheduler_cls = (
                "vllm_cdna2.models.inkling2_mini.mini_shared.SharedPrefixScheduler"
            )
            config.cache_config.prefix_cache_retention_interval = 16384
        else:
            config.scheduler_config.scheduler_cls = None
            config.cache_config.prefix_cache_retention_interval = 0
            config.scheduler_config.long_prefill_token_threshold = 64
            config.scheduler_config.long_prefill_token_threshold_adaptive = False
    settings = contract.validate_mini_model_config(config)
    assert settings.namespace == "tenant-a"


def test_mini_post_resolution_hybrid_block_size_admission():
    # EngineCore rewrites cache_config.block_size to the minimum participating
    # hybrid group size (8 for Mini convolution groups) while the scheduler
    # block size remains the 32-token contracted layout base.
    config = helper.mini_config(depth=7, max_model_len=4096)
    config.cache_config.block_size = contract.MINI_CONV_BLOCK_SIZE
    with pytest.raises(contract.MooncakeContractError, match="block_size=32"):
        contract.validate_mini_model_config(config)
    settings = contract.validate_mini_model_config(
        config, scheduler_block_size=contract.MINI_SCHEDULER_BLOCK_SIZE
    )
    assert settings.namespace == "tenant-a"
    for bad_cache in (0, 1, 16, 64, None):
        mutated = helper.mini_config(depth=7, max_model_len=4096)
        mutated.cache_config.block_size = bad_cache
        with pytest.raises(contract.MooncakeContractError, match="block_size=32"):
            contract.validate_mini_model_config(
                mutated, scheduler_block_size=contract.MINI_SCHEDULER_BLOCK_SIZE
            )
    for bad_scheduler in (0, 8, 16, 64, None, True):
        mutated = helper.mini_config(depth=7, max_model_len=4096)
        mutated.cache_config.block_size = contract.MINI_CONV_BLOCK_SIZE
        with pytest.raises(contract.MooncakeContractError, match="block_size=32"):
            contract.validate_mini_model_config(mutated, scheduler_block_size=bad_scheduler)
    # Pre-resolution validation also stays strict on the resolved pair.
    resolved = helper.mini_config(depth=7, max_model_len=4096)
    resolved.cache_config.block_size = contract.MINI_CONV_BLOCK_SIZE
    with pytest.raises(contract.MooncakeContractError, match="block_size=32"):
        contract.validate_mini_model_config(resolved)


def test_mini_model_config_rejects_unsupported_geometry_and_profiles():
    base = helper.mini_config(depth=7, max_model_len=262928)

    def mutated(**changes):
        return helper.mini_config(depth=7, max_model_len=262928, **changes)

    cases = [
        (lambda c: setattr(c.kv_transfer_config, "kv_connector", "MooncakeStoreConnector"), "kv_connector"),
        (lambda c: setattr(c, "kv_transfer_config", None), "kv_transfer_config"),
        (lambda c: c.kv_transfer_config.kv_connector_extra_config.clear(), "namespace is required"),
        (lambda c: setattr(c.model_config, "dtype", "torch.float16"), "BF16"),
        (lambda c: setattr(c.cache_config, "cache_dtype", "fp8"), "BF16 KV"),
        (lambda c: setattr(c.cache_config, "block_size", 64), "block_size=32"),
        (lambda c: setattr(c.cache_config, "prefix_caching_hash_algo", "xxhash"), "hash"),
        (lambda c: setattr(c.cache_config, "kv_cache_dtype_skip_layers", [0]), "precision overrides"),
        (lambda c: setattr(c.cache_config, "prefix_match_unit", 8), "prefix_match_unit"),
        (lambda c: setattr(c.cache_config, "use_replayssm", True), "ReplaySSM"),
        (lambda c: setattr(c.parallel_config, "tensor_parallel_size", 2), "TP1"),
        (lambda c: setattr(c.parallel_config, "pipeline_parallel_size", 2), "TP1"),
        (lambda c: setattr(c.parallel_config, "enable_expert_parallel", True), "TP1"),
        (lambda c: setattr(c.model_config, "max_model_len", 8192), "4K"),
        (lambda c: setattr(c.model_config, "max_model_len", 131072), "4K"),
        (lambda c: setattr(c.scheduler_config, "disable_hybrid_kv_cache_manager", True), "hybrid KV"),
        (lambda c: setattr(c, "num_hash_lookahead_tokens", 1), "num_hash_lookahead_tokens"),
        (lambda c: setattr(c.speculative_config, "method", "mtp"), "DSpark"),
        (lambda c: setattr(c.speculative_config, "num_speculative_tokens", 6), "seven"),
        (lambda c: setattr(c.speculative_config, "draft_sample_method", "greedy"), "probabilistic"),
        (lambda c: setattr(c.speculative_config, "rejection_sample_method", "synthetic"), "standard"),
        (lambda c: setattr(c.speculative_config, "kv_cache_dtype", "fp8"), "BF16 draft KV"),
        (lambda c: setattr(c.speculative_config, "quantization", "int8"), "quantization"),
        (lambda c: setattr(c.speculative_config.draft_model_config, "quantization", "int8"), "unquantized"),
        (
            lambda c: setattr(c.speculative_config.draft_model_config.hf_config, "num_hidden_layers", 4),
            "num_hidden_layers",
        ),
        (
            lambda c: setattr(c.speculative_config.draft_model_config.hf_config, "local_layer_ids", [0, 1]),
            "local layer",
        ),
        (
            lambda c: setattr(c.speculative_config.draft_model_config.hf_config, "sliding_window_size", 512),
            "sliding_window_size",
        ),
        (
            lambda c: setattr(c.speculative_config.draft_model_config.hf_config, "draft_block_size", 7),
            "block geometry",
        ),
        (
            lambda c: setattr(
                c.speculative_config.draft_model_config.hf_config, "target_layer_ids", [5, 23, 41]
            ),
            "target feature",
        ),
        (
            lambda c: setattr(c.speculative_config.draft_model_config.hf_config, "sample_from_anchor", True),
            "non-causal",
        ),
        (
            lambda c: setattr(c.speculative_config.draft_model_config.hf_config, "is_causal", True),
            "non-causal",
        ),
        (
            lambda c: setattr(c.speculative_config.draft_model_config.hf_config, "torch_dtype", "float16"),
            "bfloat16 checkpoint",
        ),
        (
            lambda c: setattr(c.speculative_config.draft_model_config, "dtype", "torch.float16"),
            "BF16 draft model",
        ),
        (lambda c: setattr(c.model_config.hf_config.text_config, "hidden_size", 4096), "hidden_size"),
        (lambda c: setattr(c.model_config.hf_config.text_config, "local_layer_ids", [0]), "local layer"),
        (lambda c: setattr(c.model_config.hf_config, "model_type", "other"), "inkling2_loop"),
        (lambda c: setattr(c.model_config.hf_config, "architectures", ["Other"]), "Inkling2Loop"),
    ]
    for mutate, message in cases:
        config = helper.mini_config(depth=7, max_model_len=262928)
        mutate(config)
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_mini_model_config(config)
    # 4K profile combinations fail closed.
    for mutate, message in (
        (lambda c: setattr(c.cache_config, "enable_prefix_caching", True), "prefix caching disabled"),
        (lambda c: setattr(c.scheduler_config, "max_num_seqs", 5), "1-4 sequences"),
        (lambda c: setattr(c.scheduler_config, "max_num_batched_tokens", 1024), "512 batched"),
        (lambda c: setattr(c.scheduler_config, "scheduler_cls", "custom.Scheduler"), "default scheduler"),
    ):
        config = helper.mini_config(depth=7, max_model_len=4096)
        mutate(config)
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_mini_model_config(config)
    # Length/speculation combinations fail closed.
    target_256 = helper.mini_config(depth=0, max_model_len=262928)
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_mini_model_config(target_256)
    no_spec_256 = helper.mini_config(depth=7, max_model_len=262928)
    no_spec_256.speculative_config = None
    with pytest.raises(contract.MooncakeContractError, match="DSpark"):
        contract.validate_mini_model_config(no_spec_256)
    for mutate, message in (
        (lambda c: setattr(c.cache_config, "enable_prefix_caching", False), "prefix caching enabled"),
        (lambda c: setattr(c.scheduler_config, "max_num_batched_tokens", 512), "4096 batched"),
        (lambda c: setattr(c.scheduler_config, "max_num_seqs", 3), "two or four"),
        (lambda c: setattr(c.scheduler_config, "max_num_seqs", 8), "two or four"),
        (lambda c: setattr(c.scheduler_config, "scheduler_cls", None), "shared profile"),
        (lambda c: setattr(c.cache_config, "prefix_cache_retention_interval", 0), "shared profile"),
    ):
        config = helper.mini_config(depth=7, max_model_len=262928, shared_profile=True)
        mutate(config)
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_mini_model_config(config)
    for mutate, message in (
        (lambda c: setattr(c.scheduler_config, "scheduler_cls", "custom.Scheduler"), "chats profile"),
        (lambda c: setattr(c.cache_config, "prefix_cache_retention_interval", 16384), "chats profile"),
    ):
        config = helper.mini_config(depth=7, max_model_len=262928)
        mutate(config)
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_mini_model_config(config)
    # Validation itself preserves the official profile and precision fields.
    assert base.speculative_config.draft_sample_method == "probabilistic"
    assert base.speculative_config.draft_model_config.quantization is None
    assert base.cache_config.cache_dtype == "bfloat16"
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_mini_model_config(mutated(model_config=dict(dtype="torch.float16")))
