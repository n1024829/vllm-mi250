"""CPU contract for opt-in Mooncake KV offload and shared Mini interface."""

import hashlib
import json
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from vllm_cdna2 import mooncake as contract
from vllm_cdna2.models.mistral5_nano import layout


def nano(depth=0, *, user_build="build-a", model="NanoChonk-Nano-95B-A7B-Preview", **kwargs):
    return contract.nano_contract(
        depth=depth,
        model_name=model,
        build_identity=user_build,
        **kwargs,
    )


def fake_store_config(tmp_path, **values):
    path = tmp_path / "mooncake.json"
    config = {"metadata_server": "192.0.2.1:2379", "protocol": "rdma", **values}
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_opt_in_is_inert_and_fail_closed():
    assert contract.opt_in({}) is False
    assert contract.opt_in({contract.ENV_FLAG: "0"}) is False
    assert contract.opt_in({contract.ENV_FLAG: "1"}) is True
    for value in ("", "true", "2", " 1"):
        with pytest.raises(contract.MooncakeContractError):
            contract.opt_in({contract.ENV_FLAG: value})


def test_contract_module_imports_no_device_stack():
    root = Path(__file__).resolve().parents[2] / "src"
    env = {**os.environ, "PYTHONPATH": str(root)}
    code = (
        "import sys, vllm_cdna2.mooncake as m; "
        "m.opt_in({}); "
        "assert not {'torch', 'vllm', 'transformers'}.intersection(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=20)


def test_plugin_connector_registration_is_opt_in(monkeypatch):
    monkeypatch.delenv(contract.ENV_FLAG, raising=False)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    assert contract.register_connector() is False
    calls = []

    class KVConnectorFactory:
        _registry = {}

        @classmethod
        def register_connector(cls, name, module_path, class_name):
            calls.append((name, module_path, class_name))
            cls._registry[name] = (module_path, class_name)

    for name, value in {
        "vllm.distributed": NS(),
        "vllm.distributed.kv_transfer": NS(),
        "vllm.distributed.kv_transfer.kv_connector": NS(),
        "vllm.distributed.kv_transfer.kv_connector.factory": NS(KVConnectorFactory=KVConnectorFactory),
    }.items():
        module = ModuleType(name)
        vars(module).update(vars(value))
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    assert contract.register_connector() is True
    assert contract.register_connector() is True
    assert calls == [(contract.CONNECTOR_NAME, contract.CONNECTOR_MODULE, contract.CONNECTOR_CLASS)]
    monkeypatch.setenv(contract.ENV_FLAG, "yes")
    with pytest.raises(contract.MooncakeContractError):
        contract.register_connector()


def test_nano_layout_target_and_mtp_groups():
    assert contract.nano_packed_block_size(0) == 1408
    assert contract.nano_packed_block_size(1) == 1152
    assert contract.nano_packed_block_size(2) == 1216
    assert contract.nano_packed_block_size(3) == 1280
    c0 = nano(0)
    assert c0.family == "nano" and c0.version == contract.CONTRACT_VERSION
    assert c0.block_size == c0.hash_block_size == 1408
    assert c0.hash_lookahead_tokens == 0
    assert len(c0.groups) == 5
    assert [g.kind for g in c0.groups] == ["mamba", "mamba", "mamba", "mamba", "attention"]
    for group in c0.groups[:4]:
        assert group.role == "target"
        assert group.manager == "MambaManager"
        assert len(group.layers) == 8
        assert len(group.states) == 8
        assert all(state.kind == "mamba" and state.role == "target" for state in group.states)
    assert len({layer for group in c0.groups[:4] for layer in group.layers}) == 32
    attention = c0.groups[-1]
    assert attention.role == "target"
    assert attention.manager == "FullAttentionManager"
    assert len(attention.layers) == 8
    assert attention.page_bytes == 8 * 660 * 1408
    assert all(layer.startswith("model.layers.") for layer in attention.layers)
    assert contract.NANO_DRAFT_LAYER not in attention.layers
    assert len(c0.states) == 40

    c1 = nano(1)
    assert c1.block_size == c1.hash_block_size == 1152
    assert c1.hash_lookahead_tokens == 1
    assert len(c1.groups) == 5
    assert [len(group.layers) for group in c1.groups[:4]] == [8, 8, 8, 8]
    mixed = c1.groups[-1]
    assert mixed.role == "mixed" and mixed.kind == "attention"
    assert mixed.layers == (*c0.groups[-1].layers, contract.NANO_DRAFT_LAYER)
    assert mixed.page_bytes == 8 * 660 * 1152 + 1156 * 1152
    draft_states = [state for state in mixed.states if state.role == "draft"]
    target_states = [state for state in mixed.states if state.role == "target"]
    assert len(draft_states) == 1 and len(target_states) == 8
    draft = draft_states[0]
    assert draft.layer == contract.NANO_DRAFT_LAYER
    assert draft.page_bytes == 1156 * 1152
    assert draft.signature != target_states[0].signature
    assert draft.signature != c0.groups[-1].states[0].signature
    assert draft.page_bytes != target_states[0].page_bytes

    c2 = nano(2)
    assert c2.block_size == 1216
    assert c2.hash_lookahead_tokens == 1
    assert c2.groups[-1].layers[-1] == contract.NANO_DRAFT_LAYER

    expected_layers = {f"model.layers.{i}.attention" for i, kind, _ in layout.layers() if kind != "-"}
    c0_layers = {layer for group in c0.groups for layer in group.layers}
    assert c0_layers == expected_layers
    sparse_expected = [f"model.layers.{i}.attention" for i, kind, _ in layout.layers() if kind == "*"]
    assert list(c0.groups[-1].layers) == sparse_expected


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"depth": 3}, "limited"),
        ({"depth": -1}, "depth"),
        ({"tp_size": 3}, "TP1 or TP2"),
        ({"block_size": 1000}, "multiple"),
        ({"block_size": 64}, ">="),
        ({"hash_algo": "xxhash"}, "reproducible hash"),
        ({"build_identity": ""}, "build identity"),
        ({"model_name": "bad name"}, "model name"),
    ],
)
def test_nano_layout_rejects_incompatible_contracts(kwargs, error):
    params = dict(depth=0, model_name="model", build_identity="build")
    params.update(kwargs)
    with pytest.raises(contract.MooncakeContractError, match=error):
        contract.nano_contract(**params)


def test_validate_layout_accepts_exact_and_rejects_mutations():
    c1 = nano(1)
    contract.validate_layout(c1, list(c1.groups))
    with pytest.raises(contract.MooncakeContractError, match="group count"):
        contract.validate_layout(c1, c1.groups[:-1])
    mutations = [
        (0, replace(c1.groups[0], block_size=1280), "block size"),
        (0, replace(c1.groups[0], page_bytes=1), "page bytes"),
        (0, replace(c1.groups[0], manager="FullAttentionManager"), "manager"),
        (0, replace(c1.groups[0], prefix_cacheable=False), "prefix-cacheable"),
        (0, replace(c1.groups[0], layers=tuple(reversed(c1.groups[0].layers))), "layer order"),
        (4, replace(c1.groups[4], role="target"), "role/kind"),
    ]
    for index, mutated, message in mutations:
        changed = list(c1.groups)
        changed[index] = mutated
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_layout(c1, changed)
    # MTP draft state cannot disappear, move, or share bytes with target state.
    mixed = c1.groups[4]
    no_draft = replace(
        mixed,
        role="target",
        layers=mixed.layers[:-1],
        states=mixed.states[:-1],
        page_bytes=8 * 660 * 1152,
    )
    changed = [*c1.groups[:4], no_draft]
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_layout(c1, changed)
    swapped = replace(
        mixed,
        layers=(contract.NANO_DRAFT_LAYER, *mixed.layers[:-1]),
        states=(mixed.states[-1], *mixed.states[:-1]),
    )
    changed = [*c1.groups[:4], swapped]
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_layout(c1, changed)
    bad_state = replace(mixed.states[-1], page_bytes=660 * 1152)
    changed = [*c1.groups[:4], replace(mixed, states=(*mixed.states[:-1], bad_state))]
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_layout(c1, changed)
    # Separate draft group is not the pinned vLLM group partition.
    split = replace(mixed, role="target", layers=mixed.layers[:-1], states=mixed.states[:-1])
    draft = contract.GroupSpec(
        role="draft",
        kind="attention",
        layers=(contract.NANO_DRAFT_LAYER,),
        block_size=mixed.block_size,
        page_bytes=mixed.states[-1].page_bytes,
        manager="FullAttentionManager",
        prefix_cacheable=True,
        states=(mixed.states[-1],),
    )
    with pytest.raises(contract.MooncakeContractError, match="group count"):
        contract.validate_layout(c1, [*c1.groups[:4], split, draft])


def test_reproducible_block_hashes_mirror_vllm_inputs():
    parent = bytes(32)
    tokens = (1, 2, 3, 4)
    cbor = contract.canonical_cbor((parent, tokens, None))
    assert cbor == b"\x83\x58\x20" + bytes(32) + b"\x84\x01\x02\x03\x04\xf6"
    value = (parent, tokens, None)
    assert contract.hash_object("sha256_cbor", value) == hashlib.sha256(cbor).digest()
    assert (
        contract.hash_object("sha256", value)
        == hashlib.sha256(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)).digest()
    )
    assert (
        contract.none_hash("sha256_cbor")
        == hashlib.sha256(contract.canonical_cbor("vllm-none-hash")).digest()
    )
    hashes = contract.block_hash_chain("sha256_cbor", tuple(range(32)), 16)
    assert len(hashes) == 2
    parent = contract.none_hash("sha256_cbor")
    expected = []
    for block in (tuple(range(16)), tuple(range(16, 32))):
        parent = contract.hash_object("sha256_cbor", (parent, block, None))
        expected.append(parent)
    assert hashes == tuple(expected)
    with pytest.raises(contract.MooncakeContractError):
        contract.hash_object("xxhash", value)


def test_hashes_are_cross_process_reproducible_and_mtp_keyed():
    code = (
        "from vllm_cdna2 import mooncake as m;"
        "print(m.block_hash_chain('sha256_cbor', tuple(range(64)), 16)[0].hex())"
    )
    root = Path(__file__).resolve().parents[2] / "src"
    env = {**os.environ, "PYTHONPATH": str(root)}
    outputs = {
        subprocess.check_output(
            [sys.executable, "-c", code], env={**env, "PYTHONHASHSEED": seed}, text=True
        ).strip()
        for seed in ("1", "2", "random")
    }
    assert len(outputs) == 1
    assert outputs.pop() == contract.block_hash_chain("sha256_cbor", tuple(range(64)), 16)[0].hex()

    tokens = tuple(range(32))
    target = contract.block_hash_chain("sha256_cbor", tokens, 16, lookahead_tokens=0)
    mtp = contract.block_hash_chain("sha256_cbor", tokens, 16, lookahead_tokens=1)
    for index, block in enumerate((tuple(range(16)),)):
        parent = contract.none_hash("sha256_cbor")
        expected = contract.hash_object("sha256_cbor", (parent, block, (None, tokens[16 + index])))
        assert mtp[0] == expected
    assert target[0] != mtp[0]
    assert len(mtp) == 1  # one lookahead token remains unhashed
    longer = contract.block_hash_chain("sha256_cbor", (*tokens, 99), 16, lookahead_tokens=1)
    assert len(longer) == 2 and longer[0] == mtp[0]
    # Token from the next block changes the MTP hash input, not the target one.
    changed = (99, *tokens[1:])
    assert contract.block_hash_chain("sha256_cbor", changed, 16, lookahead_tokens=0)[0] != target[0]
    assert (
        contract.block_hash_chain("sha256_cbor", (*tokens[:16], 77, *tokens[17:]), 16, lookahead_tokens=1)[0]
        != mtp[0]
    )


def test_request_hash_validation_fails_closed():
    c0 = nano(0)
    c1 = nano(1)
    tokens = tuple(range(2 * c0.hash_block_size))
    hashes = list(contract.block_hash_chain(c0.hash_algo, tokens, c0.hash_block_size))
    assert len(hashes) == 2
    assert contract.validate_request_hashes(c0, tokens, hashes) == tuple(hashes)
    for corrupt in (
        [hashes[0][:-1] + bytes([hashes[0][-1] ^ 1]), hashes[1]],
        hashes[:1],
        [*hashes, bytes(32)],
        [1, 2],
        [hashes[0], b"short"],
    ):
        with pytest.raises(contract.MooncakeContractError):
            contract.validate_request_hashes(c0, tokens, corrupt)
    with pytest.raises(contract.MooncakeContractError, match="mismatch"):
        contract.validate_request_hashes(c0, (999, *tokens[1:]), hashes)
    c1_tokens = tuple(range(2 * c1.hash_block_size))
    mtp_hashes = contract.block_hash_chain(c1.hash_algo, c1_tokens, c1.hash_block_size, lookahead_tokens=1)
    target_only = contract.block_hash_chain(c0.hash_algo, c1_tokens, c1.hash_block_size, lookahead_tokens=0)
    assert len(mtp_hashes) == 1 and mtp_hashes != target_only
    assert contract.validate_request_hashes(c1, c1_tokens, list(mtp_hashes)) == mtp_hashes
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_request_hashes(c1, c1_tokens, list(target_only))
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_request_hashes(c1, c1_tokens, [])
    with pytest.raises(contract.MooncakeContractError):
        contract.block_hash_chain(c0.hash_algo, (-1, *tokens[1:]), 16)


def test_namespace_and_key_isolation_include_layout_and_mtp_state():
    assert contract.validate_namespace("tenant-a") == "tenant-a"
    for bad in ("", "auto", "AUTO", "bad namespace", "a@b", "a" * 65, None, 1, "a."):
        with pytest.raises(contract.MooncakeContractError):
            contract.validate_namespace(bad)
    c0 = nano(0)
    c1 = nano(1)
    ns0 = contract.effective_namespace(c0, "tenant-a")
    ns0b = contract.effective_namespace(nano(0), "tenant-a")
    assert ns0 == ns0b
    assert contract.effective_namespace(c0, "tenant-b") != ns0
    variations = [
        nano(1),
        nano(0, user_build="build-b"),
        nano(0, model="other"),
        nano(0, tp_size=2),
        nano(0, hash_algo="sha256"),
        nano(0, model_identity="rev-b"),
        nano(0, block_size=1472),
    ]
    for other in variations:
        assert contract.effective_namespace(other, "tenant-a") != ns0
    assert "@" not in ns0 and len(ns0) <= 160

    chunk = bytes(range(32))
    layers = [layer for group in c0.groups for layer in group.layers]
    key = contract.state_key(c0, "tenant-a", layer=layers[0], chunk_hash=chunk)
    assert key == (
        f"{ns0}@NanoChonk-Nano-95B-A7B-Preview@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@{chunk.hex()}"
    )
    assert contract.state_key(c0, "tenant-a", layer=layers[0], chunk_hash=chunk) == key
    assert contract.state_key(c0, "tenant-b", layer=layers[0], chunk_hash=chunk) != key
    assert contract.state_key(c0, "tenant-a", layer=layers[1], chunk_hash=chunk, tp_rank=1) != key
    assert contract.state_key(c0, "tenant-a", layer=layers[0], chunk_hash=bytes(32)) != key
    # All mapped layers belong to one contracted group; every layer key resolves.
    for layer in layers:
        assert contract.state_key(c0, "tenant-a", layer=layer, chunk_hash=chunk)
    with pytest.raises(contract.MooncakeContractError):
        contract.state_key(c0, "tenant-a", layer="model.layers.999.attention", chunk_hash=chunk)
    with pytest.raises(contract.MooncakeContractError):
        contract.state_key(c0, "tenant-a", layer=layers[0], chunk_hash=b"short")

    # A changed build/layout/MTP mode addresses a different pool; stale entries miss.
    store = {}
    old_key = contract.state_key(c0, "tenant-a", layer=layers[0], chunk_hash=chunk)
    store[old_key] = "old-layout"
    new_key = contract.state_key(nano(0, user_build="build-b"), "tenant-a", layer=layers[0], chunk_hash=chunk)
    assert new_key not in store
    mtp_ns = contract.effective_namespace(c1, "tenant-a")
    assert mtp_ns != ns0
    mixed = c1.groups[-1]
    for state in mixed.states:
        key = contract.state_key(c1, "tenant-a", layer=state.layer, chunk_hash=chunk)
        assert key.startswith(mtp_ns + "@")
    draft_key = contract.state_key(c1, "tenant-a", layer=contract.NANO_DRAFT_LAYER, chunk_hash=chunk)
    target_key = contract.state_key(c1, "tenant-a", layer=mixed.states[0].layer, chunk_hash=chunk)
    # Stock 0.35 groups target sparse and MTP draft layers in one block table
    # payload; separation is validated per layer signature and by MTP namespace.
    assert draft_key == target_key
    assert mixed.states[-1].role == "draft" and mixed.states[-1].page_bytes == 1156 * 1152


def test_metrics_contract_matches_stock_fields_and_reduces():
    stats = contract.ContractStats()
    assert stats.is_empty() and stats.reduce() == {}
    stats.record_operation("lookup_exists", 0.01, 2, num_bytes=0, status="ok")
    stats.record_operation("lookup_exists", 0.03, 1, status="partial_failure", num_failed_keys=1)
    stats.record_operation("load_get", 0.02, 1, num_bytes=4096, status="ok")
    stats.record_operation("load_get", 0.04, 1, num_bytes=1024, status="error", num_failed_keys=1)
    stats.record_operation("contract_lookup", 0.001, 3, status="hit")
    stats.record_operation("contract_validation", 0.002, 0, status="error", num_failed_keys=1)
    reduced = stats.reduce()
    assert reduced["lookup_exists_count"] == 2
    assert reduced["lookup_exists_avg_ms"] == 20.0
    assert reduced["lookup_exists_p90_ms"] == 30.0
    assert reduced["lookup_exists_total_keys"] == 3
    assert reduced["lookup_exists_failed_keys"] == 1
    assert reduced["lookup_exists_error_count"] == 0
    assert reduced["load_get_total_bytes"] == 5120
    assert reduced["load_get_error_count"] == 1
    assert reduced["contract_lookup_count"] == 1
    assert reduced["contract_validation_error_count"] == 1
    assert set(contract.CONTRACT_METRIC_FIELDS) == {
        f"{op}_{suffix}"
        for op in (*contract.STOCK_OPERATIONS, *contract.PROJECT_OPERATIONS)
        for suffix in contract.METRIC_REDUCED_SUFFIXES
    }
    assert contract.PROM_METRIC_NAMES == (
        "vllm:mooncake_store_operation_time_seconds",
        "vllm:mooncake_store_operation_total",
        "vllm:mooncake_store_operation_keys_total",
        "vllm:mooncake_store_operation_bytes_total",
        "vllm:mooncake_store_operation_failed_keys_total",
    )
    other = contract.ContractStats()
    other.record_operation("save_put", 0.005, 2, num_bytes=2048)
    combined = stats.aggregate(other)
    assert combined.reduce()["save_put_total_bytes"] == 2048
    snapshot = stats.to_dict()
    restored = contract.ContractStats(data=snapshot)
    assert restored.reduce() == stats.reduce()
    snapshot["lookup_exists"].clear()
    assert stats.reduce()["lookup_exists_count"] == 2
    stats.reset()
    assert stats.is_empty() and stats.to_dict() == {}
    with pytest.raises(contract.MooncakeContractError):
        stats.record_operation("load_get", -1, 1)
    with contract.MetricClock() as clock:
        pass
    assert clock.elapsed >= 0


def test_extra_store_and_backend_admission_fail_closed(tmp_path, monkeypatch):
    settings = contract.validate_extra_config({"namespace": "tenant-a"})
    assert settings.namespace == "tenant-a" and settings.load_async is True
    assert settings.extra_config["namespace"] == "tenant-a"
    assert settings.verify_checksum is False
    assert (
        contract.validate_extra_config({"namespace": "tenant-a", "verify_checksum": True}).verify_checksum
        is True
    )
    for extra, error in (
        ({}, "namespace is required"),
        ({"namespace": "auto"}, "explicit"),
        ({"namespace": "x@y"}, "namespace"),
        ({"namespace": "ok", "load_async": 1}, "boolean"),
        ({"namespace": "ok", "verify_checksum": 1}, "boolean"),
        ({"namespace": "ok", "cache_prefix": 1}, "cache_prefix"),
        ({"namespace": "ok", "store_tp_size": 2}, "Unsupported"),
        ({"namespace": "ok", "custom_mem_pool": "NVLINK"}, "Unsupported"),
        ({"namespace": "ok", "unknown": True}, "Unsupported"),
        (None, "mapping"),
    ):
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_extra_config(extra)

    good = fake_store_config(tmp_path)
    parsed = contract.validate_store_config_path(env={contract.STORE_CONFIG_ENV: str(good)})
    assert parsed["protocol"] == "rdma"
    for env, payload, message in [
        ({}, None, "required"),
        ({contract.STORE_CONFIG_ENV: str(tmp_path / "missing.json")}, None, "readable file"),
        ({contract.STORE_CONFIG_ENV: str(tmp_path)}, None, "readable file"),
    ]:
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_store_config_path(env=env)
    invalid = tmp_path / "bad.json"
    invalid.write_text("not-json", encoding="utf-8")
    with pytest.raises(contract.MooncakeContractError, match="valid JSON"):
        contract.validate_store_config_path(invalid)
    invalid.write_text("[]", encoding="utf-8")
    with pytest.raises(contract.MooncakeContractError, match="JSON object"):
        contract.validate_store_config_path(invalid)
    for values, message in [
        ({"protocol": "tcp-fast"}, "protocol"),
        ({"mode": "disk"}, "mode"),
        ({"metadata_server": 4}, "string"),
    ]:
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_store_config_path(fake_store_config(tmp_path, **values))

    backend = ModuleType("mooncake.store")
    backend.MooncakeDistributedStore = object
    backend.ReplicateConfig = object
    assert contract.require_backend(lambda name: backend) is backend

    def missing(name):
        raise ImportError(name)

    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        contract.require_backend(missing)
    empty = ModuleType("mooncake.store")
    with pytest.raises(contract.MooncakeContractError, match="missing"):
        contract.require_backend(lambda name: empty)


def test_nano_model_config_admission_is_strict():
    base_cache = dict(
        enable_prefix_caching=True,
        use_replayssm=False,
        prefix_caching_hash_algo="sha256_cbor",
        block_size=1408,
        mamba_block_size=1408,
        prefix_match_unit=None,
    )

    def config(*, cache=None, **overrides):
        values = dict(
            model_config=NS(enforce_eager=True, dtype="torch.bfloat16"),
            cache_config=NS(**{**base_cache, **(cache or {})}),
            scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
            parallel_config=NS(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                enable_expert_parallel=False,
            ),
            kv_transfer_config=NS(
                kv_connector=contract.CONNECTOR_NAME,
                kv_role="kv_both",
                kv_connector_module_path=None,
                kv_load_failure_policy="fail",
                kv_connector_extra_config={"namespace": "tenant-a"},
            ),
            num_speculative_tokens=0,
            num_hash_lookahead_tokens=0,
        )
        values.update(overrides)
        return NS(**values)

    assert contract.validate_nano_model_config(config()).namespace == "tenant-a"
    mutations = [
        (config(model_config=NS(enforce_eager=False, dtype="torch.bfloat16")), "eager"),
        (config(model_config=NS(enforce_eager=True, dtype="torch.float16")), "BF16"),
        (
            config(
                parallel_config=NS(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                    decode_context_parallel_size=1,
                    prefill_context_parallel_size=1,
                    enable_expert_parallel=True,
                )
            ),
            "expert parallel",
        ),
        (config(cache={"enable_prefix_caching": False}), "prefix caching"),
        (config(cache={"use_replayssm": True}), "ReplaySSM"),
        (config(cache={"prefix_caching_hash_algo": "xxhash"}), "hash"),
        (config(cache={"block_size": 1400, "mamba_block_size": 1400}), "multiple"),
        (config(cache={"mamba_block_size": 1024}), "mamba_block_size"),
        (config(cache={"prefix_match_unit": 64}), "prefix_match_unit"),
        (config(num_speculative_tokens=3), "depth"),
        (config(num_speculative_tokens=1, num_hash_lookahead_tokens=0), "num_hash_lookahead_tokens"),
        (config(num_speculative_tokens=0, num_hash_lookahead_tokens=1), "num_hash_lookahead_tokens"),
        (config(scheduler_config=NS(disable_hybrid_kv_cache_manager=True)), "hybrid KV"),
        (config(kv_transfer_config=None), "kv_transfer_config"),
        (
            config(
                kv_transfer_config=NS(
                    kv_connector="MooncakeStoreConnector",
                    kv_role="kv_both",
                    kv_connector_module_path=None,
                    kv_load_failure_policy="fail",
                    kv_connector_extra_config={"namespace": "tenant-a"},
                )
            ),
            "kv_connector",
        ),
        (
            config(
                kv_transfer_config=NS(
                    kv_connector=contract.CONNECTOR_NAME,
                    kv_role="bad",
                    kv_connector_module_path=None,
                    kv_load_failure_policy="fail",
                    kv_connector_extra_config={"namespace": "tenant-a"},
                )
            ),
            "kv_role",
        ),
    ]
    for bad, message in mutations:
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_nano_model_config(bad)

    # Model construction runs before the platform aligns hybrid block sizes
    # and sets mamba_block_size. Only connector admission may accept the
    # resolved layout; unresolved values still fail the default strict check.
    unresolved = config(cache={"block_size": 16, "mamba_block_size": None})
    assert (
        contract.validate_nano_model_config(unresolved, require_resolved_layout=False).namespace == "tenant-a"
    )
    for message, cache in (
        ("multiple", {"block_size": 16}),
        ("mamba_block_size", {"block_size": 1408, "mamba_block_size": None}),
        ("prefix_match_unit", {"block_size": 1408, "mamba_block_size": 1408, "prefix_match_unit": 64}),
    ):
        with pytest.raises(contract.MooncakeContractError, match=message):
            contract.validate_nano_model_config(config(cache=cache))
