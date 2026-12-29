"""CPU evidence for project admission and wrapper around MooncakeStoreConnector."""

import importlib
import json
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from vllm_cdna2 import mooncake as contract

MODEL = "NanoChonk-Nano-95B-A7B-Preview"


class FakeStats:
    def __init__(self, data=None):
        self.data = {key: [dict(row) for row in rows] for key, rows in (data or {}).items()}

    def is_empty(self):
        return not self.data

    def aggregate(self, other):
        for key, rows in other.data.items():
            self.data.setdefault(key, []).extend(dict(row) for row in rows)
        return self

    def reduce(self):
        return {f"{key}_count": len(rows) for key, rows in self.data.items()}


class FakeStockConnector:
    def __init__(self, vllm_config, role, kv_cache_config=None):
        self.vllm_config = vllm_config
        self.role = role
        self.kv_cache_config = kv_cache_config
        self.connector_scheduler = NS()
        self.connector_worker = (
            NS(store_service=NS(store=NS(), put=lambda *a: None, get=lambda *a: None))
            if str(role).upper() == "WORKER"
            else None
        )
        self.lookup_result = (0, False)
        self.lookup_error = None
        self.on_new_request_calls = 0
        self.lookup_calls = 0
        self.worker_stats = None

    def on_new_request(self, request):
        self.on_new_request_calls += 1

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.lookup_calls += 1
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.lookup_result

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return None

    def build_connector_meta(self, scheduler_output):
        return None

    @classmethod
    def build_kv_connector_stats(cls, data=None):
        return FakeStats(data=data)

    @classmethod
    def build_prom_metrics(cls, *args, **kwargs):
        return None

    def get_kv_connector_stats(self):
        return self.worker_stats

    def reset_cache(self):
        return None

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def register_kv_caches(self, kv_caches):
        return None

    def start_load_kv(self, forward_context, **kwargs):
        return None

    def wait_for_save(self):
        return None

    def get_finished(self, finished_req_ids):
        return set(), set()

    def get_transfer_results(self, finished_req_ids):
        return None

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        return None


FakeStockConnector.__name__ = "MooncakeStoreConnector"
FakeStockConnector.__qualname__ = "MooncakeStoreConnector"


@pytest.fixture(autouse=True)
def connector_module(monkeypatch):
    packages = [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store",
    ]
    for name in packages:
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    stock = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector")
    stock.MooncakeStoreConnector = FakeStockConnector
    monkeypatch.setitem(sys.modules, stock.__name__, stock)
    monkeypatch.delitem(sys.modules, "vllm_cdna2.mooncake.connector", raising=False)
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    try:
        yield module
    finally:
        sys.modules.pop("vllm_cdna2.mooncake.connector", None)


def fake_spec(state, depth, block_size):
    if state.kind == "mamba":
        spec = type("MambaSpec", (), {})()
        spec.shapes = ((3 + depth, 16896), (24, 64, 128))
        spec.dtypes = ("torch.bfloat16", "torch.float32")
        spec.mamba_type = NS(name="GDN_ATTN")
        spec.state_content_size_bytes = state.page_bytes
        spec.page_size_bytes = state.page_bytes
        spec.state_alignment = 1
        spec.tp_replicated = True
        spec.block_size = block_size
        return spec
    spec = type("AttentionSpec", (), {})()
    spec.state_content_bytes = (
        contract.NANO_DRAFT_BYTES if state.role == "draft" else contract.NANO_SPARSE_BYTES
    )
    spec.page_size_bytes = state.page_bytes
    spec.dtype = "torch.uint8"
    spec.num_heads = 1
    spec.head_size = 256
    spec.max_tp_shards = 1
    spec.tokens_per_state = 1
    return spec


def fake_groups(layout, depth):
    groups = []
    for group in layout.groups:
        specs = {state.layer: fake_spec(state, depth, layout.block_size) for state in group.states}
        manager = type(group.manager, (), {})
        groups.append(
            NS(
                kv_cache_specs=specs,
                layer_names=list(group.layers),
                manager_cls=manager,
                manager_config=NS(params=NS(enable_prefix_caching=True)),
                prefix_cacheable=group.prefix_cacheable,
                block_size=group.block_size,
                page_size_bytes=group.page_bytes,
            )
        )
    return groups


def fake_config(tmp_path, depth=0, *, namespace="tenant-a", layout=None):
    layout = layout or contract.nano_contract(
        depth=depth,
        model_name=MODEL,
        model_identity="rev-1",
        build_identity="test-build",
    )
    groups = fake_groups(layout, depth)
    kv_cache_config = NS(
        kv_cache_groups=groups,
        num_blocks=4,
        prefix_cacheable_group_ids=tuple(range(len(groups))),
        transfer_group_ids=tuple(range(len(groups))),
        hash_block_size=layout.hash_block_size,
        cache_hit_alignment_tokens=layout.hash_block_size,
        kv_cache_layout=NS(name="BLHNC"),
    )
    store = tmp_path / "mooncake.json"
    store.write_text(json.dumps({"protocol": "rdma", "metadata_server": "192.0.2.1:2379"}))
    extra = {} if namespace is None else {"namespace": namespace}
    config = NS(
        model_config=NS(
            model=f"org/{MODEL}",
            enforce_eager=True,
            dtype="torch.bfloat16",
            hf_config=NS(
                model_type="cdna2_nano",
                architectures=[contract.NANO_TARGET],
                _commit_hash="rev-1",
            ),
        ),
        cache_config=NS(
            enable_prefix_caching=True,
            use_replayssm=False,
            prefix_caching_hash_algo="sha256_cbor",
            block_size=layout.block_size,
            mamba_block_size=layout.block_size,
            prefix_match_unit=None,
            get_resolved_kv_cache_layout=lambda: NS(name="BLHNC"),
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        parallel_config=NS(
            tensor_parallel_size=layout.tp_size,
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
            kv_connector_extra_config=extra,
        ),
        num_speculative_tokens=depth,
        num_hash_lookahead_tokens=layout.hash_lookahead_tokens,
    )
    env = {
        contract.ENV_FLAG: "1",
        contract.STORE_CONFIG_ENV: str(store),
    }
    backend = ModuleType("mooncake.store")
    backend.MooncakeDistributedStore = object
    backend.ReplicateConfig = object
    return config, kv_cache_config, env, layout


def fake_request(layout, depth, *, tamper=False, **overrides):
    tokens = tuple(range(2 * layout.hash_block_size + (1 if depth else 0)))
    hashes = list(
        contract.block_hash_chain(
            layout.hash_algo,
            tokens,
            layout.hash_block_size,
            lookahead_tokens=layout.hash_lookahead_tokens,
        )
    )
    if tamper:
        hashes[0] = hashes[0][:-1] + bytes([hashes[0][-1] ^ 1])
    values = dict(
        all_token_ids=tokens,
        block_hashes=hashes,
        lora_request=None,
        prompt_embeds=None,
        mm_features=[],
        cache_salt=None,
    )
    values.update(overrides)
    return NS(**values)


def test_admission_success_namespace_and_layout(tmp_path):
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    config, kv_cache_config, env, layout = fake_config(tmp_path)
    auth = module.admit_connector(
        config,
        "SCHEDULER",
        kv_cache_config,
        env=env,
        backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
        build_identity="test-build",
    )
    effective = contract.effective_namespace(layout, "tenant-a")
    assert auth.layout == layout
    assert auth.effective_namespace == effective
    assert config.kv_transfer_config.kv_connector_extra_config["cache_prefix"] == effective
    assert config.kv_transfer_config.kv_connector_extra_config["namespace"] == "tenant-a"


def test_admission_fails_closed_for_default_missing_and_incompatible(tmp_path):
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    config, kv_cache_config, env, layout = fake_config(tmp_path)

    def backend(name):
        return NS(MooncakeDistributedStore=object, ReplicateConfig=object)

    def admit(**overrides):
        args = dict(env=env, backend_loader=backend, build_identity="test-build")
        args.update(overrides)
        return module.admit_connector(
            args.pop("config", config),
            args.pop("role", "SCHEDULER"),
            args.pop("kv_cache_config", kv_cache_config),
            **args,
        )

    with pytest.raises(contract.MooncakeContractError):
        admit(env={})
    with pytest.raises(contract.MooncakeContractError, match="namespace is required"):
        bad, *rest = fake_config(tmp_path, namespace=None)
        admit(config=bad, env=rest[1], kv_cache_config=rest[0])
    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        admit(backend_loader=lambda name: (_ for _ in ()).throw(ImportError(name)))
    with pytest.raises(contract.MooncakeContractError, match="readable file"):
        admit(env={contract.ENV_FLAG: "1", contract.STORE_CONFIG_ENV: str(tmp_path / "x")})
    with pytest.raises(contract.MooncakeContractError, match="Nano model"):
        config.model_config.hf_config.model_type = "other"
        try:
            admit()
        finally:
            config.model_config.hf_config.model_type = "cdna2_nano"
    with pytest.raises(contract.MooncakeContractError):
        kv_cache_config.kv_cache_groups[0].block_size = 1280
        try:
            admit()
        finally:
            kv_cache_config.kv_cache_groups[0].block_size = layout.block_size
    with pytest.raises(contract.MooncakeContractError, match="Mamba group prefix"):
        kv_cache_config.kv_cache_groups[0].manager_config.params.enable_prefix_caching = False
        try:
            admit()
        finally:
            kv_cache_config.kv_cache_groups[0].manager_config.params.enable_prefix_caching = True
    with pytest.raises(contract.MooncakeContractError, match="group count"):
        admit(
            kv_cache_config=NS(
                **{**vars(kv_cache_config), "kv_cache_groups": kv_cache_config.kv_cache_groups[:-1]}
            )
        )
    with pytest.raises(contract.MooncakeContractError, match="role"):
        admit(role="observer")
    config.kv_transfer_config.kv_connector = "MooncakeStoreConnector"
    with pytest.raises(contract.MooncakeContractError, match="kv_connector"):
        admit()
    config.kv_transfer_config.kv_connector = contract.CONNECTOR_NAME
    # Re-admission of the same config is idempotent; overriding the derived
    # prefix or changing layout/build fails closed.
    admit()
    config.kv_transfer_config.kv_connector_extra_config["cache_prefix"] = "wrong"
    with pytest.raises(contract.MooncakeContractError, match="derived"):
        admit()
    config.kv_transfer_config.kv_connector_extra_config["cache_prefix"] = contract.effective_namespace(
        layout, "tenant-a"
    )
    with pytest.raises(contract.MooncakeContractError, match="derived"):
        admit(build_identity="other-build")


def test_mtp_layout_admission_and_hash_lookahead(tmp_path):
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    config, kv_cache_config, env, layout = fake_config(tmp_path, depth=1)
    auth = module.admit_connector(
        config,
        "WORKER",
        kv_cache_config,
        env=env,
        backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
        build_identity="test-build",
    )
    assert auth.layout.hash_lookahead_tokens == 1
    assert auth.layout.groups[-1].role == "mixed"
    request = fake_request(layout, 1)
    contract.validate_request_hashes(layout, request.all_token_ids, request.block_hashes)
    wrong = contract.block_hash_chain(
        "sha256_cbor", request.all_token_ids, layout.hash_block_size, lookahead_tokens=0
    )
    assert list(wrong) != request.block_hashes
    with pytest.raises(contract.MooncakeContractError):
        contract.validate_request_hashes(layout, request.all_token_ids, list(wrong))
    # A target-only layout cannot be admitted for an MTP configuration.
    target_layout = contract.nano_contract(
        depth=0, model_name=MODEL, model_identity="rev-1", build_identity="test-build"
    )
    target_groups = fake_groups(target_layout, 1)
    target_kv = NS(**{**vars(kv_cache_config), "kv_cache_groups": target_groups})
    with pytest.raises(contract.MooncakeContractError):
        module.admit_connector(
            config,
            "WORKER",
            target_kv,
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            build_identity="test-build",
        )


def test_stock_interface_check_and_wrapper_default_off(tmp_path, monkeypatch):
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    module.require_stock_interface(FakeStockConnector)
    with pytest.raises(RuntimeError, match="Unexpected"):
        module.require_stock_interface(type("Other", (), {}))
    with pytest.raises(RuntimeError, match="missing"):
        module.require_stock_interface(type("MooncakeStoreConnector", (), {}))
    config, kv_cache_config, env, layout = fake_config(tmp_path)
    monkeypatch.delenv(contract.ENV_FLAG, raising=False)
    with pytest.raises(contract.MooncakeContractError, match="required"):
        module.CDNA2MooncakeStoreConnector(config, "SCHEDULER", kv_cache_config)
    assert not hasattr(config.kv_transfer_config.kv_connector_extra_config, "cache_prefix")


def test_wrapper_metrics_validation_and_failure_paths(tmp_path, monkeypatch):
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    config, kv_cache_config, env, layout = fake_config(tmp_path)
    backend = ModuleType("mooncake.store")
    backend.MooncakeDistributedStore = object
    backend.ReplicateConfig = object
    monkeypatch.setitem(sys.modules, "mooncake", NS(store=backend))
    monkeypatch.setitem(sys.modules, "mooncake.store", backend)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_project_build_identity", lambda: "test-build")
    connector = module.CDNA2MooncakeStoreConnector(config, "SCHEDULER", kv_cache_config)
    assert connector.vllm_config is config and connector.lookup_calls == 0
    request = fake_request(layout, 0)
    connector.lookup_result = (layout.block_size, False)
    connector.on_new_request(request)
    assert connector.on_new_request_calls == 1
    assert connector.get_num_new_matched_tokens(request, 0) == (layout.block_size, False)
    stats = connector.get_kv_connector_stats()
    assert stats is not None
    assert {"contract_validation", "contract_lookup"} <= set(stats.data)
    assert stats.data["contract_lookup"][0]["status"] == "hit"
    assert connector.get_kv_connector_stats() is None

    bad = fake_request(layout, 0, tamper=True)
    with pytest.raises(contract.MooncakeContractError, match="mismatch"):
        connector.on_new_request(bad)
    with pytest.raises(contract.MooncakeContractError, match="mismatch"):
        connector.get_num_new_matched_tokens(bad, 0)
    stats = connector.get_kv_connector_stats()
    assert stats.data["contract_validation"][0]["status"] == "error"
    assert stats.data["contract_lookup"][0]["status"] == "error"

    connector.lookup_error = RuntimeError("store lost")
    with pytest.raises(RuntimeError, match="store lost"):
        connector.get_num_new_matched_tokens(request, 0)
    stats = connector.get_kv_connector_stats()
    assert stats.data["contract_lookup"][0]["status"] == "error"
    connector.lookup_error = None
    connector.lookup_result = (None, "not-a-bool")
    with pytest.raises(contract.MooncakeContractError, match="Invalid Mooncake lookup"):
        connector.get_num_new_matched_tokens(request, 0)
    assert connector.get_kv_connector_stats().data["contract_lookup"][0]["status"] == "error"

    # Worker stock stats aggregate with scheduler/project metrics.
    connector.lookup_result = (0, False)
    connector.on_new_request(request)
    connector.get_num_new_matched_tokens(request, 0)
    connector.connector_worker = object()
    worker = FakeStats(
        {
            "load_get": [
                {
                    "duration_seconds": 0.01,
                    "num_keys": 1,
                    "num_bytes": 660,
                    "status": "ok",
                    "num_failed_keys": 0,
                }
            ]
        }
    )
    connector.worker_stats = worker
    combined = connector.get_kv_connector_stats()
    assert set(combined.data) == {"load_get", "contract_validation", "contract_lookup"}
    assert combined.data["load_get"][0]["num_bytes"] == 660


def test_wrapper_missing_backend_fails_closed(tmp_path, monkeypatch):
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    config, kv_cache_config, env, layout = fake_config(tmp_path)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_project_build_identity", lambda: "test-build")
    monkeypatch.delitem(sys.modules, "mooncake.store", raising=False)
    monkeypatch.delitem(sys.modules, "mooncake", raising=False)
    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        module.CDNA2MooncakeStoreConnector(config, "WORKER", kv_cache_config)


def test_wrapper_checksum_flag_wraps_worker_store_service_only_when_enabled(tmp_path, monkeypatch):
    module = importlib.import_module("vllm_cdna2.mooncake.connector")
    config, kv_cache_config, env, layout = fake_config(tmp_path)
    backend = ModuleType("mooncake.store")
    backend.MooncakeDistributedStore = object
    backend.ReplicateConfig = object
    monkeypatch.setitem(sys.modules, "mooncake", NS(store=backend))
    monkeypatch.setitem(sys.modules, "mooncake.store", backend)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_project_build_identity", lambda: "test-build")
    default = module.CDNA2MooncakeStoreConnector(config, "WORKER", kv_cache_config)
    assert default._integrity_service is None
    config.kv_transfer_config.kv_connector_extra_config["verify_checksum"] = True
    wrapped = module.CDNA2MooncakeStoreConnector(config, "WORKER", kv_cache_config)
    assert wrapped._integrity_service is not None
    assert wrapped.connector_worker.store_service.put.__self__ is wrapped._integrity_service
    assert wrapped.connector_worker.store_service.get.__self__ is wrapped._integrity_service
    wrapped.register_kv_caches({})
    assert wrapped._integrity_service.regions == ()
