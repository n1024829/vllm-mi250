"""CPU evidence for Mini admission, hashes, namespaces, metrics and failures."""

import importlib
import json
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from tests.helpers import mini_mooncake as helper
from vllm_cdna2 import mooncake as contract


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
        self.connector_worker = None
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


def store_config(tmp_path):
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps({"protocol": "rdma", "metadata_server": "192.0.2.1:2379"}))
    return path


def backend(name):
    return NS(MooncakeDistributedStore=object, ReplicateConfig=object)


def admission(module, config, kv_cache_config, tmp_path, *, env=None, **kwargs):
    if env is None:
        env = {
            contract.ENV_FLAG: "1",
            contract.STORE_CONFIG_ENV: str(store_config(tmp_path)),
        }
    values = dict(env=env, backend_loader=backend, build_identity="build-a")
    values.update(kwargs)
    return module.admit_connector(config, "SCHEDULER", kv_cache_config, **values)


@pytest.mark.parametrize(
    "depth,max_model_len,shared",
    [(0, 4096, False), (7, 4096, False), (7, 262928, False), (7, 262928, True)],
)
def test_mini_admission_success_profiles_and_derived_prefix(
    connector_module, tmp_path, depth, max_model_len, shared
):
    module = connector_module
    config = helper.mini_config(depth=depth, max_model_len=max_model_len, shared_profile=shared)
    layout = helper.layout_config(depth=depth, max_model_len=max_model_len)
    kv_cache_config = helper.fake_kv_cache_config(layout)
    auth = admission(module, config, kv_cache_config, tmp_path)
    effective = contract.effective_namespace(layout, "tenant-a")
    assert auth.layout == layout
    assert auth.settings.namespace == "tenant-a"
    assert auth.effective_namespace == effective
    extra = config.kv_transfer_config.kv_connector_extra_config
    assert extra["cache_prefix"] == effective
    assert extra["namespace"] == "tenant-a"
    assert "cdna2.mini.v1." in effective
    # Admission is idempotent, but an override or changed build fails closed.
    admission(module, config, kv_cache_config, tmp_path)
    config.kv_transfer_config.kv_connector_extra_config["cache_prefix"] = "wrong"
    with pytest.raises(contract.MooncakeContractError, match="derived"):
        admission(module, config, kv_cache_config, tmp_path)
    config.kv_transfer_config.kv_connector_extra_config["cache_prefix"] = effective
    with pytest.raises(contract.MooncakeContractError, match="derived"):
        admission(module, config, kv_cache_config, tmp_path, build_identity="build-b")


def test_mini_admission_accepts_engine_resolved_min_group_block_size(connector_module, tmp_path):
    # After EngineCore resolves the hybrid groups it rewrites cache_config.block_size
    # to the minimum participating group size (8), while the actual groups still
    # contract to scheduler block size 32.
    module = connector_module
    config = helper.mini_config(depth=7, max_model_len=4096)
    config.cache_config.block_size = contract.MINI_CONV_BLOCK_SIZE
    layout = helper.layout_config(depth=7, max_model_len=4096)
    kv_cache_config = helper.fake_kv_cache_config(layout)
    auth = admission(module, config, kv_cache_config, tmp_path)
    assert auth.layout == layout
    assert auth.layout.block_size == contract.MINI_SCHEDULER_BLOCK_SIZE == 32
    assert auth.effective_namespace == contract.effective_namespace(layout, "tenant-a")
    # A resolved layout whose groups all collapsed to 8 cannot satisfy the contract.
    bad_groups = helper.fake_groups(layout)
    for group in bad_groups:
        group.block_size = contract.MINI_CONV_BLOCK_SIZE
    bad_kv = NS(**{**vars(kv_cache_config), "kv_cache_groups": bad_groups})
    with pytest.raises(contract.MooncakeContractError, match="block_size=32"):
        admission(module, config, bad_kv, tmp_path)
    # Model-side validation before EngineCore resolution still requires 32.
    with pytest.raises(contract.MooncakeContractError, match="block_size=32"):
        contract.validate_mini_model_config(config)


def test_mini_admission_fails_closed_for_default_missing_backend_and_layout(connector_module, tmp_path):
    module = connector_module
    config = helper.mini_config(depth=7, max_model_len=262928)
    layout = helper.layout_config(depth=7, max_model_len=262928)
    kv_cache_config = helper.fake_kv_cache_config(layout)
    good_env = {
        contract.ENV_FLAG: "1",
        contract.STORE_CONFIG_ENV: str(store_config(tmp_path)),
    }
    with pytest.raises(contract.MooncakeContractError, match="required"):
        module.admit_connector(config, "SCHEDULER", kv_cache_config, env={}, backend_loader=backend)
    with pytest.raises(contract.MooncakeContractError, match="required"):
        module.admit_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env={contract.ENV_FLAG: "0", contract.STORE_CONFIG_ENV: str(store_config(tmp_path))},
            backend_loader=backend,
        )
    with pytest.raises(contract.MooncakeContractError, match="must be 0 or 1"):
        module.admit_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env={contract.ENV_FLAG: "yes", contract.STORE_CONFIG_ENV: str(store_config(tmp_path))},
            backend_loader=backend,
        )
    with pytest.raises(contract.MooncakeContractError, match="namespace is required"):
        bad = helper.mini_config(depth=7, max_model_len=262928)
        bad.kv_transfer_config.kv_connector_extra_config.clear()
        admission(module, bad, kv_cache_config, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        admission(
            module,
            config,
            kv_cache_config,
            tmp_path,
            backend_loader=lambda name: (_ for _ in ()).throw(ImportError(name)),
        )
    with pytest.raises(contract.MooncakeContractError, match="readable file"):
        admission(
            module,
            config,
            kv_cache_config,
            tmp_path,
            env={contract.ENV_FLAG: "1", contract.STORE_CONFIG_ENV: str(tmp_path / "missing.json")},
        )
    with pytest.raises(contract.MooncakeContractError, match="role"):
        module.admit_connector(config, "observer", kv_cache_config, env=good_env, backend_loader=backend)
    with pytest.raises(contract.MooncakeContractError, match="kv_connector"):
        bad = helper.mini_config(depth=7, max_model_len=262928)
        bad.kv_transfer_config.kv_connector = "MooncakeStoreConnector"
        admission(module, bad, kv_cache_config, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="layout"):
        bad_config = helper.mini_config(depth=7, max_model_len=262928)
        bad_config.cache_config.get_resolved_kv_cache_layout = lambda: NS(name="LBHNC")
        admission(module, bad_config, kv_cache_config, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="layout"):
        bad_kv = NS(**{**vars(kv_cache_config), "kv_cache_layout": NS(name="BLHNC")})
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="group count"):
        bad_kv = NS(
            **{
                **vars(kv_cache_config),
                "kv_cache_groups": kv_cache_config.kv_cache_groups[:-1],
            }
        )
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="block size"):
        bad_kv = NS(
            **{
                **vars(kv_cache_config),
                "kv_cache_groups": [
                    NS(**{**vars(group), "block_size": 32}) if index == 0 else group
                    for index, group in enumerate(kv_cache_config.kv_cache_groups)
                ],
            }
        )
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="manager options"):
        bad_groups = helper.fake_groups(layout)
        bad_groups[0].manager_config.params = type(bad_groups[0].manager_config.params)(
            sliding_window=8,
            extra_retained_tokens=0,
            bounded_replay=False,
            rebuilt_by_replay=False,
        )
        bad_kv = NS(**{**vars(kv_cache_config), "kv_cache_groups": bad_groups})
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="manager options"):
        bad_groups = helper.fake_groups(layout)
        bad_groups[-1].manager_config.params = helper.DFlashParams(
            sliding_window=1024,
            num_speculative_tokens=7,
            max_in_flight_steps=1,
            num_lookahead_tokens=8,
        )
        bad_kv = NS(**{**vars(kv_cache_config), "kv_cache_groups": bad_groups})
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="manager"):
        bad_groups = helper.fake_groups(layout)
        bad_groups[12].manager_cls = type("SlidingWindowManager", (), {})
        bad_kv = NS(**{**vars(kv_cache_config), "kv_cache_groups": bad_groups})
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="hash_block_size"):
        bad_kv = NS(**{**vars(kv_cache_config), "hash_block_size": 32})
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="cache_hit_alignment_tokens"):
        bad_kv = NS(**{**vars(kv_cache_config), "cache_hit_alignment_tokens": 8})
        admission(module, config, bad_kv, tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="Nano model"):
        bad_config = helper.mini_config(depth=0, max_model_len=4096)
        bad_config.model_config.hf_config.model_type = "other"
        admission(module, bad_config, helper.fake_kv_cache_config(helper.layout_config(depth=0)), tmp_path)
    with pytest.raises(contract.MooncakeContractError, match="Inkling2Loop"):
        bad_config = helper.mini_config(depth=0, max_model_len=4096)
        bad_config.model_config.hf_config.architectures = ["Other"]
        admission(module, bad_config, helper.fake_kv_cache_config(helper.layout_config(depth=0)), tmp_path)
    # Foreign Nano layouts cannot be admitted as Mini.
    nano_layout = contract.nano_contract(
        depth=0, model_name=helper.MODEL, build_identity="build-a", model_identity="rev-1"
    )
    foreign_groups = [
        NS(
            kv_cache_specs={state.layer: helper.fake_spec(state) for state in group.states},
            layer_names=list(group.layers),
            manager_cls=type(group.manager, (), {}),
            manager_config=NS(params=helper.FullParams()),
            prefix_cacheable=group.prefix_cacheable,
            block_size=group.block_size,
            page_size_bytes=group.page_bytes,
        )
        for group in nano_layout.groups
    ]
    bad_kv = NS(
        **{
            **vars(helper.fake_kv_cache_config(layout)),
            "kv_cache_groups": foreign_groups,
        }
    )
    with pytest.raises(contract.MooncakeContractError):
        admission(module, config, bad_kv, tmp_path)


def _live_connector(module, tmp_path, monkeypatch, depth=7, max_model_len=262928):
    config = helper.mini_config(depth=depth, max_model_len=max_model_len)
    layout = helper.layout_config(depth=depth, max_model_len=max_model_len)
    kv = helper.fake_kv_cache_config(layout)
    env = {
        contract.ENV_FLAG: "1",
        contract.STORE_CONFIG_ENV: str(store_config(tmp_path)),
    }
    store = ModuleType("mooncake.store")
    store.MooncakeDistributedStore = object
    store.ReplicateConfig = object
    monkeypatch.setitem(sys.modules, "mooncake", NS(store=store))
    monkeypatch.setitem(sys.modules, "mooncake.store", store)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_project_build_identity", lambda: "build-a")
    connector = module.CDNA2MooncakeStoreConnector(config, "SCHEDULER", kv)
    return connector, config, layout


def test_mini_wrapper_hashes_metrics_and_failure_paths(connector_module, tmp_path, monkeypatch):
    module = connector_module
    connector, config, layout = _live_connector(module, tmp_path, monkeypatch)
    assert connector.vllm_config is config and connector.lookup_calls == 0
    assert connector._contract.family == "mini"
    request = helper.fake_request(layout)
    connector.lookup_result = (layout.block_size, False)
    connector.on_new_request(request)
    assert connector.on_new_request_calls == 1
    assert connector.get_num_new_matched_tokens(request, 0) == (layout.block_size, False)
    stats = connector.get_kv_connector_stats()
    assert {"contract_validation", "contract_lookup"} <= set(stats.data)
    assert stats.data["contract_lookup"][0]["status"] == "hit"
    assert connector.get_kv_connector_stats() is None

    bad = helper.fake_request(layout, tamper=True)
    with pytest.raises(contract.MooncakeContractError, match="mismatch"):
        connector.on_new_request(bad)
    with pytest.raises(contract.MooncakeContractError, match="mismatch"):
        connector.get_num_new_matched_tokens(bad, 0)
    stats = connector.get_kv_connector_stats()
    assert stats.data["contract_validation"][0]["status"] == "error"
    assert stats.data["contract_lookup"][0]["status"] == "error"
    assert stats.data["contract_validation"][0]["num_failed_keys"] == 1
    assert stats.data["contract_lookup"][0]["num_failed_keys"] == 1

    for name in ("lora_request", "prompt_embeds"):
        with pytest.raises(contract.MooncakeContractError, match=name):
            connector.on_new_request(helper.fake_request(layout, **{name: object()}))
    with pytest.raises(contract.MooncakeContractError, match="multimodal"):
        connector.on_new_request(helper.fake_request(layout, mm_features=[object()]))
    with pytest.raises(contract.MooncakeContractError, match="cache_salt"):
        connector.on_new_request(helper.fake_request(layout, cache_salt="salt"))
    stats = connector.get_kv_connector_stats()
    assert stats.data["contract_validation"][0]["status"] == "error"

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
                    "num_bytes": contract.MINI_PAGE_BYTES,
                    "status": "ok",
                    "num_failed_keys": 0,
                }
            ]
        }
    )
    connector.worker_stats = worker
    combined = connector.get_kv_connector_stats()
    assert set(combined.data) == {"load_get", "contract_validation", "contract_lookup"}
    assert combined.data["load_get"][0]["num_bytes"] == contract.MINI_PAGE_BYTES


def test_mini_wrapper_target_only_default_off_and_missing_backend(connector_module, tmp_path, monkeypatch):
    module = connector_module
    config = helper.mini_config(depth=0, max_model_len=4096)
    layout = helper.layout_config(depth=0, max_model_len=4096)
    kv = helper.fake_kv_cache_config(layout)
    monkeypatch.delenv(contract.ENV_FLAG, raising=False)
    with pytest.raises(contract.MooncakeContractError, match="required"):
        module.CDNA2MooncakeStoreConnector(config, "SCHEDULER", kv)
    assert "cache_prefix" not in config.kv_transfer_config.kv_connector_extra_config
    for key, value in {
        contract.ENV_FLAG: "1",
        contract.STORE_CONFIG_ENV: str(store_config(tmp_path)),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_project_build_identity", lambda: "build-a")
    monkeypatch.delitem(sys.modules, "mooncake.store", raising=False)
    monkeypatch.delitem(sys.modules, "mooncake", raising=False)
    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        module.CDNA2MooncakeStoreConnector(config, "WORKER", kv)
