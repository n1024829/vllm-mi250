"""CPU contract tests for Mini direct P/D and combined MultiConnector integration."""

import importlib
import json
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from tests.helpers import mini_mooncake as helper
from vllm_cdna2 import mooncake as contract


def transfer_pd(role="kv_producer", extra=None, **overrides):
    values = dict(
        kv_connector="MooncakeConnector",
        kv_role=role,
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
        kv_connector_extra_config={} if extra is None else extra,
    )
    values.update(overrides)
    return NS(**values)


def transfer_store(role="kv_both", extra=None, **overrides):
    values = dict(
        kv_connector=contract.CONNECTOR_NAME,
        kv_role=role,
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
        kv_connector_extra_config=({"namespace": "tenant-a"} if extra is None else extra),
    )
    values.update(overrides)
    return NS(**values)


def transfer_multi(
    role="kv_producer",
    *,
    child0_role=None,
    store_role=None,
    store_extra=None,
    pd_extra=None,
    extra=None,
    **overrides,
):
    child0_role = child0_role or role
    if store_role is None:
        store_role = "kv_both" if role == "kv_producer" else "kv_consumer"
    store_extra = {"namespace": "tenant-a"} if store_extra is None else store_extra
    connectors = [
        {
            "kv_connector": "MooncakeConnector",
            "kv_role": child0_role,
            "kv_connector_extra_config": {} if pd_extra is None else pd_extra,
        },
        {
            "kv_connector": contract.CONNECTOR_NAME,
            "kv_role": store_role,
            "kv_connector_extra_config": store_extra,
        },
    ]
    values = dict(
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
        kv_connector_extra_config={"connectors": connectors} if extra is None else extra,
    )
    values.update(overrides)
    return NS(**values)


def mini_config(transfer, *, depth=7, max_model_len=4096, shared_profile=False, **overrides):
    config = helper.mini_config(depth=depth, max_model_len=max_model_len, shared_profile=shared_profile)
    config.kv_transfer_config = transfer
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_mini_direct_config_contract_roles_timeouts_lease_and_errors():
    env = {
        contract.PD_BOOTSTRAP_PORT_ENV: "9001",
        contract.PD_TRANSFER_TIMEOUT_ENV: "12.5",
        contract.PD_ABORT_TIMEOUT_ENV: "600",
    }
    config = mini_config(
        transfer_pd(
            "kv_producer",
            extra={
                "kv_lease_duration": "90",
                "num_workers": 4,
                "mooncake_protocol": "rdma",
                "device_name": "mlx5_0",
            },
            engine_id="mini-engine-p",
        )
    )
    settings = contract.validate_mini_model_config(config, env=env)
    assert settings.mode == "pd"
    assert settings.role == "kv_producer"
    assert settings.engine_id == "mini-engine-p"
    assert settings.namespace is None
    assert settings.pd.role == "kv_producer"
    assert settings.pd.bootstrap_port == 9001
    assert settings.pd.connector_timeout == 12.5
    assert settings.pd.abort_request_timeout == 600
    assert settings.pd.kv_lease_duration == 90.0
    assert settings.pd.num_workers == 4
    assert settings.pd.mooncake_protocol == "rdma"
    assert settings.pd.device_name == "mlx5_0"

    consumer = contract.validate_mini_model_config(mini_config(transfer_pd("kv_consumer")), env={})
    assert consumer.mode == "pd" and consumer.pd.role == "kv_consumer"
    defaults = contract.validate_mini_model_config(mini_config(transfer_pd()), env={})
    assert defaults.pd.bootstrap_port == contract.DEFAULT_BOOTSTRAP_PORT
    assert defaults.pd.connector_timeout == contract.DEFAULT_CONNECTOR_TIMEOUT
    assert defaults.pd.abort_request_timeout == contract.DEFAULT_ABORT_REQUEST_TIMEOUT
    assert defaults.pd.num_workers == 10
    address = contract.validate_mini_model_config(
        mini_config(transfer_pd(extra={"bootstrap_server_address": "[2001:db8::1]:9100"})),
        env={contract.PD_BOOTSTRAP_PORT_ENV: "9001"},
    )
    assert address.pd.bootstrap_server_address == "[2001:db8::1]:9100"
    assert address.pd.bootstrap_port == 9100

    for transfer, error in (
        (transfer_pd("kv_both"), "kv_role"),
        (transfer_pd("bad"), "kv_role"),
        (transfer_pd(kv_connector_module_path="other.module"), "upstream module"),
        (transfer_pd(kv_load_failure_policy="ignore"), "kv_load_failure_policy"),
        (transfer_pd(extra={"namespace": "tenant-a"}), "Unsupported MooncakeConnector"),
        (transfer_pd(extra={"bootstrap_server_address": "host"}), "host:port"),
        (transfer_pd(extra={"bootstrap_server_address": "host:0"}), "host:port"),
        (transfer_pd(extra={"kv_lease_duration": 0}), "positive finite"),
        (transfer_pd(extra={"kv_lease_duration": True}), "positive finite"),
        (transfer_pd(extra={"num_workers": 0}), "num_workers"),
        (transfer_pd(extra={"mooncake_protocol": "nvlink"}), "mooncake_protocol"),
        (transfer_pd(extra={"device_name": 3}), "device_name"),
        (transfer_pd(engine_id="bad engine"), "engine_id"),
        (transfer_pd(engine_id=""), "engine_id"),
        (transfer_pd(engine_id="x" * 129), "engine_id"),
    ):
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_mini_model_config(mini_config(transfer), env={})
    explicit_none = transfer_pd()
    explicit_none.kv_connector_extra_config = None
    with pytest.raises(contract.MooncakeContractError, match="mapping"):
        contract.validate_mini_model_config(mini_config(explicit_none), env={})
    non_mapping = transfer_pd()
    non_mapping.kv_connector_extra_config = []
    with pytest.raises(contract.MooncakeContractError, match="mapping"):
        contract.validate_mini_model_config(mini_config(non_mapping), env={})
    for env_values in (
        {contract.PD_BOOTSTRAP_PORT_ENV: "0"},
        {contract.PD_BOOTSTRAP_PORT_ENV: "65536"},
        {contract.PD_BOOTSTRAP_PORT_ENV: "abc"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "0"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "nan"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "inf"},
        {contract.PD_ABORT_TIMEOUT_ENV: "0"},
        {contract.PD_ABORT_TIMEOUT_ENV: "30.5"},
    ):
        with pytest.raises(contract.MooncakeContractError):
            contract.validate_mini_model_config(mini_config(transfer_pd()), env=env_values)


def test_mini_multi_config_contract_roles_order_store_and_breaker():
    for role, store_role in (
        ("kv_producer", "kv_both"),
        ("kv_producer", "kv_producer"),
        ("kv_consumer", "kv_consumer"),
    ):
        config = mini_config(
            transfer_multi(
                role,
                store_role=store_role,
                store_extra={
                    "namespace": "tenant-a",
                    "reuse_pd_transfer_engine": True,
                    "lookup_timeout_s": 0.25,
                    "save_decode_cache": True,
                },
                pd_extra={"kv_lease_duration": 120},
                engine_id="mini-multi-1",
            )
        )
        settings = contract.validate_mini_model_config(config, env={})
        assert settings.mode == "multi"
        assert settings.role == role
        assert settings.children == ("MooncakeConnector", contract.CONNECTOR_NAME)
        assert settings.store_role == store_role
        assert settings.reuse_pd_transfer_engine is True
        assert settings.namespace == "tenant-a"
        assert settings.engine_id == "mini-multi-1"
        assert settings.pd.role == role and settings.pd.engine_id == "mini-multi-1"
        assert settings.pd.kv_lease_duration == 120.0
        assert settings.store.lookup_timeout_s == 0.25
        assert settings.store.save_decode_cache is True
        assert contract.store_lookup_policy(settings) == {
            "lookup_timeout_s": 0.25,
            "failure_threshold": 3,
            "cooldown_s": 30.0,
            "probe_window_s": 0.25,
        }
    no_reuse = contract.validate_mini_model_config(mini_config(transfer_multi("kv_consumer")), env={})
    assert no_reuse.reuse_pd_transfer_engine is False
    assert no_reuse.store_role == "kv_consumer"

    def mutate(mutator):
        transfer = transfer_multi("kv_producer")
        mutator(transfer)
        return mini_config(transfer)

    cases = [
        (
            mutate(lambda t: t.kv_connector_extra_config["connectors"].reverse()),
            "child 0 must be MooncakeConnector",
        ),
        (
            mutate(lambda t: t.kv_connector_extra_config["connectors"].pop()),
            "exactly two ordered children",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"].append(
                    t.kv_connector_extra_config["connectors"][1].copy()
                )
            ),
            "exactly two ordered children",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][1].update(
                    kv_connector="MooncakeStoreConnector"
                )
            ),
            "child 1 must be CDNA2MooncakeStoreConnector",
        ),
        (
            mutate(lambda t: t.kv_connector_extra_config["connectors"][1].update(kv_role="kv_consumer")),
            "Store child kv_role",
        ),
        (
            mutate(lambda t: t.kv_connector_extra_config["connectors"][0].update(kv_role="kv_consumer")),
            "must match the top-level kv_role",
        ),
        (
            mutate(lambda t: t.kv_connector_extra_config["connectors"][0].update(engine_id="child-engine")),
            "child engine_id",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][0].update(kv_connector_extra_config=None)
            ),
            "mapping",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][0].update(kv_connector_extra_config=[])
            ),
            "mapping",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][1].update(kv_load_failure_policy="fail")
            ),
            "Unsupported MultiConnector child config",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].update(
                    reuse_pd_transfer_engine="yes"
                )
            ),
            "reuse_pd_transfer_engine must be a boolean",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].update(
                    lookup_timeout_s=0
                )
            ),
            "lookup_timeout_s",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].pop(
                    "namespace"
                )
            ),
            "namespace is required",
        ),
        (
            mutate(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].update(
                    store_tp_size=2
                )
            ),
            "Unsupported Mooncake connector option",
        ),
        (
            mutate(lambda t: t.kv_connector_extra_config.update(namespace="tenant-a")),
            "Unsupported MultiConnector config",
        ),
        (
            mutate(lambda t: t.kv_connector_extra_config.pop("connectors")),
            "exactly two ordered children",
        ),
        (
            mutate(lambda t: setattr(t, "kv_connector_module_path", "other.module")),
            "upstream module",
        ),
        (
            mutate(lambda t: setattr(t, "kv_role", "kv_both")),
            "kv_role",
        ),
        (
            mutate(lambda t: setattr(t, "kv_load_failure_policy", "ignore")),
            "kv_load_failure_policy",
        ),
        (
            mutate(lambda t: setattr(t, "engine_id", "bad engine")),
            "engine_id",
        ),
    ]
    for config, error in cases:
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_mini_model_config(config, env={})


def test_mini_store_only_contract_behavior_and_standalone_reuse():
    config = mini_config(transfer_store(extra={"namespace": "tenant-a"}))
    settings = contract.validate_mini_model_config(config)
    assert settings.mode == "store"
    assert settings.store.namespace == "tenant-a"
    assert settings.namespace == "tenant-a"
    assert settings.store.lookup_policy()["failure_threshold"] == 3
    assert settings.store.lookup_policy()["cooldown_s"] == 30.0
    bad = mini_config(transfer_store(extra={"namespace": "tenant-a", "reuse_pd_transfer_engine": True}))
    with pytest.raises(contract.MooncakeContractError, match="reuse_pd_transfer_engine"):
        contract.validate_mini_model_config(bad)
    child = contract.validate_mini_model_config(
        bad,
        allow_reuse_pd_transfer_engine=True,
    )
    assert child.mode == "store" and child.reuse_pd_transfer_engine is True
    for transfer, error in (
        (transfer_store("bad"), "kv_role"),
        (transfer_store(kv_connector_module_path="other.module"), "kv_connector_module_path"),
        (transfer_store(kv_load_failure_policy="ignore"), "kv_load_failure_policy"),
        (transfer_store(extra={}), "namespace is required"),
        (transfer_store(extra={"namespace": "auto"}), "explicit"),
        (transfer_store(extra={"namespace": "tenant-a", "lookup_timeout_s": 0}), "lookup_timeout_s"),
        (transfer_store(extra={"namespace": "tenant-a", "unknown": True}), "Unsupported"),
    ):
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_mini_model_config(mini_config(transfer))


def test_mini_proxy_contract_shared_with_nano():
    prefill = contract.proxy_request_kv_transfer_params("prefill", "req-mini-1")
    contract.validate_proxy_kv_transfer_params(prefill, "prefill", request_id="req-mini-1")
    decode = contract.proxy_request_kv_transfer_params(
        "decode",
        "req-mini-1",
        bootstrap_addr="192.0.2.10:8998",
        engine_id="mini-engine-p",
    )
    contract.validate_proxy_kv_transfer_params(
        decode,
        "decode",
        request_id="req-mini-1",
        bootstrap_addr="192.0.2.10:8998",
        engine_id="mini-engine-p",
    )
    assert prefill["transfer_id"] == "xfer-req-mini-1"


def test_mini_dspark_interface_and_motion_are_gated():
    base = helper.mini_config(depth=7, max_model_len=4096)
    spec = base.speculative_config
    for mutate, error in (
        (lambda c: setattr(c, "num_lookahead_tokens", 7), "num_lookahead_tokens"),
        (lambda c: setattr(c, "num_prefill_lookahead_tokens", 0), "num_prefill_lookahead_tokens"),
        (lambda c: delattr(c.speculative_config, "speculator_config"), "speculator_config"),
        (
            lambda c: setattr(c.speculative_config.speculator_config, "projects_context_kv", False),
            "projects_context_kv",
        ),
        (
            lambda c: setattr(c.speculative_config.speculator_config, "projects_context_kv", None),
            "projects_context_kv",
        ),
        (
            lambda c: setattr(c.speculative_config.speculator_config, "num_lookahead_tokens", 7),
            "lookahead",
        ),
        (
            lambda c: setattr(c.speculative_config.speculator_config, "num_scheduled_spec_tokens", 6),
            "num_scheduled_spec_tokens",
        ),
        (
            lambda c: setattr(c.speculative_config.speculator_config, "num_hash_lookahead_tokens", 1),
            "num_hash_lookahead_tokens",
        ),
        (
            lambda c: setattr(c.speculative_config.speculator_config, "num_prefill_lookahead_tokens", 0),
            "prefill lookahead",
        ),
        (
            lambda c: setattr(c.speculative_config.speculator_config, "draft_kv_depends_on_lookahead", True),
            "draft_kv_depends_on_lookahead",
        ),
    ):
        config = helper.mini_config(depth=7, max_model_len=4096)
        mutate(config)
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_mini_model_config(config, env={})
    target_only = helper.mini_config(depth=0, max_model_len=4096)
    target_only.num_lookahead_tokens = 1
    with pytest.raises(contract.MooncakeContractError, match="num_lookahead_tokens"):
        contract.validate_mini_model_config(target_only, env={})
    target_only = helper.mini_config(depth=0, max_model_len=4096)
    target_only.num_prefill_lookahead_tokens = 1
    with pytest.raises(contract.MooncakeContractError, match="num_prefill_lookahead_tokens"):
        contract.validate_mini_model_config(target_only, env={})
    # The official DSpark config is read-only validation input.
    assert spec.speculator_config.projects_context_kv is True
    assert spec.draft_model_config.quantization is None
    assert base.cache_config.cache_dtype == "bfloat16"


# Runtime admission fixtures for connector.py and pd.py. ------------------


class FakeStats:
    def __init__(self, data=None):
        self.data = data or {}

    def is_empty(self):
        return not self.data

    def aggregate(self, other):
        return self

    def reduce(self):
        return {}


class FakeStockConnector:
    def __init__(self, vllm_config, role, kv_cache_config=None):
        self.vllm_config = vllm_config
        self.role = role
        self.kv_cache_config = kv_cache_config
        self.connector_worker = NS(store_service=NS(put=lambda *a: None, get=lambda *a: None))

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        return None

    @classmethod
    def build_kv_connector_stats(cls, data=None):
        return FakeStats(data)

    @classmethod
    def build_prom_metrics(cls, *args, **kwargs):
        return None


FakeStockConnector.__name__ = "MooncakeStoreConnector"
FakeStockConnector.__qualname__ = "MooncakeStoreConnector"


def _attach_methods(cls, names):
    for name in names:
        if not hasattr(cls, name):
            setattr(cls, name, lambda self, *a, **k: None)


_attach_methods(
    FakeStockConnector,
    (
        "on_new_request",
        "get_num_new_matched_tokens",
        "update_state_after_alloc",
        "build_connector_meta",
        "get_kv_connector_stats",
        "reset_cache",
        "request_finished_all_groups",
        "register_kv_caches",
        "start_load_kv",
        "wait_for_save",
        "get_finished",
        "get_transfer_results",
    ),
)


class FakeUpstreamMooncakeConnector:
    init_calls = []

    def __init__(self, vllm_config, role, kv_cache_config=None):
        self.__class__.init_calls.append((vllm_config, role, kv_cache_config))
        self.vllm_config = vllm_config

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return None
        return None if getattr(model_config, "use_mla", False) else "LBHNC"


FakeUpstreamMooncakeConnector.__name__ = "MooncakeConnector"
_attach_methods(
    FakeUpstreamMooncakeConnector,
    (
        "__init__",
        "get_required_kvcache_layout",
        "kv_cache_access",
        "on_new_request",
        "get_num_new_matched_tokens",
        "update_state_after_alloc",
        "build_connector_meta",
        "request_finished",
        "request_finished_all_groups",
        "register_kv_caches",
        "unregister_kv_caches",
        "restore_kv_caches",
        "start_load_kv",
        "wait_for_save",
        "get_transfer_results",
        "get_finished",
        "get_kv_connector_stats",
        "build_kv_connector_stats",
        "build_prom_metrics",
        "supports_sleep_mode",
    ),
)


class FakeChildConnector:
    def __init__(self, config, role):
        self.config = config
        self.role = role
        self.lookup_result = (0, False)
        self.async_save = False
        self.transfer_params = None
        self.lookup_calls = []
        self.alloc_calls = []
        self.save_calls = []
        self.register_calls = []
        self.start_load_calls = 0
        self.wait_for_save_calls = 0

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.lookup_calls.append((request.request_id, num_computed_tokens))
        return self.lookup_result

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.alloc_calls.append((request.request_id, num_external_tokens, blocks))

    def request_finished_all_groups(self, request, block_ids):
        self.save_calls.append((request.request_id, block_ids))
        return self.async_save, self.transfer_params

    def register_kv_caches(self, kv_caches):
        self.register_calls.append(kv_caches)

    def start_load_kv(self, forward_context, **kwargs):
        self.start_load_calls += 1

    def wait_for_save(self):
        self.wait_for_save_calls += 1

    def get_transfer_results(self, finished_req_ids):
        return NS(finished_sending=set(), finished_recving=set(), failed_recving=set())


class FakeUpstreamMultiConnector:
    init_calls = []

    def __init__(self, vllm_config, role, kv_cache_config=None):
        self.__class__.init_calls.append((vllm_config, role, kv_cache_config))
        self.vllm_config = vllm_config
        connectors = vllm_config.kv_transfer_config.kv_connector_extra_config["connectors"]
        self._connectors = [FakeChildConnector(child, child["kv_role"]) for child in connectors]
        self._requests_to_connector = {}
        self._extra_async_saves = {}

    @property
    def sub_connectors(self):
        return list(self._connectors)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        to_return = (0, False)
        for index, child in enumerate(self._connectors):
            tokens, load_async = child.get_num_new_matched_tokens(request, num_computed_tokens)
            if tokens is None:
                return None, False
            if to_return[0] == 0 and tokens > 0:
                self._requests_to_connector[request.request_id] = index
                to_return = (tokens, load_async)
        return to_return

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        chosen = self._requests_to_connector.get(request.request_id, -1)
        for index, child in enumerate(self._connectors):
            child.update_state_after_alloc(
                request,
                blocks,
                num_external_tokens if index == chosen else 0,
            )

    def request_finished_all_groups(self, request, block_ids):
        async_saves = 0
        params = None
        for child in self._connectors:
            async_save, transfer_params = child.request_finished_all_groups(request, block_ids)
            if async_save:
                async_saves += 1
            if transfer_params is not None:
                params = {**(params or {}), **transfer_params}
        if async_saves > 1:
            self._extra_async_saves[request.request_id] = async_saves - 1
        self._requests_to_connector.pop(request.request_id, None)
        return async_saves > 0, params

    def register_kv_caches(self, kv_caches):
        for child in self._connectors:
            child.register_kv_caches(kv_caches)

    def start_load_kv(self, forward_context, **kwargs):
        for child in self._connectors:
            child.start_load_kv(forward_context, **kwargs)

    def wait_for_save(self):
        for child in self._connectors:
            child.wait_for_save()

    def get_transfer_results(self, finished_req_ids):
        result = NS(finished_sending=set(), finished_recving=set(), failed_recving=set())
        for child in self._connectors:
            result.finished_sending |= set()
            result.finished_recving |= set()
            result.failed_recving |= set()
        return result

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return None
        return None if getattr(model_config, "use_mla", False) else "LBHNC"


FakeUpstreamMultiConnector.__name__ = "MultiConnector"
_attach_methods(
    FakeUpstreamMultiConnector,
    (
        "__init__",
        "all_children_support_hma",
        "supports_lookahead_block_hashes",
        "kv_cache_access",
        "get_required_kvcache_layout",
        "get_num_new_matched_tokens",
        "update_state_after_alloc",
        "request_finished_all_groups",
        "bind_connector_metadata",
        "register_kv_caches",
        "start_load_kv",
        "wait_for_save",
        "get_transfer_results",
        "get_finished",
        "get_kv_connector_stats",
        "build_kv_connector_stats",
        "build_prom_metrics",
    ),
)


@pytest.fixture
def runtime_modules(monkeypatch):
    packages = [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake",
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store",
    ]
    for name in packages:
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    stock = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector")
    stock.MooncakeStoreConnector = FakeStockConnector
    monkeypatch.setitem(sys.modules, stock.__name__, stock)
    upstream_pd = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector")
    upstream_pd.MooncakeConnector = FakeUpstreamMooncakeConnector
    monkeypatch.setitem(sys.modules, upstream_pd.__name__, upstream_pd)
    upstream_multi = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.multi_connector")
    upstream_multi.MultiConnector = FakeUpstreamMultiConnector
    monkeypatch.setitem(sys.modules, upstream_multi.__name__, upstream_multi)
    mooncake_backend = ModuleType("mooncake")
    mooncake_backend.__path__ = []
    engine = ModuleType("mooncake.engine")
    engine.TransferEngine = object
    store = ModuleType("mooncake.store")
    store.MooncakeDistributedStore = object
    store.ReplicateConfig = object
    mooncake_backend.engine = engine
    mooncake_backend.store = store
    for module in (mooncake_backend, engine, store):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delitem(sys.modules, "vllm_cdna2.mooncake.connector", raising=False)
    monkeypatch.delitem(sys.modules, "vllm_cdna2.mooncake.pd", raising=False)
    connector = importlib.import_module("vllm_cdna2.mooncake.connector")
    monkeypatch.setattr(connector, "_project_build_identity", lambda: "test-build")
    pd = importlib.import_module("vllm_cdna2.mooncake.pd")
    try:
        yield connector, pd
    finally:
        sys.modules.pop("vllm_cdna2.mooncake.connector", None)
        sys.modules.pop("vllm_cdna2.mooncake.pd", None)


def runtime_config(
    tmp_path,
    transfer,
    *,
    depth=7,
    max_model_len=4096,
    shared_profile=False,
):
    config = helper.mini_config(
        depth=depth,
        max_model_len=max_model_len,
        shared_profile=shared_profile,
    )
    config.kv_transfer_config = transfer
    layout = helper.layout_config(
        depth=depth,
        max_model_len=max_model_len,
        user_build="test-build",
    )
    kv_cache_config = helper.fake_kv_cache_config(layout)
    store_path = tmp_path / "mooncake.json"
    if not store_path.exists():
        store_path.write_text(json.dumps({"protocol": "rdma", "metadata_server": "192.0.2.1:2379"}))
    env = {
        contract.ENV_FLAG: "1",
        contract.STORE_CONFIG_ENV: str(store_path),
    }
    return config, kv_cache_config, env, layout


def test_mini_layout_preference_preserves_contract_layout(runtime_modules):
    _connector, pd = runtime_modules
    mini = NS(model_config=NS(use_mla=False, hf_config=NS(model_type="inkling2_loop")))
    nano = NS(model_config=NS(use_mla=False, hf_config=NS(model_type="cdna2_nano")))
    assert pd.CDNA2MooncakeConnector.get_required_kvcache_layout(mini) == contract.MINI_LAYOUT == "LBNHC"
    assert pd.CDNA2MultiConnector.get_required_kvcache_layout(mini) == "LBNHC"
    assert pd.CDNA2MooncakeConnector.get_required_kvcache_layout(nano) == "LBHNC"
    assert pd.CDNA2MultiConnector.get_required_kvcache_layout(nano) == "LBHNC"


@pytest.mark.parametrize(
    "depth,role,max_model_len,shared",
    [
        (0, "kv_producer", 4096, False),
        (7, "kv_producer", 4096, False),
        (7, "kv_consumer", 4096, False),
        (7, "kv_producer", 262928, False),
        (7, "kv_consumer", 262928, True),
    ],
)
def test_runtime_mini_direct_pd_admission_and_guarded_wrapper(
    tmp_path, runtime_modules, depth, role, max_model_len, shared, monkeypatch
):
    connector, pd = runtime_modules
    transfer = transfer_pd(
        role,
        extra={"kv_lease_duration": 60, "mooncake_protocol": "rdma", "device_name": "mlx5_0"},
        engine_id="mini-p",
    )
    config, kv_cache_config, env, layout = runtime_config(
        tmp_path, transfer, depth=depth, max_model_len=max_model_len, shared_profile=shared
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    auth = connector.admit_pd_connector(
        config,
        "SCHEDULER",
        kv_cache_config,
        env=env,
        engine_loader=lambda name: NS(TransferEngine=object),
        build_identity="test-build",
    )
    assert auth.layout == layout
    assert auth.layout.kv_cache_layout == "LBNHC"
    assert auth.settings.role == role
    assert auth.settings.engine_id == "mini-p"
    assert auth.settings.kv_lease_duration == 60.0
    assert auth.settings.mooncake_protocol == "rdma"
    assert auth.settings.device_name == "mlx5_0"
    assert auth.settings.bootstrap_port == contract.DEFAULT_BOOTSTRAP_PORT
    with pytest.raises(contract.MooncakeContractError, match="required"):
        connector.admit_pd_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env={},
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        connector.admit_pd_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            engine_loader=lambda name: (_ for _ in ()).throw(ImportError(name)),
            build_identity="test-build",
        )
    with pytest.raises(contract.MooncakeContractError, match="role"):
        connector.admit_pd_connector(
            config,
            "observer",
            kv_cache_config,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    multi_config, multi_kv, multi_env, _ = runtime_config(
        tmp_path,
        transfer_multi("kv_producer"),
        depth=depth,
        max_model_len=max_model_len,
        shared_profile=shared,
    )
    with pytest.raises(contract.MooncakeContractError, match="Expected pd Mini"):
        connector.admit_pd_connector(
            multi_config,
            "SCHEDULER",
            multi_kv,
            env=multi_env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    FakeUpstreamMooncakeConnector.init_calls.clear()
    wrapper = pd.CDNA2MooncakeConnector(config, "SCHEDULER", kv_cache_config)
    assert isinstance(wrapper, FakeUpstreamMooncakeConnector)
    assert len(FakeUpstreamMooncakeConnector.init_calls) == 1
    bad = runtime_config(
        tmp_path, transfer_pd("kv_both"), depth=depth, max_model_len=max_model_len, shared_profile=shared
    )[0]
    FakeUpstreamMooncakeConnector.init_calls.clear()
    with pytest.raises(contract.MooncakeContractError, match="kv_role"):
        pd.CDNA2MooncakeConnector(bad, "SCHEDULER", kv_cache_config)
    assert FakeUpstreamMooncakeConnector.init_calls == []


@pytest.mark.parametrize(
    "depth,max_model_len,shared,role,store_role",
    [
        (0, 4096, False, "kv_producer", "kv_both"),
        (7, 4096, False, "kv_producer", "kv_both"),
        (7, 4096, False, "kv_consumer", "kv_consumer"),
        (7, 262928, False, "kv_producer", "kv_producer"),
        (7, 262928, True, "kv_consumer", "kv_consumer"),
    ],
)
def test_runtime_mini_multi_admission_and_guarded_wrapper(
    tmp_path, runtime_modules, depth, max_model_len, shared, role, store_role, monkeypatch
):
    connector, pd = runtime_modules
    transfer = transfer_multi(
        role,
        store_role=store_role,
        store_extra={
            "namespace": "tenant-a",
            "reuse_pd_transfer_engine": True,
            "lookup_timeout_s": 0.75,
        },
        engine_id="mini-multi",
    )
    config, kv_cache_config, env, layout = runtime_config(
        tmp_path, transfer, depth=depth, max_model_len=max_model_len, shared_profile=shared
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    auth = connector.admit_multi_connector(
        config,
        "SCHEDULER",
        kv_cache_config,
        env=env,
        backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
        engine_loader=lambda name: NS(TransferEngine=object),
        build_identity="test-build",
    )
    effective = contract.effective_namespace(layout, "tenant-a")
    assert auth.layout == layout
    assert auth.layout.kv_cache_layout == "LBNHC"
    assert auth.effective_namespace == effective
    assert auth.settings.children == ("MooncakeConnector", contract.CONNECTOR_NAME)
    assert auth.settings.store_role == store_role
    assert auth.settings.reuse_pd_transfer_engine is True
    assert auth.store_settings.lookup_policy() == {
        "lookup_timeout_s": 0.75,
        "failure_threshold": 3,
        "cooldown_s": 30.0,
        "probe_window_s": 0.75,
    }
    store_extra = config.kv_transfer_config.kv_connector_extra_config["connectors"][1][
        "kv_connector_extra_config"
    ]
    assert store_extra["cache_prefix"] == effective
    connector.admit_multi_connector(
        config,
        "SCHEDULER",
        kv_cache_config,
        env=env,
        backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
        engine_loader=lambda name: NS(TransferEngine=object),
        build_identity="test-build",
    )
    store_extra["cache_prefix"] = "wrong"
    with pytest.raises(contract.MooncakeContractError, match="derived"):
        connector.admit_multi_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )

    child_config = NS(
        **{
            **vars(config),
            "kv_transfer_config": NS(
                kv_connector=contract.CONNECTOR_NAME,
                kv_role=store_role,
                kv_connector_module_path=None,
                kv_load_failure_policy="fail",
                kv_connector_extra_config={**store_extra, "cache_prefix": effective},
            ),
        }
    )
    with pytest.raises(contract.MooncakeContractError, match="reuse_pd_transfer_engine"):
        connector.admit_connector(
            child_config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            build_identity="test-build",
        )
    with connector.multi_store_child_context():
        child_auth = connector.admit_connector(
            child_config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            build_identity="test-build",
        )
    assert child_auth.layout == layout
    assert child_auth.effective_namespace == effective
    assert child_auth.settings.reuse_pd_transfer_engine is True

    for loader_name, kwargs in (
        ("backend_loader", {"backend_loader": lambda name: (_ for _ in ()).throw(ImportError(name))}),
        ("engine_loader", {"engine_loader": lambda name: (_ for _ in ()).throw(ImportError(name))}),
    ):
        values = dict(
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
        values.update(kwargs)
        with pytest.raises(contract.MooncakeContractError, match="not importable"):
            connector.admit_multi_connector(config, "SCHEDULER", kv_cache_config, **values)
    missing_store_env = {contract.ENV_FLAG: "1", contract.STORE_CONFIG_ENV: str(tmp_path / "missing")}
    with pytest.raises(contract.MooncakeContractError, match="readable file"):
        connector.admit_multi_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env=missing_store_env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )

    reversed_config = runtime_config(
        tmp_path,
        transfer_multi(role, store_role=store_role),
        depth=depth,
        max_model_len=max_model_len,
        shared_profile=shared,
    )[0]
    reversed_config.kv_transfer_config.kv_connector_extra_config["connectors"].reverse()
    with pytest.raises(contract.MooncakeContractError, match="child 0"):
        connector.admit_multi_connector(
            reversed_config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    child_engine_config = runtime_config(
        tmp_path,
        transfer_multi(role, store_role=store_role),
        depth=depth,
        max_model_len=max_model_len,
        shared_profile=shared,
    )[0]
    child_engine_config.kv_transfer_config.kv_connector_extra_config["connectors"][0]["engine_id"] = "child"
    with pytest.raises(contract.MooncakeContractError, match="child engine_id"):
        connector.admit_multi_connector(
            child_engine_config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )

    valid_config = runtime_config(
        tmp_path,
        transfer_multi(role, store_role=store_role),
        depth=depth,
        max_model_len=max_model_len,
        shared_profile=shared,
    )
    FakeUpstreamMultiConnector.init_calls.clear()
    wrapper = pd.CDNA2MultiConnector(valid_config[0], "SCHEDULER", valid_config[1])
    assert isinstance(wrapper, FakeUpstreamMultiConnector)
    assert len(FakeUpstreamMultiConnector.init_calls) == 1
    FakeUpstreamMultiConnector.init_calls.clear()
    with pytest.raises(contract.MooncakeContractError, match="child 0"):
        pd.CDNA2MultiConnector(reversed_config, "SCHEDULER", kv_cache_config)
    assert FakeUpstreamMultiConnector.init_calls == []


def test_mini_multi_first_child_load_and_both_children_save(tmp_path, runtime_modules, monkeypatch):
    connector, pd = runtime_modules
    config, kv_cache_config, env, layout = runtime_config(
        tmp_path,
        transfer_multi(
            "kv_producer",
            store_extra={
                "namespace": "tenant-a",
                "reuse_pd_transfer_engine": True,
                "save_decode_cache": True,
            },
            pd_extra={"kv_lease_duration": 120},
            engine_id="mini-multi-first",
        ),
        depth=7,
        max_model_len=4096,
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runtime = pd.CDNA2MultiConnector(config, "SCHEDULER", kv_cache_config)
    assert [type(child) for child in runtime.sub_connectors] == [FakeChildConnector, FakeChildConnector]
    pd_child, store_child = runtime.sub_connectors
    assert pd_child.config["kv_connector"] == "MooncakeConnector"
    assert pd_child.config["kv_role"] == "kv_producer"
    assert pd_child.config["kv_connector_extra_config"]["kv_lease_duration"] == 120
    assert store_child.config["kv_connector"] == contract.CONNECTOR_NAME
    assert store_child.config["kv_role"] == "kv_both"
    effective = contract.effective_namespace(layout, "tenant-a")
    assert store_child.config["kv_connector_extra_config"]["cache_prefix"] == effective
    assert store_child.config["kv_connector_extra_config"]["reuse_pd_transfer_engine"] is True
    request = NS(request_id="mini-req-1")
    pd_child.lookup_result = (1024, True)
    store_child.lookup_result = (512, False)
    assert runtime.get_num_new_matched_tokens(request, 0) == (1024, True)
    blocks = NS()
    runtime.update_state_after_alloc(request, blocks, 1024)
    assert pd_child.alloc_calls == [("mini-req-1", 1024, blocks)]
    assert store_child.alloc_calls == [("mini-req-1", 0, blocks)]
    pd_child.async_save = True
    store_child.async_save = True
    pd_child.transfer_params = {"pd": "direct-mini"}
    store_child.transfer_params = {"store": "saved-mini"}
    finished = runtime.request_finished_all_groups(request, ([1], [2]))
    assert finished == (True, {"pd": "direct-mini", "store": "saved-mini"})
    assert len(pd_child.save_calls) == 1 and len(store_child.save_calls) == 1
    assert runtime._extra_async_saves == {"mini-req-1": 1}
    runtime.register_kv_caches({"layer": object()})
    runtime.start_load_kv(NS())
    runtime.wait_for_save()
    assert len(pd_child.register_calls) == len(store_child.register_calls) == 1
    assert pd_child.start_load_calls == store_child.start_load_calls == 1
    assert pd_child.wait_for_save_calls == store_child.wait_for_save_calls == 1
    request2 = NS(request_id="mini-req-2")
    pd_child.lookup_result = (0, False)
    store_child.lookup_result = (512, True)
    assert runtime.get_num_new_matched_tokens(request2, 0) == (512, True)
    assert runtime._requests_to_connector["mini-req-2"] == 1
    runtime.update_state_after_alloc(request2, blocks, 512)
    assert pd_child.alloc_calls[-1] == ("mini-req-2", 0, blocks)
    assert store_child.alloc_calls[-1] == ("mini-req-2", 512, blocks)
    request3 = NS(request_id="mini-req-3")
    pd_child.lookup_result = (None, False)
    assert runtime.get_num_new_matched_tokens(request3, 0) == (None, False)
    assert "mini-req-3" not in runtime._requests_to_connector


def test_mini_admission_rejects_unsupported_state_layout_and_interfaces(
    tmp_path, runtime_modules, monkeypatch
):
    connector, pd = runtime_modules
    base, kv_base, env, layout = runtime_config(tmp_path, transfer_pd("kv_producer"))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # Wrong resolved layout (upstream LBHNC preference) fails closed.
    bad_layout = helper.mini_config(depth=7, max_model_len=4096)
    bad_layout.kv_transfer_config = transfer_pd("kv_producer")
    bad_layout.cache_config.get_resolved_kv_cache_layout = lambda: NS(name="LBHNC")
    with pytest.raises(contract.MooncakeContractError, match="layout"):
        connector.admit_pd_connector(
            bad_layout,
            "SCHEDULER",
            kv_base,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    # Target-only layout cannot satisfy a DSpark config, and vice versa.
    target_layout = helper.layout_config(depth=0, max_model_len=4096, user_build="test-build")
    target_kv = helper.fake_kv_cache_config(target_layout)
    with pytest.raises(contract.MooncakeContractError):
        connector.admit_pd_connector(
            base,
            "SCHEDULER",
            target_kv,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    target_config = helper.mini_config(depth=0, max_model_len=4096)
    target_config.kv_transfer_config = transfer_pd("kv_producer")
    with pytest.raises(contract.MooncakeContractError):
        connector.admit_pd_connector(
            target_config,
            "SCHEDULER",
            kv_base,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    # Mutated DSpark draft state/options/layers fail closed.
    groups = helper.fake_groups(layout)
    mixed = groups[11]
    target_only_states = {
        k: v for k, v in mixed.kv_cache_specs.items() if k != contract.MINI_DRAFT_LAYER_NAMES[1]
    }
    mixed.kv_cache_specs = target_only_states
    mixed.layer_names = [name for name in mixed.layer_names if name != contract.MINI_DRAFT_LAYER_NAMES[1]]
    mixed.page_size_bytes = 8 * contract.MINI_PAGE_BYTES
    bad_kv = NS(**{**vars(kv_base), "kv_cache_groups": groups})
    with pytest.raises(contract.MooncakeContractError):
        connector.admit_pd_connector(
            base,
            "SCHEDULER",
            bad_kv,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    groups = helper.fake_groups(layout)
    groups[12].manager_config.params = helper.DFlashParams(
        sliding_window=1024,
        num_speculative_tokens=7,
        max_in_flight_steps=1,
        num_lookahead_tokens=8,
    )
    bad_kv = NS(**{**vars(kv_base), "kv_cache_groups": groups})
    with pytest.raises(contract.MooncakeContractError, match="manager options"):
        connector.admit_pd_connector(
            base,
            "SCHEDULER",
            bad_kv,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    groups = helper.fake_groups(layout)
    groups[12].manager_cls = type("SlidingWindowManager", (), {})
    bad_kv = NS(**{**vars(kv_base), "kv_cache_groups": groups})
    with pytest.raises(contract.MooncakeContractError, match="manager"):
        connector.admit_pd_connector(
            base,
            "SCHEDULER",
            bad_kv,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    # Missing/incompatible upstream interfaces fail closed before construction.
    with pytest.raises(RuntimeError, match="missing"):
        bad_pd = type(
            "MooncakeConnector",
            (),
            {"__init__": lambda self, a, b, kv_cache_config=None: None},
        )
        pd.require_pd_interfaces(bad_pd, FakeUpstreamMultiConnector)
    with pytest.raises(RuntimeError, match="Unexpected"):
        pd.require_pd_interfaces(type("Other", (), {}), FakeUpstreamMultiConnector)
    with pytest.raises(RuntimeError, match="missing"):
        bad_multi = type(
            "MultiConnector",
            (),
            {"__init__": lambda self, a, b, kv_cache_config=None: None},
        )
        pd.require_pd_interfaces(FakeUpstreamMooncakeConnector, bad_multi)
    # Mini profile/speculation errors fail at model admission before upstream.
    bad = helper.mini_config(depth=7, max_model_len=4096)
    bad.speculative_config.method = "mtp"
    bad.kv_transfer_config = transfer_pd("kv_producer")
    FakeUpstreamMooncakeConnector.init_calls.clear()
    with pytest.raises(contract.MooncakeContractError, match="DSpark"):
        pd.CDNA2MooncakeConnector(bad, "SCHEDULER", kv_base)
    assert FakeUpstreamMooncakeConnector.init_calls == []
    bad = helper.mini_config(depth=7, max_model_len=262928)
    bad.cache_config.enable_prefix_caching = False
    bad.kv_transfer_config = transfer_multi("kv_producer")
    with pytest.raises(contract.MooncakeContractError, match="prefix caching enabled"):
        connector.admit_multi_connector(
            bad,
            "SCHEDULER",
            helper.fake_kv_cache_config(
                helper.layout_config(depth=7, max_model_len=262928, user_build="test-build")
            ),
            env=env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )


def test_mini_tp1_only_heterogeneous_pd_fails_closed():
    same = mini_config(transfer_pd("kv_producer", extra={"peer_tp_size": 1}), depth=0)
    assert contract.validate_mini_model_config(same, env={}).pd.peer_tp_size == 1
    same_multi = mini_config(transfer_multi("kv_producer", pd_extra={"peer_tp_size": 1}), depth=0)
    assert contract.validate_mini_model_config(same_multi, env={}).mode == "multi"
    for peer in (2, 3):
        bad = mini_config(transfer_pd("kv_producer", extra={"peer_tp_size": peer}), depth=0)
        with pytest.raises(contract.MooncakeContractError, match="Mini P/D supports TP1 only"):
            contract.validate_mini_model_config(bad, env={})
    bad_multi = mini_config(transfer_multi("kv_producer", pd_extra={"peer_tp_size": 2}), depth=0)
    with pytest.raises(contract.MooncakeContractError, match="Mini P/D supports TP1 only"):
        contract.validate_mini_model_config(bad_multi, env={})
    bad_local = mini_config(transfer_pd("kv_producer", extra={"peer_tp_size": 1}), depth=0)
    bad_local.parallel_config.tensor_parallel_size = 2
    with pytest.raises(contract.MooncakeContractError, match="TP1"):
        contract.validate_mini_model_config(bad_local, env={})
