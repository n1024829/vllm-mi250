"""CPU contract tests for Nano P/D and MultiConnector integration."""

import importlib
import json
import math
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from vllm_cdna2 import mooncake as contract

MODEL = "NanoChonk-Nano-95B-A7B-Preview"
BASE_CACHE = dict(
    enable_prefix_caching=True,
    use_replayssm=False,
    prefix_caching_hash_algo="sha256_cbor",
    block_size=1408,
    mamba_block_size=1408,
    prefix_match_unit=None,
)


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
        kv_connector_extra_config={} if extra is None else extra,
    )
    values.update(overrides)
    if extra is None:
        values["kv_connector_extra_config"] = {"connectors": connectors}
    return NS(**values)


def nano_config(transfer, depth=0, **cache_overrides):
    cache = {**BASE_CACHE, **cache_overrides}
    return NS(
        model_config=NS(enforce_eager=True, dtype="torch.bfloat16"),
        cache_config=NS(**cache),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        kv_transfer_config=transfer,
        num_speculative_tokens=depth,
        num_hash_lookahead_tokens=1 if depth else 0,
    )


def test_direct_pd_config_contract_roles_bootstrap_and_timeouts():
    env = {
        contract.PD_BOOTSTRAP_PORT_ENV: "9001",
        contract.PD_TRANSFER_TIMEOUT_ENV: "12.5",
        contract.PD_ABORT_TIMEOUT_ENV: "600",
    }
    settings = contract.validate_pd_transfer_config(
        transfer_pd(
            extra={
                "kv_lease_duration": "90",
                "num_workers": 4,
                "mooncake_protocol": "rdma",
                "device_name": "mlx5_0",
            },
            engine_id="engine-p",
        ),
        env=env,
    )
    assert settings.role == "kv_producer"
    assert settings.engine_id == "engine-p"
    assert settings.bootstrap_port == 9001
    assert settings.connector_timeout == 12.5
    assert settings.abort_request_timeout == 600
    assert settings.kv_lease_duration == 90.0
    assert settings.num_workers == 4
    assert settings.mooncake_protocol == "rdma"
    assert settings.device_name == "mlx5_0"

    assert contract.validate_pd_transfer_config(transfer_pd("kv_consumer"), env={}).role == "kv_consumer"
    defaults = contract.validate_pd_transfer_config(transfer_pd(), env={})
    assert defaults.bootstrap_port == contract.DEFAULT_BOOTSTRAP_PORT
    assert defaults.connector_timeout == contract.DEFAULT_CONNECTOR_TIMEOUT
    assert defaults.abort_request_timeout == contract.DEFAULT_ABORT_REQUEST_TIMEOUT
    assert defaults.mooncake_protocol == "rdma"
    assert defaults.num_workers == 10
    address = contract.validate_pd_transfer_config(
        transfer_pd(extra={"bootstrap_server_address": "[2001:db8::1]:9100"}),
        env={contract.PD_BOOTSTRAP_PORT_ENV: "9001"},
    )
    assert address.bootstrap_server_address == "[2001:db8::1]:9100"
    assert address.bootstrap_port == 9100

    for bad, error in (
        (transfer_pd("kv_both"), "kv_role"),
        (transfer_pd("bad"), "kv_role"),
        (transfer_pd(kv_connector_module_path="other.module"), "upstream module"),
        (transfer_pd(kv_load_failure_policy="ignore"), "kv_load_failure_policy"),
        (transfer_pd(extra={"namespace": "tenant-a"}), "Unsupported MooncakeConnector"),
        (transfer_pd(extra={"bootstrap_server_address": "host"}), "host:port"),
        (transfer_pd(extra={"bootstrap_server_address": "host:0"}), "host:port"),
        (transfer_pd(extra={"bootstrap_server_address": ":8998"}), "host:port"),
        (transfer_pd(extra={"kv_lease_duration": 0}), "positive finite"),
        (transfer_pd(extra={"kv_lease_duration": True}), "positive finite"),
        (transfer_pd(extra={"num_workers": 0}), "num_workers"),
        (transfer_pd(extra={"num_workers": True}), "num_workers"),
        (transfer_pd(extra={"mooncake_protocol": "nvlink"}), "mooncake_protocol"),
        (transfer_pd(extra={"device_name": 3}), "device_name"),
        (transfer_pd(engine_id="bad engine"), "engine_id"),
        (transfer_pd(engine_id=""), "engine_id"),
        (transfer_pd(engine_id="x" * 129), "engine_id"),
    ):
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_pd_transfer_config(bad, env={})
    explicit_none = transfer_pd()
    explicit_none.kv_connector_extra_config = None
    with pytest.raises(contract.MooncakeContractError, match="mapping"):
        contract.validate_pd_transfer_config(explicit_none, env={})
    non_mapping = transfer_pd()
    non_mapping.kv_connector_extra_config = []
    with pytest.raises(contract.MooncakeContractError, match="mapping"):
        contract.validate_pd_transfer_config(non_mapping, env={})

    for env_values in (
        {contract.PD_BOOTSTRAP_PORT_ENV: "0"},
        {contract.PD_BOOTSTRAP_PORT_ENV: "65536"},
        {contract.PD_BOOTSTRAP_PORT_ENV: "abc"},
        {contract.PD_BOOTSTRAP_PORT_ENV: "8998.0"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "0"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "-1"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "nan"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "inf"},
        {contract.PD_TRANSFER_TIMEOUT_ENV: "soon"},
        {contract.PD_ABORT_TIMEOUT_ENV: "0"},
        {contract.PD_ABORT_TIMEOUT_ENV: "30.5"},
    ):
        with pytest.raises(contract.MooncakeContractError):
            contract.validate_pd_transfer_config(transfer_pd(), env=env_values)


def test_multi_connector_config_contract_roles_order_and_store_behavior():
    for role, store_role in (
        ("kv_producer", "kv_both"),
        ("kv_producer", "kv_producer"),
        ("kv_consumer", "kv_consumer"),
    ):
        settings = contract.validate_multi_transfer_config(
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
                engine_id="multi-1",
            ),
            env={},
        )
        assert settings.mode == "multi"
        assert settings.role == role
        assert settings.children == ("MooncakeConnector", contract.CONNECTOR_NAME)
        assert settings.store_role == store_role
        assert settings.reuse_pd_transfer_engine is True
        assert settings.namespace == "tenant-a"
        assert settings.engine_id == "multi-1"
        assert settings.pd.role == role and settings.pd.engine_id == "multi-1"
        assert settings.pd.kv_lease_duration == 120.0
        assert settings.store.lookup_timeout_s == 0.25
        assert settings.store.save_decode_cache is True
    no_reuse = contract.validate_multi_transfer_config(transfer_multi("kv_consumer"), env={})
    assert no_reuse.reuse_pd_transfer_engine is False
    assert no_reuse.store_role == "kv_consumer"

    def mutate_extra(mutator):
        transfer = transfer_multi("kv_producer")
        mutator(transfer)
        return transfer

    cases = [
        (
            mutate_extra(lambda t: t.kv_connector_extra_config["connectors"].reverse()),
            "child 0 must be MooncakeConnector",
        ),
        (
            mutate_extra(lambda t: t.kv_connector_extra_config["connectors"].pop()),
            "exactly two ordered children",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"].append(
                    t.kv_connector_extra_config["connectors"][1].copy()
                )
            ),
            "exactly two ordered children",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1].update(
                    kv_connector="MooncakeStoreConnector"
                )
            ),
            "child 1 must be CDNA2MooncakeStoreConnector",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1].update(kv_role="kv_consumer")
            ),
            "Store child kv_role",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][0].update(kv_role="kv_consumer")
            ),
            "must match the top-level kv_role",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][0].update(engine_id="child-engine")
            ),
            "child engine_id",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][0].update(
                    kv_connector_extra_config={"reuse_pd_transfer_engine": True}
                )
            ),
            "Unsupported MooncakeConnector",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][0].update(kv_connector_extra_config=None)
            ),
            "mapping",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][0].update(kv_connector_extra_config=[])
            ),
            "mapping",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1].update(kv_load_failure_policy="fail")
            ),
            "Unsupported MultiConnector child config",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].update(
                    reuse_pd_transfer_engine="yes"
                )
            ),
            "reuse_pd_transfer_engine must be a boolean",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].update(
                    lookup_timeout_s=0
                )
            ),
            "lookup_timeout_s",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].pop(
                    "namespace"
                )
            ),
            "namespace is required",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].update(
                    store_tp_size=2
                )
            ),
            "Unsupported Mooncake connector option",
        ),
        (
            mutate_extra(
                lambda t: t.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"].update(
                    custom_mem_pool="NVLINK"
                )
            ),
            "Unsupported Mooncake connector option",
        ),
        (
            mutate_extra(lambda t: t.kv_connector_extra_config.update(namespace="tenant-a")),
            "Unsupported MultiConnector config",
        ),
        (
            mutate_extra(lambda t: t.kv_connector_extra_config.pop("connectors")),
            "exactly two ordered children",
        ),
        (
            mutate_extra(lambda t: setattr(t, "kv_connector_module_path", "other.module")),
            "upstream module",
        ),
        (
            mutate_extra(lambda t: setattr(t, "kv_role", "kv_both")),
            "kv_role",
        ),
        (
            mutate_extra(lambda t: setattr(t, "kv_load_failure_policy", "ignore")),
            "kv_load_failure_policy",
        ),
        (
            mutate_extra(lambda t: setattr(t, "engine_id", "bad engine")),
            "engine_id",
        ),
    ]
    for transfer, error in cases:
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_multi_transfer_config(transfer, env={})


def test_lookup_timeout_and_circuit_breaker_policy_contract():
    settings = contract.validate_extra_config({"namespace": "tenant-a"})
    assert settings.lookup_timeout_s == 1.0
    assert settings.lookup_policy() == {
        "lookup_timeout_s": 1.0,
        "failure_threshold": 3,
        "cooldown_s": 30.0,
        "probe_window_s": 1.0,
    }
    assert "lookup_timeout_s" not in settings.extra_config
    configured = contract.validate_extra_config({"namespace": "tenant-a", "lookup_timeout_s": 2.5})
    assert configured.lookup_policy()["probe_window_s"] == 2.5
    assert configured.extra_config["lookup_timeout_s"] == 2.5
    assert (
        contract.store_lookup_policy(configured)["failure_threshold"]
        == contract.STORE_LOOKUP_BREAKER_FAILURE_THRESHOLD
        == 3
    )
    assert contract.store_lookup_policy(configured)["cooldown_s"] == 30.0
    for bad in (0, -1, True, False, "1.0", math.inf, math.nan):
        with pytest.raises(contract.MooncakeContractError, match="lookup_timeout_s"):
            contract.validate_extra_config({"namespace": "tenant-a", "lookup_timeout_s": bad})
    for unsupported in (
        "lookup_breaker_failure_threshold",
        "lookup_breaker_cooldown_s",
        "reuse_pd_transfer_engine",
    ):
        with pytest.raises(contract.MooncakeContractError, match="Unsupported"):
            contract.validate_extra_config({"namespace": "tenant-a", unsupported: 1})
    child = contract.validate_extra_config(
        {"namespace": "tenant-a", "reuse_pd_transfer_engine": True},
        allow_reuse_pd_transfer_engine=True,
    )
    assert child.reuse_pd_transfer_engine is True
    assert child.extra_config["reuse_pd_transfer_engine"] is True


def test_proxy_kv_transfer_params_contract():
    prefill = contract.proxy_request_kv_transfer_params("prefill", "req-1")
    assert prefill == {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": "xfer-req-1",
    }
    contract.validate_proxy_kv_transfer_params(prefill, "prefill", request_id="req-1")
    decode = contract.proxy_request_kv_transfer_params(
        "decode",
        "req-1",
        bootstrap_addr="192.0.2.10:8998",
        engine_id="engine-p-1",
    )
    assert decode == {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": "http://192.0.2.10:8998",
        "remote_engine_id": "engine-p-1",
        "transfer_id": "xfer-req-1",
    }
    contract.validate_proxy_kv_transfer_params(
        decode,
        "decode",
        request_id="req-1",
        bootstrap_addr="192.0.2.10:8998",
        engine_id="engine-p-1",
    )
    # The pinned upstream proxy passes an http://host:port URL directly.
    upstream_decode = contract.proxy_request_kv_transfer_params(
        "decode",
        "req-1",
        bootstrap_addr="http://192.0.2.10:8998",
        engine_id="engine-p-1",
    )
    assert upstream_decode == decode
    contract.validate_proxy_kv_transfer_params(
        upstream_decode,
        "decode",
        request_id="req-1",
        bootstrap_addr="http://192.0.2.10:8998",
        engine_id="engine-p-1",
    )
    ipv6 = contract.proxy_request_kv_transfer_params(
        "decode",
        "req-v6",
        bootstrap_addr="http://[2001:db8::1]:9100",
        engine_id="engine-v6",
    )
    assert ipv6["remote_bootstrap_addr"] == "http://[2001:db8::1]:9100"
    contract.validate_proxy_kv_transfer_params(ipv6, "decode", request_id="req-v6")
    with pytest.raises(contract.MooncakeContractError):
        contract.proxy_request_kv_transfer_params("decode", "req-1")
    with pytest.raises(contract.MooncakeContractError, match="request_id"):
        contract.proxy_request_kv_transfer_params("prefill", "bad id")
    with pytest.raises(contract.MooncakeContractError):
        contract.proxy_request_kv_transfer_params("other", "req-1")
    for params, kwargs, error in (
        ({**prefill, "do_remote_decode": False}, {}, "Prefill proxy"),
        ({**prefill, "extra": True}, {}, "Unexpected proxy"),
        ([], {}, "mapping"),
        (prefill, {"request_id": "other"}, "transfer_id"),
        (
            {**decode, "remote_bootstrap_addr": "bad"},
            {},
            "http://host:port",
        ),
        (
            {**decode, "remote_bootstrap_addr": "192.0.2.10:8998"},
            {},
            "http://host:port",
        ),
        (
            {**decode, "remote_bootstrap_addr": "https://192.0.2.10:8998"},
            {},
            "http://host:port",
        ),
        (
            {**decode, "remote_bootstrap_addr": "http://192.0.2.10:8998/extra"},
            {},
            "http://host:port",
        ),
        (
            {**decode, "remote_bootstrap_addr": "http://192.0.2.10"},
            {},
            "http://host:port",
        ),
        (
            {**decode, "remote_bootstrap_addr": "http://user@192.0.2.10:8998"},
            {},
            "http://host:port",
        ),
        (
            decode,
            {"bootstrap_addr": "192.0.2.11:8998"},
            "mismatch",
        ),
        (
            decode,
            {"bootstrap_addr": "http://192.0.2.11:8998"},
            "mismatch",
        ),
        (
            decode,
            {"engine_id": "different"},
            "mismatch",
        ),
        ({**decode, "remote_engine_id": "bad engine"}, {}, "engine_id"),
    ):
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_proxy_kv_transfer_params(
                params,
                "decode" if "do_remote_prefill" in params and params.get("do_remote_prefill") else "prefill",
                **kwargs,
            )


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_nano_model_config_accepts_direct_and_combined_modes(depth):
    direct = contract.validate_nano_model_config(nano_config(transfer_pd("kv_producer"), depth=depth), env={})
    assert direct.mode == "pd" and direct.namespace is None
    assert direct.pd.role == "kv_producer"
    combined = contract.validate_nano_model_config(
        nano_config(
            transfer_multi(
                "kv_consumer",
                store_extra={"namespace": "tenant-a", "reuse_pd_transfer_engine": True},
            ),
            depth=depth,
        ),
        env={},
    )
    assert combined.mode == "multi" and combined.namespace == "tenant-a"
    assert combined.store_role == "kv_consumer"
    bad = nano_config(transfer_pd("kv_producer"), depth=depth)
    bad.num_hash_lookahead_tokens = 0 if depth else 1
    with pytest.raises(contract.MooncakeContractError, match="num_hash_lookahead_tokens"):
        contract.validate_nano_model_config(bad, env={})


def test_store_wrapper_admission_rejects_standalone_reuse_but_child_can_admit():
    config = nano_config(transfer_store(extra={"namespace": "tenant-a"}))
    assert config.kv_transfer_config.kv_connector_extra_config == {"namespace": "tenant-a"}
    bad = nano_config(transfer_store(extra={"namespace": "tenant-a", "reuse_pd_transfer_engine": True}))
    with pytest.raises(contract.MooncakeContractError, match="reuse_pd_transfer_engine"):
        contract.validate_nano_model_config(bad, env={})
    # The project Store wrapper passes allow_reuse when it is a Multi child.
    settings = contract.validate_nano_model_config(bad, env={}, allow_reuse_pd_transfer_engine=True)
    assert settings.store.reuse_pd_transfer_engine is True


def test_register_pd_connectors_is_opt_in_and_fail_closed(monkeypatch):
    calls = []
    registry = {}

    class KVConnectorFactory:
        _registry = registry

        @classmethod
        def register_connector(cls, name, module_path, class_name):
            calls.append((name, module_path, class_name))
            registry[name] = (module_path, class_name)

        @classmethod
        def get_connector_class_by_name(cls, name):
            if name not in registry:
                raise ValueError(f"Connector '{name}' is not registered.")
            return registry[name]()

    for name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
    ):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    factory = ModuleType("vllm.distributed.kv_transfer.kv_connector.factory")
    factory.KVConnectorFactory = KVConnectorFactory
    monkeypatch.setitem(sys.modules, factory.__name__, factory)
    monkeypatch.setenv(contract.ENV_FLAG, "0")
    assert contract.register_pd_connectors() is False
    assert registry == {}
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    with pytest.raises(contract.MooncakeContractError, match="missing"):
        contract.register_pd_connectors()
    registry.update(
        {
            "MooncakeConnector": lambda: object(),
            "MultiConnector": lambda: object(),
        }
    )
    assert contract.register_pd_connectors() is True
    pd_cls = NS()
    multi_cls = NS()
    fake_pd = ModuleType(contract.PD_WRAPPER_MODULE)
    fake_pd.CDNA2MooncakeConnector = pd_cls
    fake_pd.CDNA2MultiConnector = multi_cls
    monkeypatch.setitem(sys.modules, contract.PD_WRAPPER_MODULE, fake_pd)
    assert registry["MooncakeConnector"]() is pd_cls
    assert registry["MultiConnector"]() is multi_cls
    # Upstream MultiConnector stats reconstruction looks child classes up by
    # concrete class name; wrapper aliases must resolve under the same opt-in.
    assert KVConnectorFactory.get_connector_class_by_name(contract.PD_WRAPPER_CLASS) is pd_cls
    assert KVConnectorFactory.get_connector_class_by_name(contract.MULTI_WRAPPER_CLASS) is multi_cls
    assert calls == []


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
        "build_prom_metrics",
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
        self.unhashed_blocks = None
        self.lookup_calls = []
        self.alloc_calls = []
        self.save_calls = []
        self.register_calls = []
        self.start_load_calls = 0
        self.wait_for_save_calls = 0
        self.finished_send = None
        self.finished_recv = None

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
        send = set(finished_req_ids) if self.finished_send else set()
        recv = set(finished_req_ids) if self.finished_recv else set()
        return NS(finished_sending=send, finished_recving=recv, failed_recving=set())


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
            child_result = child.get_transfer_results(finished_req_ids)
            result.finished_sending |= child_result.finished_sending
            result.finished_recving |= child_result.finished_recving
            result.failed_recving |= child_result.failed_recving
        return result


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


def runtime_config(tmp_path, transfer, depth=0):
    layout = contract.nano_contract(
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
    store_path = tmp_path / "mooncake.json"
    store_path.write_text(json.dumps({"protocol": "rdma", "metadata_server": "192.0.2.1:2379"}))
    config = nano_config(
        transfer,
        depth=depth,
        block_size=layout.block_size,
        mamba_block_size=layout.block_size,
    )
    config.model_config = NS(
        model=f"org/{MODEL}",
        enforce_eager=True,
        dtype="torch.bfloat16",
        hf_config=NS(
            model_type="cdna2_nano",
            architectures=[contract.NANO_TARGET],
            _commit_hash="rev-1",
        ),
    )
    config.cache_config.get_resolved_kv_cache_layout = lambda: NS(name="BLHNC")
    config.parallel_config = NS(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
    )
    env = {
        contract.ENV_FLAG: "1",
        contract.STORE_CONFIG_ENV: str(store_path),
    }
    return config, kv_cache_config, env, layout, layout


def test_runtime_direct_pd_admission_and_guarded_wrapper(tmp_path, runtime_modules, monkeypatch):
    connector, pd = runtime_modules
    config, kv_cache_config, env, layout, _ = runtime_config(
        tmp_path, transfer_pd("kv_producer", extra={"kv_lease_duration": 60})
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
    assert auth.settings.role == "kv_producer"
    assert auth.settings.kv_lease_duration == 60.0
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
    with pytest.raises(contract.MooncakeContractError):
        connector.admit_pd_connector(
            config,
            "SCHEDULER",
            NS(**{**vars(kv_cache_config), "kv_cache_groups": kv_cache_config.kv_cache_groups[:-1]}),
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    # Direct mode rejects a combined config passed to the direct admission path.
    multi_cfg, multi_kv, multi_env, _, _ = runtime_config(tmp_path, transfer_multi("kv_producer"))
    with pytest.raises(contract.MooncakeContractError, match="Expected pd"):
        connector.admit_pd_connector(
            multi_cfg,
            "SCHEDULER",
            multi_kv,
            env=multi_env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    none_extra_config = runtime_config(tmp_path, transfer_pd("kv_producer"))[0]
    none_extra_config.kv_transfer_config.kv_connector_extra_config = None
    with pytest.raises(contract.MooncakeContractError, match="mapping"):
        connector.admit_pd_connector(
            none_extra_config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    # Guarded wrapper admits before calling the upstream base.
    FakeUpstreamMooncakeConnector.init_calls.clear()
    wrapper = pd.CDNA2MooncakeConnector(config, "SCHEDULER", kv_cache_config)
    assert isinstance(wrapper, FakeUpstreamMooncakeConnector)
    assert len(FakeUpstreamMooncakeConnector.init_calls) == 1
    bad = runtime_config(tmp_path, transfer_pd("kv_both"))[0]
    FakeUpstreamMooncakeConnector.init_calls.clear()
    with pytest.raises(contract.MooncakeContractError, match="kv_role"):
        pd.CDNA2MooncakeConnector(bad, "SCHEDULER", kv_cache_config)
    assert FakeUpstreamMooncakeConnector.init_calls == []
    # Missing upstream interface fails closed.
    with pytest.raises(RuntimeError, match="Unexpected"):
        pd.require_pd_interfaces(type("Other", (), {}), FakeUpstreamMultiConnector)
    bad_pd = type("MooncakeConnector", (), {"__init__": lambda self, a, b, kv_cache_config=None: None})
    with pytest.raises(RuntimeError, match="missing"):
        pd.require_pd_interfaces(bad_pd, FakeUpstreamMultiConnector)


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_runtime_combined_multi_admission_and_guarded_wrapper(tmp_path, runtime_modules, depth, monkeypatch):
    connector, pd = runtime_modules
    transfer = transfer_multi(
        "kv_producer",
        store_extra={
            "namespace": "tenant-a",
            "reuse_pd_transfer_engine": True,
            "lookup_timeout_s": 0.75,
        },
    )
    config, kv_cache_config, env, layout, _ = runtime_config(tmp_path, transfer, depth)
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
    assert auth.effective_namespace == effective
    assert auth.settings.children == ("MooncakeConnector", contract.CONNECTOR_NAME)
    assert auth.settings.store_role == "kv_both"
    assert auth.settings.reuse_pd_transfer_engine is True
    assert auth.store_settings.lookup_policy()["lookup_timeout_s"] == 0.75
    store_extra = config.kv_transfer_config.kv_connector_extra_config["connectors"][1][
        "kv_connector_extra_config"
    ]
    assert store_extra["cache_prefix"] == effective
    # Admission is idempotent and rejects a wrong derived prefix.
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

    # The Store child wrapper admits the child config and preserves its own
    # derived namespace on the combined config.
    child_config = NS(
        **{
            **vars(config),
            "kv_transfer_config": NS(
                kv_connector=contract.CONNECTOR_NAME,
                kv_role="kv_both",
                kv_connector_module_path=None,
                kv_load_failure_policy="fail",
                kv_connector_extra_config={**store_extra, "cache_prefix": effective},
            ),
        }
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
    assert child_config.kv_transfer_config.kv_connector_extra_config["reuse_pd_transfer_engine"] is True

    # Combined mode requires Store config/backend and engine in addition to layout.
    bad_d = runtime_config(tmp_path, transfer_multi("kv_consumer"), depth)
    d_config, d_kv, d_env, d_layout, _ = bad_d
    d_auth = connector.admit_multi_connector(
        d_config,
        "WORKER",
        d_kv,
        env=d_env,
        backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
        engine_loader=lambda name: NS(TransferEngine=object),
        build_identity="test-build",
    )
    assert d_auth.settings.role == "kv_consumer"
    assert d_auth.settings.store_role == "kv_consumer"
    assert d_auth.effective_namespace == contract.effective_namespace(d_layout, "tenant-a")
    with pytest.raises(contract.MooncakeContractError, match="readable file"):
        connector.admit_multi_connector(
            d_config,
            "WORKER",
            d_kv,
            env={contract.ENV_FLAG: "1", contract.STORE_CONFIG_ENV: str(tmp_path / "missing")},
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        connector.admit_multi_connector(
            d_config,
            "WORKER",
            d_kv,
            env=d_env,
            backend_loader=lambda name: (_ for _ in ()).throw(ImportError(name)),
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
    with pytest.raises(contract.MooncakeContractError, match="not importable"):
        connector.admit_multi_connector(
            d_config,
            "WORKER",
            d_kv,
            env=d_env,
            backend_loader=lambda name: NS(MooncakeDistributedStore=object, ReplicateConfig=object),
            engine_loader=lambda name: (_ for _ in ()).throw(ImportError(name)),
            build_identity="test-build",
        )
    # Reversed child order and child engine_id fail before the upstream wrapper.
    reversed_config = runtime_config(tmp_path, transfer_multi("kv_producer"), depth)[0]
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
    child_engine_config = runtime_config(tmp_path, transfer_multi("kv_producer"), depth)[0]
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

    # Guarded Multi wrapper validates before delegating to the upstream class.
    FakeUpstreamMultiConnector.init_calls.clear()
    valid_config = runtime_config(tmp_path, transfer_multi("kv_producer"), depth)
    wrapped = pd.CDNA2MultiConnector(valid_config[0], "SCHEDULER", valid_config[1])
    assert isinstance(wrapped, FakeUpstreamMultiConnector)
    assert len(FakeUpstreamMultiConnector.init_calls) == 1
    FakeUpstreamMultiConnector.init_calls.clear()
    with pytest.raises(contract.MooncakeContractError, match="child 0"):
        pd.CDNA2MultiConnector(reversed_config, "SCHEDULER", kv_cache_config)
    assert FakeUpstreamMultiConnector.init_calls == []


def test_multi_connector_first_child_load_and_both_children_save(tmp_path, runtime_modules, monkeypatch):
    connector, pd = runtime_modules
    _ = connector
    config, kv_cache_config, env, layout, _ = runtime_config(
        tmp_path,
        transfer_multi(
            "kv_producer",
            store_extra={
                "namespace": "tenant-a",
                "reuse_pd_transfer_engine": True,
                "save_decode_cache": True,
            },
            pd_extra={"kv_lease_duration": 120},
            engine_id="engine-multi",
        ),
        depth=1,
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runtime = pd.CDNA2MultiConnector(config, "SCHEDULER", kv_cache_config)
    assert [type(child) for child in runtime.sub_connectors] == [
        FakeChildConnector,
        FakeChildConnector,
    ]
    pd_child, store_child = runtime.sub_connectors
    assert pd_child.config["kv_connector"] == "MooncakeConnector"
    assert pd_child.config["kv_role"] == "kv_producer"
    assert store_child.config["kv_connector"] == contract.CONNECTOR_NAME
    assert store_child.config["kv_role"] == "kv_both"
    effective = contract.effective_namespace(layout, "tenant-a")
    assert store_child.config["kv_connector_extra_config"]["cache_prefix"] == effective
    assert store_child.config["kv_connector_extra_config"]["reuse_pd_transfer_engine"] is True
    request = NS(request_id="req-1")
    # First child load priority: MooncakeConnector supplies direct P/D tokens;
    # both children still receive allocation and save hooks.
    pd_child.lookup_result = (1408, True)
    store_child.lookup_result = (704, False)
    assert runtime.get_num_new_matched_tokens(request, 0) == (1408, True)
    blocks = NS()
    runtime.update_state_after_alloc(request, blocks, 1408)
    assert pd_child.alloc_calls == [("req-1", 1408, blocks)]
    assert store_child.alloc_calls == [("req-1", 0, blocks)]
    pd_child.async_save = True
    store_child.async_save = True
    pd_child.transfer_params = {"pd": "direct"}
    store_child.transfer_params = {"store": "saved"}
    finished = runtime.request_finished_all_groups(request, ([1], [2]))
    assert finished == (True, {"pd": "direct", "store": "saved"})
    assert len(pd_child.save_calls) == 1
    assert len(store_child.save_calls) == 1
    assert runtime._extra_async_saves == {"req-1": 1}
    runtime.register_kv_caches({"layer": object()})
    runtime.start_load_kv(NS())
    runtime.wait_for_save()
    assert len(pd_child.register_calls) == len(store_child.register_calls) == 1
    assert pd_child.start_load_calls == store_child.start_load_calls == 1
    assert pd_child.wait_for_save_calls == store_child.wait_for_save_calls == 1
    # When direct P/D has no match, Store is the fallback load child.
    request2 = NS(request_id="req-2")
    pd_child.lookup_result = (0, False)
    store_child.lookup_result = (704, True)
    assert runtime.get_num_new_matched_tokens(request2, 0) == (704, True)
    assert runtime._requests_to_connector["req-2"] == 1
    runtime.update_state_after_alloc(request2, blocks, 704)
    assert pd_child.alloc_calls[-1] == ("req-2", 0, blocks)
    assert store_child.alloc_calls[-1] == ("req-2", 704, blocks)
    # Async pending in either child stalls load selection.
    request3 = NS(request_id="req-3")
    pd_child.lookup_result = (None, False)
    assert runtime.get_num_new_matched_tokens(request3, 0) == (None, False)
    assert "req-3" not in runtime._requests_to_connector


def test_runtime_store_wrapper_rejects_standalone_reuse_and_allows_child_context(
    tmp_path, runtime_modules, monkeypatch
):
    connector, pd = runtime_modules
    backend_loader = lambda name: NS(  # noqa: E731
        MooncakeDistributedStore=object, ReplicateConfig=object
    )
    config, kv_cache_config, env, layout, _ = runtime_config(
        tmp_path,
        transfer_store(extra={"namespace": "tenant-a", "reuse_pd_transfer_engine": True}),
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(contract.MooncakeContractError, match="reuse_pd_transfer_engine"):
        connector.admit_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=backend_loader,
            build_identity="test-build",
        )
    with pytest.raises(contract.MooncakeContractError, match="reuse_pd_transfer_engine"):
        connector.CDNA2MooncakeStoreConnector(config, "SCHEDULER", kv_cache_config)
    assert not connector.store_child_context_active()
    with connector.multi_store_child_context():
        assert connector.store_child_context_active() is True
        auth = connector.admit_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=backend_loader,
            build_identity="test-build",
        )
    assert connector.store_child_context_active() is False
    assert auth.settings.reuse_pd_transfer_engine is True
    assert auth.effective_namespace == contract.effective_namespace(layout, "tenant-a")

    observed = []
    original_init = FakeUpstreamMultiConnector.__init__

    def wrapped_init(self, vllm_config, role, kv_cache_config=None):
        observed.append(connector.store_child_context_active())
        store = vllm_config.kv_transfer_config.kv_connector_extra_config["connectors"][1]
        child = NS(
            **{
                **vars(vllm_config),
                "kv_transfer_config": NS(
                    kv_connector=store["kv_connector"],
                    kv_role=store["kv_role"],
                    kv_connector_module_path=None,
                    kv_load_failure_policy="fail",
                    kv_connector_extra_config=store["kv_connector_extra_config"],
                ),
            }
        )
        child_auth = connector.admit_connector(
            child,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            backend_loader=backend_loader,
            build_identity="test-build",
        )
        observed.append(child_auth.settings.reuse_pd_transfer_engine)
        original_init(self, vllm_config, role, kv_cache_config)

    monkeypatch.setattr(FakeUpstreamMultiConnector, "__init__", wrapped_init)
    multi_config, multi_kv, multi_env, _, _ = runtime_config(
        tmp_path,
        transfer_multi(
            "kv_producer",
            store_extra={
                "namespace": "tenant-a",
                "reuse_pd_transfer_engine": True,
            },
        ),
    )
    for key, value in multi_env.items():
        monkeypatch.setenv(key, value)
    pd.CDNA2MultiConnector(multi_config, "SCHEDULER", multi_kv)
    assert observed == [True, True]
    assert connector.store_child_context_active() is False


def test_nano_heterogeneous_tp_admission_and_fail_closed_profiles():
    assert (
        contract.validate_heterogeneous_pd_profile(
            family="nano", local_tp_size=1, depth=0, mode="pd", peer_tp_size=2
        )
        is None
    )
    assert (
        contract.validate_heterogeneous_pd_profile(
            family="nano", local_tp_size=2, depth=0, mode="pd", peer_tp_size=1
        )
        is None
    )
    assert (
        contract.validate_heterogeneous_pd_profile(
            family="nano", local_tp_size=1, depth=0, mode="pd", peer_tp_size=None
        )
        is None
    )
    # Same-TP declarations preserve the existing TP1/TP2 profile rules.
    assert (
        contract.validate_heterogeneous_pd_profile(
            family="nano", local_tp_size=2, depth=1, mode="pd", peer_tp_size=2
        )
        is None
    )
    assert (
        contract.validate_heterogeneous_pd_profile(
            family="nano", local_tp_size=1, depth=2, mode="store", peer_tp_size=1
        )
        is None
    )
    for kwargs, error in (
        ({"local_tp_size": 2, "peer_tp_size": 3, "depth": 0, "mode": "pd"}, "divisible"),
        ({"local_tp_size": 1, "peer_tp_size": 3, "depth": 0, "mode": "pd"}, "TP1 and TP2"),
        ({"local_tp_size": 2, "peer_tp_size": 4, "depth": 0, "mode": "pd"}, "TP1 and TP2"),
        ({"local_tp_size": 1, "peer_tp_size": 4, "depth": 0, "mode": "pd"}, "TP1 and TP2"),
        ({"local_tp_size": 1, "peer_tp_size": 2, "depth": 1, "mode": "pd"}, "target-only depth 0"),
        ({"local_tp_size": 2, "peer_tp_size": 1, "depth": 1, "mode": "pd"}, "target-only depth 0"),
        ({"local_tp_size": 1, "peer_tp_size": 2, "depth": 0, "mode": "multi"}, "combined MultiConnector"),
        ({"local_tp_size": 2, "peer_tp_size": 1, "depth": 0, "mode": "multi"}, "combined MultiConnector"),
        ({"local_tp_size": 1, "peer_tp_size": True, "depth": 0, "mode": "pd"}, "positive integer"),
        ({"local_tp_size": 1, "peer_tp_size": 0, "depth": 0, "mode": "pd"}, "positive integer"),
    ):
        with pytest.raises(contract.MooncakeContractError, match=error):
            contract.validate_heterogeneous_pd_profile(family="nano", **kwargs)

    for role in ("kv_producer", "kv_consumer"):
        local1 = nano_config(transfer_pd(role, extra={"peer_tp_size": 2}), depth=0)
        assert contract.validate_nano_model_config(local1).pd.peer_tp_size == 2
        local2 = nano_config(transfer_pd(role, extra={"peer_tp_size": 1}), depth=0)
        local2.parallel_config.tensor_parallel_size = 2
        assert contract.validate_nano_model_config(local2).pd.peer_tp_size == 1
        same1 = nano_config(transfer_pd(role, extra={"peer_tp_size": 1}), depth=2)
        assert contract.validate_nano_model_config(same1).pd.peer_tp_size == 1
        same2 = nano_config(transfer_pd(role, extra={"peer_tp_size": 2}), depth=1)
        same2.parallel_config.tensor_parallel_size = 2
        assert contract.validate_nano_model_config(same2).pd.peer_tp_size == 2

    depth1_local1 = nano_config(transfer_pd(extra={"peer_tp_size": 2}), depth=1)
    with pytest.raises(contract.MooncakeContractError, match="target-only depth 0"):
        contract.validate_nano_model_config(depth1_local1)
    depth1_local2 = nano_config(transfer_pd(extra={"peer_tp_size": 1}), depth=1)
    depth1_local2.parallel_config.tensor_parallel_size = 2
    with pytest.raises(contract.MooncakeContractError, match="target-only depth 0"):
        contract.validate_nano_model_config(depth1_local2)

    multi_hetero = nano_config(transfer_multi("kv_producer", pd_extra={"peer_tp_size": 2}), depth=0)
    with pytest.raises(contract.MooncakeContractError, match="combined MultiConnector"):
        contract.validate_nano_model_config(multi_hetero)
    multi_same = nano_config(transfer_multi("kv_producer", pd_extra={"peer_tp_size": 1}), depth=0)
    assert contract.validate_nano_model_config(multi_same).mode == "multi"
    local2_multi_same = nano_config(transfer_multi("kv_producer", pd_extra={"peer_tp_size": 2}), depth=0)
    local2_multi_same.parallel_config.tensor_parallel_size = 2
    assert contract.validate_nano_model_config(local2_multi_same).mode == "multi"

    for bad_peer in (True, 0, -1, "2", 2.0):
        bad = nano_config(transfer_pd(extra={"peer_tp_size": bad_peer}), depth=0)
        with pytest.raises(contract.MooncakeContractError, match="peer_tp_size"):
            contract.validate_nano_model_config(bad)
    # Store-only extras still reject peer_tp_size.
    store_extra = {"namespace": "tenant-a", "peer_tp_size": 1}
    with pytest.raises(contract.MooncakeContractError, match="Unsupported Mooncake connector"):
        contract.validate_transfer_config(transfer_store(extra=store_extra), env={})
    # Multi Store child still rejects peer_tp_size.
    bad_multi = transfer_multi(
        "kv_producer",
        store_extra={"namespace": "tenant-a", "peer_tp_size": 1},
    )
    with pytest.raises(contract.MooncakeContractError, match="Unsupported Mooncake connector"):
        contract.validate_transfer_config(bad_multi, env={})


def test_nano_heterogeneous_tp_runtime_admission(tmp_path, runtime_modules):
    connector, _ = runtime_modules
    for local_tp, peer_tp in ((1, 2), (2, 1)):
        transfer = transfer_pd("kv_producer", extra={"peer_tp_size": peer_tp})
        layout = contract.nano_contract(
            depth=0,
            tp_size=local_tp,
            model_name=MODEL,
            model_identity="rev-1",
            build_identity="test-build",
        )
        groups = fake_groups(layout, 0)
        kv_cache_config = NS(
            kv_cache_groups=groups,
            num_blocks=4,
            prefix_cacheable_group_ids=tuple(range(len(groups))),
            transfer_group_ids=tuple(range(len(groups))),
            hash_block_size=layout.hash_block_size,
            cache_hit_alignment_tokens=layout.hash_block_size,
            kv_cache_layout=NS(name="BLHNC"),
        )
        store_path = tmp_path / f"store-{local_tp}.json"
        store_path.write_text(json.dumps({"protocol": "rdma", "metadata_server": "192.0.2.1:2379"}))
        config = nano_config(
            transfer,
            depth=0,
            block_size=layout.block_size,
            mamba_block_size=layout.block_size,
        )
        config.model_config = NS(
            model=f"org/{MODEL}",
            enforce_eager=True,
            dtype="torch.bfloat16",
            hf_config=NS(
                model_type="cdna2_nano",
                architectures=[contract.NANO_TARGET],
                _commit_hash="rev-1",
            ),
        )
        config.cache_config.get_resolved_kv_cache_layout = lambda: NS(name="BLHNC")
        config.parallel_config.tensor_parallel_size = local_tp
        env = {contract.ENV_FLAG: "1", contract.STORE_CONFIG_ENV: str(store_path)}
        auth = connector.admit_pd_connector(
            config,
            "SCHEDULER",
            kv_cache_config,
            env=env,
            engine_loader=lambda name: NS(TransferEngine=object),
            build_identity="test-build",
        )
        assert auth.layout.tp_size == local_tp
        assert auth.settings.peer_tp_size == peer_tp


class FakeNanoWorker:
    def __init__(self, tp_rank, tp_size):
        self.tp_rank = tp_rank
        self.tp_size = tp_size

    def _producer_cache_is_replicated(self):
        return self.tp_size > 1

    def _get_sender_transfer_plan(
        self,
        *,
        local_kv_block_len,
        remote_kv_block_len,
        remote_tp_rank,
        remote_tp_size,
    ):
        local = self.tp_size
        remote = remote_tp_size
        if local >= remote:
            ratio = local // remote
            if ratio == 1:
                return True, 0, 0, local_kv_block_len
            if self._producer_cache_is_replicated():
                return self.tp_rank % ratio == 0, 0, 0, local_kv_block_len
            return True, 0, (self.tp_rank % ratio) * local_kv_block_len, local_kv_block_len
        ratio = remote // local
        if self._producer_cache_is_replicated():
            return True, 0, 0, local_kv_block_len
        return True, (remote_tp_rank % ratio) * remote_kv_block_len, 0, remote_kv_block_len


def test_nano_replicated_tp_sender_plan_patch(runtime_modules):
    _, pd = runtime_modules
    block = 35_844_096

    # TP1 -> TP2 must send the single replicated block to both consumer ranks.
    p1 = FakeNanoWorker(tp_rank=0, tp_size=1)
    assert pd._install_nano_worker_tp_plan(p1) is True
    assert pd._install_nano_worker_tp_plan(p1) is False
    assert p1._producer_cache_is_replicated() is True
    for remote_rank in (0, 1):
        assert p1._get_sender_transfer_plan(
            local_kv_block_len=block,
            remote_kv_block_len=block,
            remote_tp_rank=remote_rank,
            remote_tp_size=2,
        ) == (True, 0, 0, block)

    # TP2 -> TP1 keeps the producer-replicated dedup: only rank 0 sends.
    p2_rank0 = FakeNanoWorker(tp_rank=0, tp_size=2)
    p2_rank1 = FakeNanoWorker(tp_rank=1, tp_size=2)
    assert pd._install_nano_worker_tp_plan(p2_rank0) is True
    assert pd._install_nano_worker_tp_plan(p2_rank1) is True
    assert p2_rank0._get_sender_transfer_plan(
        local_kv_block_len=block,
        remote_kv_block_len=block,
        remote_tp_rank=0,
        remote_tp_size=1,
    ) == (True, 0, 0, block)
    assert p2_rank1._get_sender_transfer_plan(
        local_kv_block_len=block,
        remote_kv_block_len=block,
        remote_tp_rank=0,
        remote_tp_size=1,
    ) == (False, 0, 0, block)

    # Same-TP plans and mode validation stay intact.
    assert p1._get_sender_transfer_plan(
        local_kv_block_len=block,
        remote_kv_block_len=block,
        remote_tp_rank=0,
        remote_tp_size=1,
    ) == (True, 0, 0, block)
    for kwargs, error in (
        (
            {
                "local_kv_block_len": block,
                "remote_kv_block_len": block - 1,
                "remote_tp_rank": 0,
                "remote_tp_size": 2,
            },
            "matching P/D region",
        ),
        (
            {
                "local_kv_block_len": block,
                "remote_kv_block_len": block,
                "remote_tp_rank": 0,
                "remote_tp_size": 3,
            },
            "only TP1 and TP2",
        ),
    ):
        with pytest.raises(ValueError, match=error):
            p1._get_sender_transfer_plan(**kwargs)
    p2 = FakeNanoWorker(tp_rank=0, tp_size=2)
    assert pd._install_nano_worker_tp_plan(p2) is True
    with pytest.raises(ValueError, match="divisible TP sizes"):
        p2._get_sender_transfer_plan(
            local_kv_block_len=block,
            remote_kv_block_len=block,
            remote_tp_rank=0,
            remote_tp_size=3,
        )


def test_nano_wrapper_installs_tp_plan_only_for_nano_worker(tmp_path, runtime_modules, monkeypatch):
    connector, pd = runtime_modules
    installed = []
    monkeypatch.setattr(pd, "_install_nano_worker_tp_plan", lambda worker: installed.append(worker) or True)
    worker = object()

    def upstream_init(self, vllm_config, role, kv_cache_config=None):
        self.vllm_config = vllm_config
        if str(role).upper() == "WORKER":
            self.connector_worker = worker
        else:
            self.connector_worker = None

    monkeypatch.setattr(FakeUpstreamMooncakeConnector, "__init__", upstream_init)
    config, kv_cache_config, env, _, _ = runtime_config(
        tmp_path, transfer_pd("kv_producer", extra={"peer_tp_size": 2})
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    pd.CDNA2MooncakeConnector(config, "WORKER", kv_cache_config)
    assert installed == [worker]
    installed.clear()
    pd.CDNA2MooncakeConnector(config, "SCHEDULER", kv_cache_config)
    assert installed == []
