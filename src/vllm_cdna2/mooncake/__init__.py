"""CPU contract for opt-in Mooncake KV offload.

The project plugin wraps stock vLLM 0.35 ``MooncakeStoreConnector`` lazily.
Keep this module independent of Torch and vLLM so the shared layout, hash,
namespace, metrics and admission rules can be tested on the CPU tier and
reused by the Mini contract (#119).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import pickle
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

CONTRACT_VERSION = 1
ENV_FLAG = "VLLM_CDNA2_MOONCAKE"
CONNECTOR_NAME = "CDNA2MooncakeStoreConnector"
CONNECTOR_MODULE = "vllm_cdna2.mooncake.connector"
CONNECTOR_CLASS = "CDNA2MooncakeStoreConnector"
PD_CONNECTOR_NAME = "MooncakeConnector"
MULTI_CONNECTOR_NAME = "MultiConnector"
PD_WRAPPER_MODULE = "vllm_cdna2.mooncake.pd"
PD_WRAPPER_CLASS = "CDNA2MooncakeConnector"
MULTI_WRAPPER_CLASS = "CDNA2MultiConnector"
STORE_CONFIG_ENV = "MOONCAKE_CONFIG_PATH"
PD_TRANSFER_TIMEOUT_ENV = "VLLM_MOONCAKE_CONNECTOR_TIMEOUT"
PD_ABORT_TIMEOUT_ENV = "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"
PD_BOOTSTRAP_PORT_ENV = "VLLM_MOONCAKE_BOOTSTRAP_PORT"
DEFAULT_CONNECTOR_TIMEOUT = 30.0
DEFAULT_ABORT_REQUEST_TIMEOUT = 480
DEFAULT_BOOTSTRAP_PORT = 8998
PD_ROLES = ("kv_producer", "kv_consumer")
STORE_LOOKUP_TIMEOUT_DEFAULT = 1.0
STORE_LOOKUP_BREAKER_FAILURE_THRESHOLD = 3
STORE_LOOKUP_BREAKER_COOLDOWN_S = 30.0
HASH_ALGOS = ("sha256_cbor", "sha256")
DEFAULT_HASH_ALGO = "sha256_cbor"
DEFAULT_NAMESPACE_MAX = 64
NANO_TARGET = "CDNA2NanoForCausalLM"
NANO_DRAFT = "CDNA2NanoMTP"
NANO_DRAFT_LAYER = "model.layers.72.attention"
NANO_SPARSE_BYTES = 660
NANO_DRAFT_BYTES = 1156
NANO_BLOCK_ALIGN = 64
NANO_MAMBA_LAYERS = 32
NANO_SPARSE_LAYERS = 8
NANO_MTP_LAYERS = 1

MINI_TARGET = "Inkling2LoopForConditionalGeneration"
MINI_DRAFT = "Inkling2DSparkModel"
MINI_LAYERS = 24
MINI_VISITS = 48
MINI_LOOP_CORE = range(6, 18)
MINI_LOCAL_LAYERS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22)
MINI_FULL_LAYERS = (5, 11, 17, 23)
MINI_ATTENTION_BLOCK_SIZE = 32
MINI_CONV_BLOCK_SIZE = 8
MINI_SCHEDULER_BLOCK_SIZE = 32
MINI_HASH_BLOCK_SIZE = 8
MINI_CACHE_HIT_ALIGNMENT = 32
MINI_PAGE_BYTES = 131072
MINI_ATTENTION_CONTENT_BYTES = 512
MINI_ATTENTION_STATE_BYTES = 4096
MINI_CONV_CONTENT_BYTES = 2048
MINI_CONV_STATE_BYTES = 16384
MINI_NUM_HEADS = 8
MINI_ATTENTION_HEAD_SIZE = 128
MINI_CONV_HEAD_SIZE = 1024
MINI_DRAFT_LAYERS = 3
MINI_DRAFT_LOCAL_LAYERS = (0, 2)
MINI_DRAFT_TOKENS = 7
MINI_MAX_MODEL_LEN_4K = 4096
MINI_MAX_MODEL_LEN_256K = 262928
MINI_LAYOUT = "LBNHC"
MINI_DFLASH_MAX_IN_FLIGHT = 2
MINI_DFLASH_LOOKAHEAD = 8
MINI_DRAFT_LAYER_NAMES = tuple(f"model.layers.{i}.self_attn.attn" for i in range(MINI_DRAFT_LAYERS))
MINI_TARGET_TEXT_FIELDS = {
    "num_hidden_layers": MINI_LAYERS,
    "hidden_size": 2304,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "swa_head_dim": 128,
    "sliding_window_size": 1024,
    "sconv_kernel_size": 4,
    "rel_extent": 1024,
    "d_rel": 16,
}
MINI_DRAFT_FIELDS = {
    "hidden_size": 2304,
    "num_hidden_layers": MINI_DRAFT_LAYERS,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 9216,
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "sliding_window_size": 1024,
    "markov_rank": 256,
}
# Manager options mirror the pinned vLLM 0.35 manager Params dataclasses.
MINI_CONV_MANAGER_OPTIONS = (
    ("sliding_window", 4),
    ("extra_retained_tokens", 0),
    ("bounded_replay", False),
    ("rebuilt_by_replay", False),
)
MINI_LOCAL_MANAGER_OPTIONS = (
    ("sliding_window", 1024),
    ("extra_retained_tokens", 0),
    ("bounded_replay", False),
    ("rebuilt_by_replay", False),
)
MINI_DFLASH_MANAGER_OPTIONS = (
    ("sliding_window", 1024),
    ("extra_retained_tokens", 0),
    ("bounded_replay", False),
    ("rebuilt_by_replay", False),
    ("num_speculative_tokens", MINI_DRAFT_TOKENS),
    ("max_in_flight_steps", MINI_DFLASH_MAX_IN_FLIGHT),
    ("num_lookahead_tokens", MINI_DFLASH_LOOKAHEAD),
)

STOCK_OPERATIONS = ("lookup_exists", "lookup_lease", "save_exists", "save_put", "load_get")
PROJECT_OPERATIONS = ("contract_lookup", "contract_validation")
METRIC_REDUCED_SUFFIXES = (
    "count",
    "avg_ms",
    "p90_ms",
    "total_keys",
    "total_bytes",
    "failed_keys",
    "error_count",
)
CONTRACT_METRIC_FIELDS = tuple(
    f"{operation}_{suffix}"
    for operation in (*STOCK_OPERATIONS, *PROJECT_OPERATIONS)
    for suffix in METRIC_REDUCED_SUFFIXES
)
PROM_METRIC_NAMES = (
    "vllm:mooncake_store_operation_time_seconds",
    "vllm:mooncake_store_operation_total",
    "vllm:mooncake_store_operation_keys_total",
    "vllm:mooncake_store_operation_bytes_total",
    "vllm:mooncake_store_operation_failed_keys_total",
)

ALLOWED_EXTRA_CONFIG = frozenset(
    {
        "namespace",
        "cache_prefix",
        "load_async",
        "lookup_async",
        "save_decode_cache",
        "enable_lookup",
        "enable_group_semantics",
        "verify_checksum",
        "lookup_timeout_s",
    }
)
REJECTED_EXTRA_CONFIG = frozenset(
    {
        "store_tp_size",
        "store_chunk_size",
        "enable_store_tp_lcm",
        "prefill_tp_sizes",
        "custom_mem_pool",
        "reuse_pd_transfer_engine",
    }
)
EXTRA_BOOL_DEFAULTS = {
    "load_async": True,
    "lookup_async": False,
    "save_decode_cache": False,
    "enable_lookup": True,
    "enable_group_semantics": False,
    "verify_checksum": False,
}
ALLOWED_PD_EXTRA_CONFIG = frozenset(
    {
        "bootstrap_server_address",
        "kv_lease_duration",
        "num_workers",
        "mooncake_protocol",
        "device_name",
        "peer_tp_size",
    }
)
ALLOWED_MULTI_EXTRA_CONFIG = frozenset({"connectors"})
ALLOWED_MULTI_CHILD_CONFIG = frozenset({"kv_connector", "kv_role", "kv_connector_extra_config"})
NAMESPACE_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._:-]{0,62}[A-Za-z0-9])?$")
MODEL_NAME_PATTERN = re.compile(r"^\S{1,128}$")
RESERVED_NAMESPACES = frozenset({"auto"})


class MooncakeContractError(ValueError):
    """Fail-closed admission, layout, namespace or hash-contract error."""


def opt_in(env: Mapping[str, str] | None = None) -> bool:
    """Return whether the explicit project Mooncake opt-in is active."""
    source = os.environ if env is None else env
    value = source.get(ENV_FLAG)
    if value is None or value == "0":
        return False
    if value == "1":
        return True
    raise MooncakeContractError(f"{ENV_FLAG} must be 0 or 1")


def validate_namespace(value: Any) -> str:
    if type(value) is not str:
        raise MooncakeContractError("Mooncake namespace must be a non-empty string")
    if value.lower() in RESERVED_NAMESPACES:
        raise MooncakeContractError("Mooncake namespace must be explicit, not 'auto'")
    if not NAMESPACE_PATTERN.fullmatch(value):
        raise MooncakeContractError(
            "Mooncake namespace must be 1-64 characters of letters, digits, '.', '_', ':' or '-'"
        )
    return value


@dataclass(frozen=True)
class ConnectorSettings:
    namespace: str
    load_async: bool = True
    lookup_async: bool = False
    save_decode_cache: bool = False
    enable_lookup: bool = True
    enable_group_semantics: bool = False
    verify_checksum: bool = False
    lookup_timeout_s: float = STORE_LOOKUP_TIMEOUT_DEFAULT
    reuse_pd_transfer_engine: bool = False

    @property
    def extra_config(self) -> dict[str, Any]:
        # Keep the Milestone 7 default shape unchanged; only add optional
        # fields when explicitly set to a non-default value.
        values = {
            "namespace": self.namespace,
            "load_async": self.load_async,
            "lookup_async": self.lookup_async,
            "save_decode_cache": self.save_decode_cache,
            "enable_lookup": self.enable_lookup,
            "enable_group_semantics": self.enable_group_semantics,
            "verify_checksum": self.verify_checksum,
        }
        if self.lookup_timeout_s != STORE_LOOKUP_TIMEOUT_DEFAULT:
            values["lookup_timeout_s"] = self.lookup_timeout_s
        if self.reuse_pd_transfer_engine:
            values["reuse_pd_transfer_engine"] = True
        return values

    def lookup_policy(self) -> dict[str, float | int]:
        """Return the fixed stock lookup breaker and configurable timeout."""
        return {
            "lookup_timeout_s": self.lookup_timeout_s,
            "failure_threshold": STORE_LOOKUP_BREAKER_FAILURE_THRESHOLD,
            "cooldown_s": STORE_LOOKUP_BREAKER_COOLDOWN_S,
            "probe_window_s": self.lookup_timeout_s,
        }


def validate_extra_config(extra: Any, *, allow_reuse_pd_transfer_engine: bool = False) -> ConnectorSettings:
    """Validate the project's kv_connector_extra_config block fail-closed."""
    if not isinstance(extra, Mapping):
        raise MooncakeContractError("kv_connector_extra_config must be a mapping")
    allowed = ALLOWED_EXTRA_CONFIG | (
        {"reuse_pd_transfer_engine"} if allow_reuse_pd_transfer_engine else set()
    )
    rejected_all = REJECTED_EXTRA_CONFIG - allowed
    unknown = sorted(set(extra) - allowed - rejected_all)
    if unknown:
        raise MooncakeContractError("Unsupported Mooncake connector config: " + ", ".join(unknown))
    rejected = sorted(set(extra) & rejected_all)
    if rejected:
        raise MooncakeContractError(
            "Unsupported Mooncake connector option under this contract: " + ", ".join(rejected)
        )
    if "namespace" not in extra:
        raise MooncakeContractError("Mooncake namespace is required in kv_connector_extra_config")
    namespace = validate_namespace(extra["namespace"])
    if "cache_prefix" in extra and type(extra["cache_prefix"]) is not str:
        raise MooncakeContractError("Mooncake cache_prefix must be a string when present")
    bools = {}
    for name, default in EXTRA_BOOL_DEFAULTS.items():
        value = extra.get(name, default)
        if type(value) is not bool:
            raise MooncakeContractError(f"Mooncake option {name} must be a boolean")
        bools[name] = value
    lookup_timeout = extra.get("lookup_timeout_s", STORE_LOOKUP_TIMEOUT_DEFAULT)
    if isinstance(lookup_timeout, bool) or not isinstance(lookup_timeout, (int, float)):
        raise MooncakeContractError("Mooncake option lookup_timeout_s must be a positive number")
    lookup_timeout = float(lookup_timeout)
    if not math.isfinite(lookup_timeout) or lookup_timeout <= 0:
        raise MooncakeContractError("Mooncake option lookup_timeout_s must be a positive number")
    reuse = extra.get("reuse_pd_transfer_engine", False) if allow_reuse_pd_transfer_engine else False
    if type(reuse) is not bool:
        raise MooncakeContractError("Mooncake option reuse_pd_transfer_engine must be a boolean")
    return ConnectorSettings(
        namespace=namespace,
        lookup_timeout_s=lookup_timeout,
        reuse_pd_transfer_engine=reuse,
        **bools,
    )


def validate_store_config_path(
    path: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate that MOONCAKE_CONFIG_PATH names a readable JSON store config."""
    if path is None:
        source = os.environ if env is None else env
        path = source.get(STORE_CONFIG_ENV)
        if not path:
            raise MooncakeContractError(f"{STORE_CONFIG_ENV} is required for Mooncake offload")
    target = Path(path)
    if not target.is_file():
        raise MooncakeContractError(f"{STORE_CONFIG_ENV} does not name a readable file")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MooncakeContractError(f"{STORE_CONFIG_ENV} must contain valid JSON") from exc
    if not isinstance(data, dict):
        raise MooncakeContractError(f"{STORE_CONFIG_ENV} must contain a JSON object")
    for field_name in ("metadata_server", "master_server_address", "device_name", "protocol", "mode"):
        if field_name in data and not isinstance(data[field_name], str):
            raise MooncakeContractError(f"Mooncake store config field {field_name} must be a string")
    protocol = data.get("protocol", "rdma")
    if protocol not in ("rdma", "tcp"):
        raise MooncakeContractError("Mooncake store protocol must be 'rdma' or 'tcp'")
    mode = data.get("mode", "embedded")
    if mode not in ("embedded", "standalone-store"):
        raise MooncakeContractError("Mooncake store mode must be 'embedded' or 'standalone-store'")
    return data


@dataclass(frozen=True)
class MooncakeEnvSettings:
    """Validated stock Mooncake connector environment settings."""

    bootstrap_port: int = DEFAULT_BOOTSTRAP_PORT
    connector_timeout: float = DEFAULT_CONNECTOR_TIMEOUT
    abort_request_timeout: int = DEFAULT_ABORT_REQUEST_TIMEOUT


@dataclass(frozen=True)
class PDTransportSettings:
    """Validated Nano P/D transport settings shared by direct and Multi modes."""

    role: str
    engine_id: str | None
    bootstrap_server_address: str | None
    bootstrap_port: int
    connector_timeout: float
    abort_request_timeout: int
    kv_lease_duration: float | None
    num_workers: int
    mooncake_protocol: str
    device_name: str
    peer_tp_size: int | None = None


@dataclass(frozen=True)
class TransferSettings:
    """Pure contract result for Store-only, direct P/D or combined mode."""

    mode: Literal["store", "pd", "multi"]
    role: str
    engine_id: str | None
    store: ConnectorSettings | None = None
    pd: PDTransportSettings | None = None
    store_role: str | None = None
    reuse_pd_transfer_engine: bool = False
    children: tuple[str, ...] = ()

    @property
    def namespace(self) -> str | None:
        return self.store.namespace if self.store is not None else None

    @property
    def extra_config(self) -> dict[str, Any]:
        return self.store.extra_config if self.store is not None else {}

    @property
    def verify_checksum(self) -> bool:
        return self.store.verify_checksum if self.store is not None else False

    @property
    def load_async(self) -> bool:
        return self.store.load_async if self.store is not None else True

    @property
    def lookup_async(self) -> bool:
        return self.store.lookup_async if self.store is not None else False

    @property
    def save_decode_cache(self) -> bool:
        return self.store.save_decode_cache if self.store is not None else False

    @property
    def enable_lookup(self) -> bool:
        return self.store.enable_lookup if self.store is not None else True

    @property
    def lookup_timeout_s(self) -> float:
        return self.store.lookup_timeout_s if self.store is not None else STORE_LOOKUP_TIMEOUT_DEFAULT


def _positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise MooncakeContractError(f"{name} must be a positive finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MooncakeContractError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise MooncakeContractError(f"{name} must be a positive finite number")
    return parsed


def _bounded_int(name: str, value: Any, *, minimum: int = 1, maximum: int | None = None) -> int:
    if isinstance(value, bool):
        raise MooncakeContractError(f"{name} must be an integer in range")
    if isinstance(value, str):
        if not re.fullmatch(r"[0-9]+", value):
            raise MooncakeContractError(f"{name} must be an integer in range")
        parsed = int(value)
    elif isinstance(value, int):
        parsed = value
    else:
        raise MooncakeContractError(f"{name} must be an integer in range")
    if parsed < minimum or (maximum is not None and parsed > maximum):
        raise MooncakeContractError(f"{name} must be an integer in range")
    return parsed


def validate_mooncake_env(env: Mapping[str, str] | None = None) -> MooncakeEnvSettings:
    """Validate the pinned upstream Mooncake timeout/bootstrap env contract."""
    source = os.environ if env is None else env
    port = source.get(PD_BOOTSTRAP_PORT_ENV)
    timeout = source.get(PD_TRANSFER_TIMEOUT_ENV)
    abort = source.get(PD_ABORT_TIMEOUT_ENV)
    return MooncakeEnvSettings(
        bootstrap_port=(
            DEFAULT_BOOTSTRAP_PORT
            if port is None
            else _bounded_int(PD_BOOTSTRAP_PORT_ENV, port, minimum=1, maximum=65535)
        ),
        connector_timeout=(
            DEFAULT_CONNECTOR_TIMEOUT
            if timeout is None
            else _positive_float(PD_TRANSFER_TIMEOUT_ENV, timeout)
        ),
        abort_request_timeout=(
            DEFAULT_ABORT_REQUEST_TIMEOUT
            if abort is None
            else _bounded_int(PD_ABORT_TIMEOUT_ENV, abort, minimum=1)
        ),
    )


def validate_bootstrap_address(address: Any) -> tuple[str, int]:
    """Validate an upstream bootstrap_server_address host:port string."""
    if type(address) is not str or not address or any(ch.isspace() for ch in address):
        raise MooncakeContractError("bootstrap_server_address must be host:port")
    if address.startswith("["):
        end = address.find("]")
        if end <= 1 or end + 1 >= len(address) or address[end + 1] != ":":
            raise MooncakeContractError("bootstrap_server_address must be host:port")
        host = address[1:end]
        port_text = address[end + 2 :]
    else:
        host, sep, port_text = address.rpartition(":")
        if not sep or not host or ":" in host:
            raise MooncakeContractError("bootstrap_server_address must be host:port")
    if not re.fullmatch(r"[0-9]+", port_text):
        raise MooncakeContractError("bootstrap_server_address must be host:port")
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise MooncakeContractError("bootstrap_server_address must be host:port")
    return host, port


def validate_proxy_bootstrap_url(value: Any) -> str:
    """Validate the upstream proxy decode remote_bootstrap_addr URL.

    The pinned upstream proxy builds ``http://<host>:<port>`` with
    ``make_http_path`` and MooncakeConnector appends ``/query`` directly to it.
    """
    if type(value) is not str or not value.startswith("http://") or any(ch.isspace() for ch in value):
        raise MooncakeContractError("remote_bootstrap_addr must be an http://host:port URL")
    authority = value[len("http://") :]
    if not authority or any(ch in authority for ch in "/?#@"):
        raise MooncakeContractError("remote_bootstrap_addr must be an http://host:port URL")
    try:
        validate_bootstrap_address(authority)
    except MooncakeContractError as exc:
        raise MooncakeContractError("remote_bootstrap_addr must be an http://host:port URL") from exc
    return value


def _proxy_bootstrap_url(value: Any) -> str:
    if type(value) is str and value.startswith("http://"):
        return validate_proxy_bootstrap_url(value)
    validate_bootstrap_address(value)
    return "http://" + value


def validate_engine_id(value: Any, *, allow_none: bool = True) -> str | None:
    """Validate an explicit top-level KV transfer engine id."""
    if value is None and allow_none:
        return None
    if type(value) is not str or not value or len(value) > 128 or any(ch.isspace() for ch in value):
        raise MooncakeContractError("Mooncake engine_id must be a non-empty token of at most 128 characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise MooncakeContractError("Mooncake engine_id must be a non-empty token of at most 128 characters")
    return value


def validate_pd_extra_config(extra: Any) -> dict[str, Any]:
    """Validate MooncakeConnector's upstream extra config fail-closed."""
    if not isinstance(extra, Mapping):
        raise MooncakeContractError("kv_connector_extra_config must be a mapping")
    unknown = sorted(set(extra) - ALLOWED_PD_EXTRA_CONFIG)
    if unknown:
        raise MooncakeContractError("Unsupported MooncakeConnector config: " + ", ".join(unknown))
    address = extra.get("bootstrap_server_address")
    if address is not None:
        if type(address) is not str:
            raise MooncakeContractError("bootstrap_server_address must be host:port")
        validate_bootstrap_address(address)
    lease = extra.get("kv_lease_duration")
    if lease is not None:
        lease = _positive_float("kv_lease_duration", lease)
    workers = extra.get("num_workers", 10)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise MooncakeContractError("MooncakeConnector num_workers must be a positive integer")
    protocol = extra.get("mooncake_protocol", "rdma")
    if type(protocol) is not str or protocol not in ("rdma", "tcp"):
        raise MooncakeContractError("MooncakeConnector mooncake_protocol must be 'rdma' or 'tcp'")
    device_name = extra.get("device_name", "")
    if type(device_name) is not str:
        raise MooncakeContractError("MooncakeConnector device_name must be a string")
    peer_tp_size = extra.get("peer_tp_size")
    if peer_tp_size is not None and (type(peer_tp_size) is not int or peer_tp_size < 1):
        raise MooncakeContractError("MooncakeConnector peer_tp_size must be a positive integer")
    return {
        "bootstrap_server_address": address,
        "kv_lease_duration": lease,
        "num_workers": workers,
        "mooncake_protocol": protocol,
        "device_name": device_name,
        "peer_tp_size": peer_tp_size,
    }


def _validate_transfer_policy(transfer: Any) -> None:
    policy = getattr(transfer, "kv_load_failure_policy", None)
    if policy not in ("fail", "recompute"):
        raise MooncakeContractError("Mooncake kv_load_failure_policy must be 'fail' or 'recompute'")


def _pd_settings(
    *,
    role: Any,
    engine_id: Any,
    extra: Any,
    env: Mapping[str, str] | None,
) -> PDTransportSettings:
    if role not in PD_ROLES:
        raise MooncakeContractError("MooncakeConnector kv_role must be kv_producer or kv_consumer")
    validated_engine = validate_engine_id(engine_id)
    env_settings = validate_mooncake_env(env)
    validated_extra = validate_pd_extra_config(extra)
    address = validated_extra["bootstrap_server_address"]
    bootstrap_port = (
        validate_bootstrap_address(address)[1] if address is not None else env_settings.bootstrap_port
    )
    return PDTransportSettings(
        role=role,
        engine_id=validated_engine,
        bootstrap_server_address=address,
        bootstrap_port=bootstrap_port,
        connector_timeout=env_settings.connector_timeout,
        abort_request_timeout=env_settings.abort_request_timeout,
        kv_lease_duration=validated_extra["kv_lease_duration"],
        num_workers=validated_extra["num_workers"],
        mooncake_protocol=validated_extra["mooncake_protocol"],
        device_name=validated_extra["device_name"],
        peer_tp_size=validated_extra["peer_tp_size"],
    )


def validate_pd_transfer_config(
    transfer: Any, *, env: Mapping[str, str] | None = None
) -> PDTransportSettings:
    """Validate a direct upstream MooncakeConnector P/D transfer config."""
    if getattr(transfer, "kv_connector", None) != PD_CONNECTOR_NAME:
        raise MooncakeContractError(f"Direct P/D requires kv_connector={PD_CONNECTOR_NAME}")
    module_path = getattr(transfer, "kv_connector_module_path", None)
    if module_path is not None:
        raise MooncakeContractError("MooncakeConnector must use the pinned upstream module")
    _validate_transfer_policy(transfer)
    extra = getattr(transfer, "kv_connector_extra_config", None)
    return _pd_settings(
        role=getattr(transfer, "kv_role", None),
        engine_id=getattr(transfer, "engine_id", None),
        extra=extra,
        env=env,
    )


def validate_multi_transfer_config(
    transfer: Any, *, env: Mapping[str, str] | None = None
) -> TransferSettings:
    """Validate the ordered combined P/D plus Store MultiConnector contract."""
    if getattr(transfer, "kv_connector", None) != MULTI_CONNECTOR_NAME:
        raise MooncakeContractError(f"Combined mode requires kv_connector={MULTI_CONNECTOR_NAME}")
    role = getattr(transfer, "kv_role", None)
    if role not in PD_ROLES:
        raise MooncakeContractError("MultiConnector kv_role must be kv_producer or kv_consumer")
    module_path = getattr(transfer, "kv_connector_module_path", None)
    if module_path is not None:
        raise MooncakeContractError("MultiConnector must use the pinned upstream module")
    _validate_transfer_policy(transfer)
    engine_id = validate_engine_id(getattr(transfer, "engine_id", None))
    extra = getattr(transfer, "kv_connector_extra_config", None)
    if not isinstance(extra, Mapping):
        raise MooncakeContractError("kv_connector_extra_config must be a mapping")
    unknown = sorted(set(extra) - ALLOWED_MULTI_EXTRA_CONFIG)
    if unknown:
        raise MooncakeContractError("Unsupported MultiConnector config: " + ", ".join(unknown))
    connectors = extra.get("connectors")
    if not isinstance(connectors, (list, tuple)) or len(connectors) != 2:
        raise MooncakeContractError(
            f"MultiConnector requires exactly two ordered children: {PD_CONNECTOR_NAME} then {CONNECTOR_NAME}"
        )
    children = []
    for index, child in enumerate(connectors):
        if not isinstance(child, Mapping):
            raise MooncakeContractError("MultiConnector children must be mappings")
        if "engine_id" in child:
            raise MooncakeContractError(
                "MultiConnector child engine_id is not supported; set top-level engine_id"
            )
        unknown_child = sorted(set(child) - ALLOWED_MULTI_CHILD_CONFIG)
        if unknown_child:
            raise MooncakeContractError(
                "Unsupported MultiConnector child config: " + ", ".join(unknown_child)
            )
        children.append(child)
    first, second = children
    if first.get("kv_connector") != PD_CONNECTOR_NAME:
        raise MooncakeContractError(
            f"MultiConnector child 0 must be {PD_CONNECTOR_NAME}, not {first.get('kv_connector')!r}"
        )
    if second.get("kv_connector") != CONNECTOR_NAME:
        raise MooncakeContractError(
            f"MultiConnector child 1 must be {CONNECTOR_NAME}, not {second.get('kv_connector')!r}"
        )
    first_role = first.get("kv_role")
    if first_role != role:
        raise MooncakeContractError("MultiConnector child 0 kv_role must match the top-level kv_role")
    first_extra = first.get("kv_connector_extra_config", {})
    pd = _pd_settings(role=first_role, engine_id=engine_id, extra=first_extra, env=env)
    store_role = second.get("kv_role")
    allowed_store_roles = ("kv_producer", "kv_both") if role == "kv_producer" else ("kv_consumer",)
    if store_role not in allowed_store_roles:
        raise MooncakeContractError(
            f"MultiConnector Store child kv_role must be one of {allowed_store_roles} "
            f"for top-level kv_role={role}"
        )
    store_extra = second.get("kv_connector_extra_config", None)
    store = validate_extra_config(store_extra, allow_reuse_pd_transfer_engine=True)
    return TransferSettings(
        mode="multi",
        role=role,
        engine_id=engine_id,
        store=store,
        pd=pd,
        store_role=store_role,
        reuse_pd_transfer_engine=store.reuse_pd_transfer_engine,
        children=(PD_CONNECTOR_NAME, CONNECTOR_NAME),
    )


def validate_transfer_config(
    transfer: Any,
    *,
    env: Mapping[str, str] | None = None,
    allow_reuse_pd_transfer_engine: bool = False,
) -> TransferSettings:
    """Validate Store-only, direct P/D or combined Multi mode for Nano or Mini."""
    name = getattr(transfer, "kv_connector", None)
    if name == CONNECTOR_NAME:
        role = getattr(transfer, "kv_role", None)
        if role not in ("kv_producer", "kv_consumer", "kv_both"):
            raise MooncakeContractError("Mooncake Store offload requires a valid kv_role")
        module_path = getattr(transfer, "kv_connector_module_path", None)
        if module_path not in (None, CONNECTOR_MODULE):
            raise MooncakeContractError("Unexpected kv_connector_module_path for project Mooncake connector")
        _validate_transfer_policy(transfer)
        engine_id = validate_engine_id(getattr(transfer, "engine_id", None))
        extra = getattr(transfer, "kv_connector_extra_config", None)
        store = validate_extra_config(extra, allow_reuse_pd_transfer_engine=allow_reuse_pd_transfer_engine)
        return TransferSettings(
            mode="store",
            role=role,
            engine_id=engine_id,
            store=store,
            store_role=role,
            reuse_pd_transfer_engine=store.reuse_pd_transfer_engine,
            children=(CONNECTOR_NAME,),
        )
    if name == PD_CONNECTOR_NAME:
        pd = validate_pd_transfer_config(transfer, env=env)
        return TransferSettings(
            mode="pd",
            role=pd.role,
            engine_id=pd.engine_id,
            pd=pd,
            children=(PD_CONNECTOR_NAME,),
        )
    if name == MULTI_CONNECTOR_NAME:
        return validate_multi_transfer_config(transfer, env=env)
    raise MooncakeContractError(
        f"Unsupported Mooncake kv_connector={name!r}; expected {CONNECTOR_NAME}, "
        f"{PD_CONNECTOR_NAME} or {MULTI_CONNECTOR_NAME}"
    )


def proxy_request_kv_transfer_params(
    stage: Literal["prefill", "decode"],
    request_id: str,
    *,
    bootstrap_addr: str | None = None,
    engine_id: str | None = None,
) -> dict[str, Any]:
    """Build the exact upstream disaggregation proxy kv_transfer_params."""
    if type(request_id) is not str or not request_id or any(ch.isspace() for ch in request_id):
        raise MooncakeContractError("Proxy request_id must be a non-empty token")
    transfer_id = f"xfer-{request_id}"
    if stage == "prefill":
        return {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": transfer_id,
        }
    if stage == "decode":
        if bootstrap_addr is None or engine_id is None:
            raise MooncakeContractError("Decode proxy params require remote bootstrap_addr and engine_id")
        remote_bootstrap = _proxy_bootstrap_url(bootstrap_addr)
        remote_engine_id = validate_engine_id(engine_id, allow_none=False)
        assert remote_engine_id is not None
        return {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "remote_bootstrap_addr": remote_bootstrap,
            "remote_engine_id": remote_engine_id,
            "transfer_id": transfer_id,
        }
    raise MooncakeContractError("Proxy stage must be 'prefill' or 'decode'")


def validate_proxy_kv_transfer_params(
    params: Any,
    stage: Literal["prefill", "decode"],
    *,
    request_id: str | None = None,
    bootstrap_addr: str | None = None,
    engine_id: str | None = None,
) -> None:
    """Validate the upstream proxy request hook payload fail-closed."""
    if not isinstance(params, Mapping):
        raise MooncakeContractError("Proxy kv_transfer_params must be a mapping")
    if stage == "prefill":
        expected_keys = {"do_remote_decode", "do_remote_prefill", "transfer_id"}
    elif stage == "decode":
        expected_keys = {
            "do_remote_decode",
            "do_remote_prefill",
            "remote_bootstrap_addr",
            "remote_engine_id",
            "transfer_id",
        }
    else:
        raise MooncakeContractError("Proxy stage must be 'prefill' or 'decode'")
    if set(params) != expected_keys:
        raise MooncakeContractError(f"Unexpected proxy {stage} kv_transfer_params fields")
    if type(params["do_remote_decode"]) is not bool or type(params["do_remote_prefill"]) is not bool:
        raise MooncakeContractError("Proxy remote prefill/decode flags must be booleans")
    if stage == "prefill":
        if params["do_remote_decode"] is not True or params["do_remote_prefill"] is not False:
            raise MooncakeContractError("Prefill proxy must set do_remote_decode and not prefill")
    else:
        if params["do_remote_decode"] is not False or params["do_remote_prefill"] is not True:
            raise MooncakeContractError("Decode proxy must set do_remote_prefill and not decode")
        remote_bootstrap = validate_proxy_bootstrap_url(params["remote_bootstrap_addr"])
        if bootstrap_addr is not None and remote_bootstrap != _proxy_bootstrap_url(bootstrap_addr):
            raise MooncakeContractError("Proxy decode remote_bootstrap_addr mismatch")
        remote_engine = validate_engine_id(params["remote_engine_id"], allow_none=False)
        if engine_id is not None and remote_engine != engine_id:
            raise MooncakeContractError("Proxy decode remote_engine_id mismatch")
    transfer_id = params["transfer_id"]
    if type(transfer_id) is not str or not transfer_id.startswith("xfer-") or len(transfer_id) <= 5:
        raise MooncakeContractError("Proxy transfer_id must use the xfer-<request_id> format")
    if request_id is not None and transfer_id != f"xfer-{request_id}":
        raise MooncakeContractError("Proxy transfer_id does not match the request id")


def store_lookup_policy(settings: ConnectorSettings | TransferSettings) -> dict[str, float | int]:
    """Return the fixed circuit-breaker limits and configured lookup timeout."""
    if isinstance(settings, TransferSettings):
        if settings.store is None:
            raise MooncakeContractError("Store lookup policy requires a Store child")
        settings = settings.store
    return settings.lookup_policy()


def require_backend(loader: Callable[[str], Any] | None = None) -> Any:
    """Import the pinned Mooncake Store interface, failing closed if absent."""
    load = loader or importlib.import_module
    try:
        module = load("mooncake.store")
    except Exception as exc:
        raise MooncakeContractError("Mooncake Store backend is not importable") from exc
    for symbol in ("MooncakeDistributedStore", "ReplicateConfig"):
        if not hasattr(module, symbol):
            raise MooncakeContractError(f"Mooncake Store backend is missing {symbol}")
    return module


def require_engine(loader: Callable[[str], Any] | None = None) -> Any:
    """Import the pinned Mooncake Transfer Engine interface for P/D transfer."""
    load = loader or importlib.import_module
    try:
        module = load("mooncake.engine")
    except Exception as exc:
        raise MooncakeContractError("Mooncake Transfer Engine backend is not importable") from exc
    if not hasattr(module, "TransferEngine"):
        raise MooncakeContractError("Mooncake Transfer Engine backend is missing TransferEngine")
    return module


# ---------------------------------------------------------------------------
# Reproducible block hashes (mirror vLLM 0.35 hash_block_tokens inputs).
# ---------------------------------------------------------------------------


def _cbor_head(major: int, value: int) -> bytes:
    if value < 24:
        return bytes([(major << 5) | value])
    if value < 1 << 8:
        return bytes([(major << 5) | 24, value])
    if value < 1 << 16:
        return bytes([(major << 5) | 25]) + value.to_bytes(2, "big")
    if value < 1 << 32:
        return bytes([(major << 5) | 26]) + value.to_bytes(4, "big")
    if value < 1 << 64:
        return bytes([(major << 5) | 27]) + value.to_bytes(8, "big")
    raise MooncakeContractError("CBOR integer outside uint64 range")


def canonical_cbor(value: Any) -> bytes:
    """Minimal canonical CBOR encoding for vLLM block-hash inputs."""
    if value is None:
        return b"\xf6"
    if value is False:
        return b"\xf4"
    if value is True:
        return b"\xf5"
    if isinstance(value, int):
        if value >= 0:
            return _cbor_head(0, value)
        return _cbor_head(1, -1 - value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return _cbor_head(2, len(raw)) + raw
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return _cbor_head(3, len(raw)) + raw
    if isinstance(value, (tuple, list)):
        encoded = b"".join(canonical_cbor(item) for item in value)
        return _cbor_head(4, len(value)) + encoded
    if isinstance(value, Mapping):
        pairs = [(canonical_cbor(key), canonical_cbor(item)) for key, item in value.items()]
        pairs.sort(key=lambda pair: (len(pair[0]), pair[0]))
        return _cbor_head(5, len(pairs)) + b"".join(key + item for key, item in pairs)
    raise MooncakeContractError(f"Value type {type(value).__name__} cannot be hashed deterministically")


def hash_object(algo: str, value: Any) -> bytes:
    if algo not in HASH_ALGOS:
        raise MooncakeContractError(
            f"Mooncake requires a reproducible hash algorithm in {HASH_ALGOS}, got {algo!r}"
        )
    if algo == "sha256_cbor":
        data = canonical_cbor(value)
    else:
        data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    return hashlib.sha256(data).digest()


def none_hash(algo: str) -> bytes:
    """vLLM's deterministic NONE_HASH for the selected hash algorithm."""
    return hash_object(algo, "vllm-none-hash")


def block_hash_chain(
    algo: str,
    tokens: Sequence[int],
    block_size: int,
    *,
    lookahead_tokens: int = 0,
) -> tuple[bytes, ...]:
    """Hash full blocks with vLLM 0.35's tuple shape and fixed seed.

    Nano and Mini are text-only under this contract, so MM, LoRA, cache salt
    and prompt embeddings are absent. Nano MTP depth 1/2 sets one
    hash-lookahead token and adds ``(None, next_token)`` to each block hash
    input; Mini target-only and DSpark both use no hash lookahead.
    """
    if type(block_size) is not int or block_size <= 0:
        raise MooncakeContractError("Invalid Mooncake hash block size")
    if type(lookahead_tokens) is not int or lookahead_tokens < 0:
        raise MooncakeContractError("Invalid Mooncake hash lookahead")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise MooncakeContractError("Request tokens must be non-negative integers")
    usable = len(tokens) - lookahead_tokens
    if usable < block_size:
        return ()
    parent: bytes | None = None
    hashes: list[bytes] = []
    for end in range(block_size, usable + 1, block_size):
        start = end - block_size
        block_tokens = tuple(tokens[start:end])
        if lookahead_tokens:
            extra_keys: tuple[Any, ...] | None = (None, *tokens[end : end + lookahead_tokens])
        else:
            extra_keys = None
        # vLLM's hash_block_tokens uses the previous hash, or NONE_HASH when falsy.
        parent_for_hash = parent if parent else none_hash(algo)
        parent = hash_object(algo, (parent_for_hash, block_tokens, extra_keys))
        hashes.append(parent)
    return tuple(hashes)


def validate_request_hashes(
    contract: "LayoutContract",
    tokens: Sequence[int],
    block_hashes: Sequence[bytes],
) -> tuple[bytes, ...]:
    """Fail closed when vLLM's request hashes differ from the contract/recompute."""
    if isinstance(block_hashes, (str, bytes)) or block_hashes is None:
        raise MooncakeContractError("Request block_hashes must be a sequence of 32-byte hashes")
    hashes = list(block_hashes)
    if any(type(value) is not bytes or len(value) != 32 for value in hashes):
        raise MooncakeContractError("Request block_hashes must be 32-byte SHA-256 digests")
    expected = block_hash_chain(
        contract.hash_algo,
        tokens,
        contract.hash_block_size,
        lookahead_tokens=contract.hash_lookahead_tokens,
    )
    if len(hashes) != len(expected):
        raise MooncakeContractError(
            f"Request block hash count mismatch: got {len(hashes)}, expected {len(expected)}"
        )
    for index, (actual, wanted) in enumerate(zip(hashes, expected, strict=True)):
        if actual != wanted:
            raise MooncakeContractError(f"Request block hash mismatch at block {index}")
    return expected


# ---------------------------------------------------------------------------
# Shared layout/state contract (Nano now; Mini extends the same structures).
# ---------------------------------------------------------------------------


def attention_signature(
    *,
    content_bytes: int,
    page_bytes: int,
    dtype: str,
    num_heads: int,
    head_size: int,
    max_tp_shards: int | None,
    tokens_per_state: Any,
    role: str | None = None,
) -> str:
    suffix = "" if role is None else f":role={role}"
    return (
        f"attention:{dtype}:heads={num_heads}:head={head_size}:content={content_bytes}:"
        f"page={page_bytes}:shards={max_tp_shards}:tps={tokens_per_state}{suffix}"
    )


def conv_signature(
    *,
    content_bytes: int,
    page_bytes: int,
    dtype: str,
    num_heads: int,
    head_size: int,
    max_tp_shards: int | None,
    tokens_per_state: Any,
    role: str | None = None,
) -> str:
    suffix = "" if role is None else f":role={role}"
    return (
        f"conv:{dtype}:heads={num_heads}:head={head_size}:content={content_bytes}:"
        f"page={page_bytes}:shards={max_tp_shards}:tps={tokens_per_state}{suffix}"
    )


def mamba_signature(
    *,
    mamba_type: str,
    shapes: tuple[tuple[int, ...], ...],
    dtypes: tuple[str, ...],
    content_bytes: int,
    page_bytes: int,
    alignment: int,
    tp_replicated: bool,
    block_size: int,
) -> str:
    return (
        f"mamba:{mamba_type}:shapes={shapes}:dtypes={dtypes}:content={content_bytes}:"
        f"page={page_bytes}:align={alignment}:replicated={tp_replicated}:block={block_size}"
    )


@dataclass(frozen=True)
class StateSpec:
    """One model cache layer's contracted state shape and store key role."""

    layer: str
    role: Literal["target", "draft"]
    kind: str
    page_bytes: int
    signature: str


@dataclass(frozen=True)
class GroupSpec:
    """One vLLM KVCacheGroup under the project contract."""

    role: Literal["target", "draft", "mixed"]
    kind: str
    layers: tuple[str, ...]
    block_size: int
    page_bytes: int
    manager: str
    prefix_cacheable: bool
    states: tuple[StateSpec, ...]
    options: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class LayoutContract:
    family: str
    architecture: str
    version: int
    model_name: str
    model_identity: str
    build_identity: str
    tp_size: int
    depth: int
    block_size: int
    hash_block_size: int
    hash_algo: str
    hash_lookahead_tokens: int
    groups: tuple[GroupSpec, ...]
    kv_cache_layout: str = ""
    cache_hit_alignment_tokens: int | None = None
    max_model_len: int | None = None
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        groups = []
        for group in self.groups:
            entry = {
                "role": group.role,
                "kind": group.kind,
                "layers": list(group.layers),
                "block_size": group.block_size,
                "page_bytes": group.page_bytes,
                "manager": group.manager,
                "prefix_cacheable": group.prefix_cacheable,
                "states": [
                    {
                        "layer": state.layer,
                        "role": state.role,
                        "kind": state.kind,
                        "page_bytes": state.page_bytes,
                        "signature": state.signature,
                    }
                    for state in group.states
                ],
            }
            if group.options:
                entry["options"] = [list(item) for item in group.options]
            groups.append(entry)
        canonical = {
            "family": self.family,
            "architecture": self.architecture,
            "version": self.version,
            "model_name": self.model_name,
            "model_identity": self.model_identity,
            "build_identity": self.build_identity,
            "tp_size": self.tp_size,
            "depth": self.depth,
            "block_size": self.block_size,
            "hash_block_size": self.hash_block_size,
            "hash_algo": self.hash_algo,
            "hash_lookahead_tokens": self.hash_lookahead_tokens,
            "groups": groups,
        }
        if self.kv_cache_layout:
            canonical["kv_cache_layout"] = self.kv_cache_layout
        if self.cache_hit_alignment_tokens is not None:
            canonical["cache_hit_alignment_tokens"] = self.cache_hit_alignment_tokens
        if self.max_model_len is not None:
            canonical["max_model_len"] = self.max_model_len
        raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "fingerprint", hashlib.sha256(raw.encode("utf-8")).hexdigest())

    @property
    def states(self) -> tuple[StateSpec, ...]:
        return tuple(state for group in self.groups for state in group.states)


def effective_namespace(contract: LayoutContract, user_namespace: str) -> str:
    """Derive the stock cache_prefix, binding namespace to layout/build identity."""
    namespace = validate_namespace(user_namespace)
    effective = f"cdna2.{contract.family}.v{contract.version}.{contract.fingerprint[:32]}.{namespace}"
    if len(effective) > 160:
        raise MooncakeContractError("Effective Mooncake namespace is too long")
    return effective


def group_index(
    contract: LayoutContract,
    *,
    layer: str | None = None,
    role: str | None = None,
    kind: str | None = None,
) -> int:
    matches = []
    for index, group in enumerate(contract.groups):
        if layer is not None and layer not in group.layers:
            continue
        if role is not None and group.role != role and role not in {state.role for state in group.states}:
            continue
        if kind is not None and group.kind != kind:
            continue
        matches.append(index)
    if not matches:
        raise MooncakeContractError("Missing contracted cache group")
    if len(matches) != 1:
        raise MooncakeContractError("Ambiguous cache group; specify a layer")
    return matches[0]


def state_key(
    contract: LayoutContract,
    user_namespace: str,
    *,
    layer: str,
    chunk_hash: bytes,
    tp_rank: int = 0,
    pcp_rank: int = 0,
    dcp_rank: int = 0,
    pp_rank: int = 0,
) -> str:
    """Build the exact stock MooncakeStore rank-local key for a layer's group."""
    if type(chunk_hash) is not bytes or len(chunk_hash) != 32:
        raise MooncakeContractError("Chunk hash must be a 32-byte SHA-256 digest")
    for name, value in (
        ("tp_rank", tp_rank),
        ("pcp_rank", pcp_rank),
        ("dcp_rank", dcp_rank),
        ("pp_rank", pp_rank),
    ):
        if type(value) is not int or value < 0:
            raise MooncakeContractError(f"Invalid {name}")
    gid = group_index(contract, layer=layer)
    prefix = effective_namespace(contract, user_namespace)
    return (
        f"{prefix}@{contract.model_name}@tp_rank:{tp_rank}@pcp{pcp_rank}"
        f"@dcp{dcp_rank}@pp_rank:{pp_rank}@group:{gid}@{chunk_hash.hex()}"
    )


def validate_layout(contract: LayoutContract, actual: Sequence[GroupSpec]) -> None:
    """Compare observed KVCacheConfig groups with the pinned contract exactly."""
    if not isinstance(actual, (tuple, list)):
        raise MooncakeContractError("Observed KV cache groups must be a sequence")
    actual_tuple = tuple(actual)
    if len(actual_tuple) != len(contract.groups):
        raise MooncakeContractError(
            f"KV cache group count mismatch: got {len(actual_tuple)}, expected {len(contract.groups)}"
        )
    for index, (got, want) in enumerate(zip(actual_tuple, contract.groups, strict=True)):
        if got != want:
            if got.role != want.role or got.kind != want.kind:
                detail = f"role/kind {got.role}/{got.kind} != {want.role}/{want.kind}"
            elif got.layers != want.layers:
                detail = "layer order or membership differs"
            elif got.block_size != want.block_size:
                detail = f"block size {got.block_size} != {want.block_size}"
            elif got.manager != want.manager:
                detail = f"manager {got.manager} != {want.manager}"
            elif got.prefix_cacheable != want.prefix_cacheable:
                detail = "prefix-cacheable group policy differs"
            elif got.page_bytes != want.page_bytes:
                detail = f"group page bytes {got.page_bytes} != {want.page_bytes}"
            elif got.options != want.options:
                detail = "manager options differ"
            elif got.states != want.states:
                detail = "state signature or layer order differs"
            else:
                detail = "group contract differs"
            raise MooncakeContractError(f"Incompatible KV cache group {index}: {detail}")


def _nano_layer_names() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    from vllm_cdna2.models.mistral5_nano.layout import layers

    recurrent: list[str] = []
    sparse: list[str] = []
    activation: list[str] = []
    for index, kind, _ in layers():
        if kind == "-":
            continue
        name = f"model.layers.{index}.attention"
        if kind == "M":
            recurrent.append(name)
        elif kind == "*":
            sparse.append(name)
        else:
            activation.append(name)
    return tuple(recurrent), tuple(sparse), tuple(activation), (NANO_DRAFT_LAYER,)


def nano_recurrent_page_bytes(depth: int) -> int:
    if type(depth) is not int or depth not in (0, 1, 2, 3):
        raise MooncakeContractError("Nano MTP depth must be 0, 1, 2 or 3 for layout sizing")
    conv_shape = (3 + depth, 16896)
    memory_shape = (24, 64, 128)
    return conv_shape[0] * conv_shape[1] * 2 + memory_shape[0] * memory_shape[1] * memory_shape[2] * 4


def nano_packed_block_size(depth: int) -> int:
    if type(depth) is not int or depth not in (0, 1, 2, 3):
        raise MooncakeContractError("Nano MTP depth must be 0, 1, 2 or 3 for layout sizing")
    mamba_page = nano_recurrent_page_bytes(depth)
    row = NANO_SPARSE_LAYERS * NANO_SPARSE_BYTES + (NANO_DRAFT_BYTES if depth else 0)
    minimum = (NANO_SPARSE_LAYERS * mamba_page + row - 1) // row
    return ((minimum + NANO_BLOCK_ALIGN - 1) // NANO_BLOCK_ALIGN) * NANO_BLOCK_ALIGN


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def nano_contract(
    *,
    depth: int,
    block_size: int | None = None,
    tp_size: int = 1,
    model_name: str,
    model_identity: str = "",
    build_identity: str,
    hash_algo: str = DEFAULT_HASH_ALGO,
) -> LayoutContract:
    """Build the pinned Nano KV/MTP layout used by the project connector."""
    if type(depth) is not int or depth not in (0, 1, 2, 3):
        raise MooncakeContractError("Nano MTP depth must be 0, 1, 2 or 3")
    if depth > 2:
        raise MooncakeContractError("Nano MTP depth is limited to 0, 1 or 2")
    if type(tp_size) is not int or tp_size not in (1, 2):
        raise MooncakeContractError("Nano requires TP1 or TP2")
    if hash_algo not in HASH_ALGOS:
        raise MooncakeContractError(
            f"Mooncake requires a reproducible hash algorithm in {HASH_ALGOS}, got {hash_algo!r}"
        )
    if type(model_name) is not str or not MODEL_NAME_PATTERN.fullmatch(model_name):
        raise MooncakeContractError("Invalid model name for Mooncake namespace")
    if not isinstance(build_identity, str) or not build_identity.strip():
        raise MooncakeContractError("Mooncake layout requires a build identity")
    if not isinstance(model_identity, str):
        raise MooncakeContractError("Mooncake model identity must be a string")

    minimum = nano_packed_block_size(depth)
    if block_size is None:
        block_size = minimum
    if type(block_size) is not int or block_size < minimum or block_size % NANO_BLOCK_ALIGN:
        raise MooncakeContractError(
            f"Nano hybrid block size must be a multiple of {NANO_BLOCK_ALIGN} and >= {minimum}"
        )

    recurrent_names, sparse_names, activation_names, _ = _nano_layer_names()
    if (
        len(recurrent_names) != NANO_MAMBA_LAYERS
        or len(sparse_names) != NANO_SPARSE_LAYERS
        or activation_names
        or set(recurrent_names) & set(sparse_names)
        or NANO_DRAFT_LAYER in recurrent_names + sparse_names
    ):
        raise MooncakeContractError("Pinned Nano cache layer inventory changed")

    mamba_page = nano_recurrent_page_bytes(depth)
    sparse_page = NANO_SPARSE_BYTES * block_size
    draft_page = NANO_DRAFT_BYTES * block_size

    mamba_state = mamba_signature(
        mamba_type="GDN_ATTN",
        shapes=((3 + depth, 16896), (24, 64, 128)),
        dtypes=("torch.bfloat16", "torch.float32"),
        content_bytes=mamba_page,
        page_bytes=mamba_page,
        alignment=1,
        tp_replicated=True,
        block_size=block_size,
    )
    attention_state = attention_signature(
        content_bytes=NANO_SPARSE_BYTES,
        page_bytes=sparse_page,
        dtype="uint8",
        num_heads=1,
        head_size=256,
        max_tp_shards=1,
        tokens_per_state=1,
    )
    draft_state = attention_signature(
        content_bytes=NANO_DRAFT_BYTES,
        page_bytes=draft_page,
        dtype="uint8",
        num_heads=1,
        head_size=256,
        max_tp_shards=1,
        tokens_per_state=1,
    )

    # vLLM packs block-outermost groups: Mamba layers form state groups sized
    # to the widest attention bucket, while target sparse and MTP draft layers
    # share the last attention block table as distinct layer regions.
    attention_group_page = NANO_SPARSE_LAYERS * sparse_page + (draft_page if depth else 0)
    anchor = max(mamba_page, attention_group_page)
    states_per_block = max(anchor // mamba_page, 1)
    mamba_groups = _ceil_div(NANO_MAMBA_LAYERS, states_per_block)

    groups: list[GroupSpec] = []
    for group_id in range(mamba_groups):
        layers = recurrent_names[group_id::mamba_groups]
        states = tuple(
            StateSpec(
                layer=name,
                role="target",
                kind="mamba",
                page_bytes=mamba_page,
                signature=mamba_state,
            )
            for name in layers
        )
        groups.append(
            GroupSpec(
                role="target",
                kind="mamba",
                layers=layers,
                block_size=block_size,
                page_bytes=len(layers) * mamba_page,
                manager="MambaManager",
                prefix_cacheable=True,
                states=states,
            )
        )

    attention_states = [
        StateSpec(
            layer=name,
            role="target",
            kind="attention",
            page_bytes=sparse_page,
            signature=attention_state,
        )
        for name in sparse_names
    ]
    attention_layers = list(sparse_names)
    if depth:
        attention_layers.append(NANO_DRAFT_LAYER)
        attention_states.append(
            StateSpec(
                layer=NANO_DRAFT_LAYER,
                role="draft",
                kind="attention",
                page_bytes=draft_page,
                signature=draft_state,
            )
        )
    groups.append(
        GroupSpec(
            role="mixed" if depth else "target",
            kind="attention",
            layers=tuple(attention_layers),
            block_size=block_size,
            page_bytes=attention_group_page,
            manager="FullAttentionManager",
            prefix_cacheable=True,
            states=tuple(attention_states),
        )
    )

    return LayoutContract(
        family="nano",
        architecture=NANO_TARGET,
        version=CONTRACT_VERSION,
        model_name=model_name,
        model_identity=model_identity,
        build_identity=build_identity,
        tp_size=tp_size,
        depth=depth,
        block_size=block_size,
        hash_block_size=block_size,
        hash_algo=hash_algo,
        hash_lookahead_tokens=1 if depth else 0,
        groups=tuple(groups),
    )


def validate_heterogeneous_pd_profile(
    *,
    family: str,
    local_tp_size: int,
    depth: int,
    mode: str,
    peer_tp_size: int | None,
) -> None:
    """Fail closed on unsupported asymmetric tensor-parallel P/D profiles.

    ``peer_tp_size`` is an optional role-side declaration in direct P/D
    (MooncakeConnector) or MultiConnector child 0 extras. When absent the
    existing local-only admission behavior is preserved. When declared, Nano
    admits target-only direct P/D between TP1 and TP2 (same-TP declarations
    keep the existing profile rules), rejects non-divisible/unsupported TP
    sizes and rejects heterogeneous combined Store mode because the project
    Store layout fingerprint and keys are TP-local. Mini remains TP1-only.
    """
    if peer_tp_size is None:
        return
    if type(peer_tp_size) is not int or peer_tp_size < 1:
        raise MooncakeContractError("MooncakeConnector peer_tp_size must be a positive integer")
    if type(local_tp_size) is not int or local_tp_size < 1:
        raise MooncakeContractError("Mooncake P/D local tensor parallel size must be positive")
    if peer_tp_size == local_tp_size:
        return
    if max(local_tp_size, peer_tp_size) % min(local_tp_size, peer_tp_size) != 0:
        raise MooncakeContractError(
            f"Heterogeneous P/D requires divisible TP sizes (local={local_tp_size}, peer={peer_tp_size})"
        )
    if family == "mini":
        raise MooncakeContractError("Mini P/D supports TP1 only; heterogeneous TP is unsupported")
    if family != "nano":
        raise MooncakeContractError("Unsupported model family for heterogeneous P/D")
    if local_tp_size not in (1, 2) or peer_tp_size not in (1, 2):
        raise MooncakeContractError("Nano heterogeneous P/D supports only TP1 and TP2")
    if depth != 0:
        raise MooncakeContractError("Nano heterogeneous TP P/D supports target-only depth 0 only")
    if mode != "pd":
        raise MooncakeContractError(
            "Nano heterogeneous TP combined MultiConnector/Store offload is unsupported; "
            "use direct P/D or same-TP endpoints"
        )


def validate_nano_model_config(
    config: Any,
    *,
    draft: bool = False,
    require_resolved_layout: bool = True,
    allow_reuse_pd_transfer_engine: bool = False,
    env: Mapping[str, str] | None = None,
) -> TransferSettings:
    """Strict model-side admission for opt-in Nano Mooncake offload.

    ``require_resolved_layout`` may be false only during model construction,
    before the platform aligns the hybrid block size and sets
    ``mamba_block_size``. Connector admission always requires the resolved
    layout, so an unresolved model cannot bypass the contract.
    """
    model = getattr(config, "model_config", None)
    if model is None or getattr(model, "enforce_eager", None) is not True:
        raise MooncakeContractError("Nano Mooncake requires eager execution")
    if str(getattr(model, "dtype", "")).removeprefix("torch.") != "bfloat16":
        raise MooncakeContractError("Nano Mooncake requires BF16 model dtype")
    cache = config.cache_config
    if getattr(cache, "enable_prefix_caching", None) is not True:
        raise MooncakeContractError("Nano Mooncake offload requires prefix caching enabled")
    if getattr(cache, "use_replayssm", None) is not False:
        raise MooncakeContractError("Nano Mooncake offload does not support ReplaySSM")
    hash_algo = getattr(cache, "prefix_caching_hash_algo", None)
    if hash_algo not in HASH_ALGOS:
        raise MooncakeContractError(
            f"Nano Mooncake offload requires prefix_caching_hash_algo in {HASH_ALGOS}"
        )
    depth = getattr(config, "num_speculative_tokens", None)
    if type(depth) is not int or depth not in (0, 1, 2):
        raise MooncakeContractError("Nano MTP depth must be 0, 1 or 2")
    if require_resolved_layout:
        block_size = getattr(cache, "block_size", None)
        if type(block_size) is not int or block_size % NANO_BLOCK_ALIGN:
            raise MooncakeContractError(f"Nano Mooncake block size must be a multiple of {NANO_BLOCK_ALIGN}")
        minimum = nano_packed_block_size(depth)
        if block_size < minimum:
            raise MooncakeContractError(f"Nano hybrid block size must be >= {minimum}")
        if getattr(cache, "mamba_block_size", None) != block_size:
            raise MooncakeContractError("Nano Mooncake requires mamba_block_size == block_size")
        prefix_match = getattr(cache, "prefix_match_unit", None)
        if prefix_match not in (None, block_size):
            raise MooncakeContractError(
                "Nano Mooncake requires prefix_match_unit unset or equal to block_size"
            )
    expected_lookahead = 1 if depth else 0
    if getattr(config, "num_hash_lookahead_tokens", None) != expected_lookahead:
        raise MooncakeContractError(f"Nano Mooncake requires num_hash_lookahead_tokens={expected_lookahead}")
    scheduler = getattr(config, "scheduler_config", None)
    if scheduler is None or getattr(scheduler, "disable_hybrid_kv_cache_manager", None) is not False:
        raise MooncakeContractError("Nano Mooncake requires the hybrid KV cache manager")
    parallel = config.parallel_config
    tp_size = getattr(parallel, "tensor_parallel_size", 1)
    if tp_size not in (1, 2):
        raise MooncakeContractError("Nano requires TP1 or TP2")
    if tp_size == 2 and depth not in (0, 1):
        raise MooncakeContractError("Nano TP2 supports at most one MTP proposal")
    if (
        getattr(parallel, "pipeline_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or getattr(parallel, "enable_expert_parallel", False) is not False
    ):
        raise MooncakeContractError("Nano Mooncake requires PP=CP=1 and no expert parallel")

    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is None:
        raise MooncakeContractError("Nano Mooncake offload requires kv_transfer_config")
    settings = validate_transfer_config(
        transfer,
        env=env,
        allow_reuse_pd_transfer_engine=allow_reuse_pd_transfer_engine,
    )
    if settings.pd is not None:
        validate_heterogeneous_pd_profile(
            family="nano",
            local_tp_size=tp_size,
            depth=depth,
            mode=settings.mode,
            peer_tp_size=settings.pd.peer_tp_size,
        )
    return settings


# ---------------------------------------------------------------------------
# Mini hybrid conv/attention and DSpark draft-state contract (#119).
# ---------------------------------------------------------------------------


def _mini_target_layer_names() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    conv: list[str] = []
    local: list[str] = []
    full: list[str] = []
    local_layers = set(MINI_LOCAL_LAYERS)
    core_layers = set(MINI_LOOP_CORE)
    for index in range(MINI_LAYERS):
        passes = 3 if index in core_layers else 1
        for pass_idx in range(passes):
            suffix = "" if pass_idx == 0 else f".pass{pass_idx}"
            conv.append(f"model.layers.{index}.conv_state{suffix}")
        for pass_idx in range(1, passes):
            name = f"model.layers.{index}.attn.pass{pass_idx}"
            (local if index in local_layers else full).append(name)
        name = f"model.layers.{index}.attn"
        (local if index in local_layers else full).append(name)
    if (
        len(conv) != MINI_VISITS
        or len(local) != 40
        or len(full) != 8
        or len(MINI_DRAFT_LAYER_NAMES) != MINI_DRAFT_LAYERS
        or set(MINI_LOCAL_LAYERS) | set(MINI_FULL_LAYERS) != set(range(MINI_LAYERS))
        or set(MINI_LOCAL_LAYERS) & set(MINI_FULL_LAYERS)
    ):
        raise MooncakeContractError("Pinned Mini cache layer inventory changed")
    return tuple(conv), tuple(local), tuple(full)


def _mini_split_layers(layers: tuple[str, ...], group_size: int) -> tuple[tuple[str, ...], ...]:
    num_groups = _ceil_div(len(layers), group_size)
    return tuple(tuple(layers[i::num_groups]) for i in range(num_groups))


def _mini_group_size(counts: list[int]) -> int:
    minimum = min(counts)
    maximum = max(counts)
    return maximum if maximum < minimum * 1.5 else minimum


def mini_contract(
    *,
    depth: int,
    max_model_len: int = MINI_MAX_MODEL_LEN_4K,
    block_size: int = MINI_ATTENTION_BLOCK_SIZE,
    tp_size: int = 1,
    model_name: str,
    model_identity: str = "",
    build_identity: str,
    hash_algo: str = DEFAULT_HASH_ALGO,
) -> LayoutContract:
    """Build the pinned Mini hybrid/DSpark layout used by the project connector.

    ``depth`` is 0 for the target-only Mini and 7 for the bundled DSpark
    drafter. The contracted layout is vLLM 0.35's default layer-compact LBNHC
    packing of the unified 131072-byte pages: conv groups have 8-token blocks
    and all attention/draft groups have 32-token blocks, so request hashes are
    computed every 8 tokens with no lookahead.
    """
    if type(depth) is not int or depth not in (0, MINI_DRAFT_TOKENS):
        raise MooncakeContractError("Mini Mooncake depth must be 0 or 7 (official DSpark)")
    if type(max_model_len) is not int or max_model_len not in (
        MINI_MAX_MODEL_LEN_4K,
        MINI_MAX_MODEL_LEN_256K,
    ):
        raise MooncakeContractError(
            "Mini Mooncake supports only the official 4K (4096) or packed 256K (262928) profiles"
        )
    if depth == 0 and max_model_len != MINI_MAX_MODEL_LEN_4K:
        raise MooncakeContractError("Mini Mooncake target-only profile requires max_model_len=4096")
    if type(tp_size) is not int or tp_size != 1:
        raise MooncakeContractError("Mini Mooncake requires TP1")
    if type(block_size) is not int or block_size != MINI_ATTENTION_BLOCK_SIZE:
        raise MooncakeContractError("Mini Mooncake requires base block_size=32")
    if hash_algo not in HASH_ALGOS:
        raise MooncakeContractError(
            f"Mooncake requires a reproducible hash algorithm in {HASH_ALGOS}, got {hash_algo!r}"
        )
    if type(model_name) is not str or not MODEL_NAME_PATTERN.fullmatch(model_name):
        raise MooncakeContractError("Invalid model name for Mooncake namespace")
    if not isinstance(build_identity, str) or not build_identity.strip():
        raise MooncakeContractError("Mooncake layout requires a build identity")
    if not isinstance(model_identity, str):
        raise MooncakeContractError("Mooncake model identity must be a string")

    conv_names, local_names, full_names = _mini_target_layer_names()
    sizing = [len(conv_names), len(local_names), len(full_names) + (1 if depth else 0)]
    group_size = _mini_group_size(sizing)
    conv_groups = _mini_split_layers(conv_names, group_size)
    local_groups = _mini_split_layers(local_names, group_size)
    full_layers = full_names + ((MINI_DRAFT_LAYER_NAMES[1],) if depth else ())
    full_groups = _mini_split_layers(full_layers, group_size)

    conv_state_signature = conv_signature(
        content_bytes=MINI_CONV_CONTENT_BYTES,
        page_bytes=MINI_PAGE_BYTES,
        dtype="bfloat16",
        num_heads=MINI_NUM_HEADS,
        head_size=MINI_CONV_HEAD_SIZE,
        max_tp_shards=None,
        tokens_per_state=1,
        role="target",
    )
    target_signature = attention_signature(
        content_bytes=MINI_ATTENTION_CONTENT_BYTES,
        page_bytes=MINI_PAGE_BYTES,
        dtype="bfloat16",
        num_heads=MINI_NUM_HEADS,
        head_size=MINI_ATTENTION_HEAD_SIZE,
        max_tp_shards=None,
        tokens_per_state=1,
        role="target",
    )
    draft_signature = attention_signature(
        content_bytes=MINI_ATTENTION_CONTENT_BYTES,
        page_bytes=MINI_PAGE_BYTES,
        dtype="bfloat16",
        num_heads=MINI_NUM_HEADS,
        head_size=MINI_ATTENTION_HEAD_SIZE,
        max_tp_shards=None,
        tokens_per_state=1,
        role="draft",
    )

    groups: list[GroupSpec] = []
    for layers in conv_groups:
        states = tuple(
            StateSpec(
                layer=name,
                role="target",
                kind="conv",
                page_bytes=MINI_PAGE_BYTES,
                signature=conv_state_signature,
            )
            for name in layers
        )
        groups.append(
            GroupSpec(
                role="target",
                kind="conv",
                layers=layers,
                block_size=MINI_CONV_BLOCK_SIZE,
                page_bytes=len(layers) * MINI_PAGE_BYTES,
                manager="SlidingWindowManager",
                prefix_cacheable=True,
                states=states,
                options=MINI_CONV_MANAGER_OPTIONS,
            )
        )
    for layers in local_groups:
        states = tuple(
            StateSpec(
                layer=name,
                role="target",
                kind="attention",
                page_bytes=MINI_PAGE_BYTES,
                signature=target_signature,
            )
            for name in layers
        )
        groups.append(
            GroupSpec(
                role="target",
                kind="attention",
                layers=layers,
                block_size=MINI_ATTENTION_BLOCK_SIZE,
                page_bytes=len(layers) * MINI_PAGE_BYTES,
                manager="SlidingWindowManager",
                prefix_cacheable=True,
                states=states,
                options=MINI_LOCAL_MANAGER_OPTIONS,
            )
        )
    for layers in full_groups:
        states = []
        for name in layers:
            role = "draft" if depth and name == MINI_DRAFT_LAYER_NAMES[1] else "target"
            states.append(
                StateSpec(
                    layer=name,
                    role=role,
                    kind="attention",
                    page_bytes=MINI_PAGE_BYTES,
                    signature=draft_signature if role == "draft" else target_signature,
                )
            )
        groups.append(
            GroupSpec(
                role="mixed" if depth else "target",
                kind="attention",
                layers=layers,
                block_size=MINI_ATTENTION_BLOCK_SIZE,
                page_bytes=len(layers) * MINI_PAGE_BYTES,
                manager="FullAttentionManager",
                prefix_cacheable=True,
                states=tuple(states),
                options=(),
            )
        )
    if depth:
        draft_local_layers = tuple(MINI_DRAFT_LAYER_NAMES[index] for index in MINI_DRAFT_LOCAL_LAYERS)
        draft_local_groups = _mini_split_layers(draft_local_layers, group_size)
        for layers in draft_local_groups:
            states = tuple(
                StateSpec(
                    layer=name,
                    role="draft",
                    kind="attention",
                    page_bytes=MINI_PAGE_BYTES,
                    signature=draft_signature,
                )
                for name in layers
            )
            groups.append(
                GroupSpec(
                    role="draft",
                    kind="attention",
                    layers=layers,
                    block_size=MINI_ATTENTION_BLOCK_SIZE,
                    page_bytes=len(layers) * MINI_PAGE_BYTES,
                    manager="DFlashSlidingWindowManager",
                    prefix_cacheable=True,
                    states=states,
                    options=MINI_DFLASH_MANAGER_OPTIONS,
                )
            )

    return LayoutContract(
        family="mini",
        architecture=MINI_TARGET,
        version=CONTRACT_VERSION,
        model_name=model_name,
        model_identity=model_identity,
        build_identity=build_identity,
        tp_size=tp_size,
        depth=depth,
        block_size=block_size,
        hash_block_size=MINI_HASH_BLOCK_SIZE,
        hash_algo=hash_algo,
        hash_lookahead_tokens=0,
        groups=tuple(groups),
        kv_cache_layout=MINI_LAYOUT,
        cache_hit_alignment_tokens=MINI_CACHE_HIT_ALIGNMENT,
        max_model_len=max_model_len,
    )


def _mini_text_config(hf_config: Any) -> Any:
    text = getattr(hf_config, "text_config", None)
    if text is None:
        raise MooncakeContractError("Mini Mooncake requires the Inkling 2 Mini text config")
    for field_name, expected in MINI_TARGET_TEXT_FIELDS.items():
        if getattr(text, field_name, None) != expected:
            raise MooncakeContractError(f"Mini Mooncake unsupported text geometry field {field_name}")
    local = getattr(text, "local_layer_ids", None)
    if (
        not isinstance(local, (list, tuple))
        or any(type(index) is not int for index in local)
        or sorted(local) != list(MINI_LOCAL_LAYERS)
        or len(local) != len(MINI_LOCAL_LAYERS)
    ):
        raise MooncakeContractError("Mini Mooncake unsupported local layer inventory")
    if getattr(text, "loop_share_cache", False) is not False:
        raise MooncakeContractError("Mini Mooncake requires loop_share_cache=False")
    if getattr(text, "num_loop_passes", None) != 3:
        raise MooncakeContractError("Mini Mooncake requires three loop passes")
    loop_core = getattr(text, "loop_core_layers", None)
    if loop_core is None:
        loop_config = getattr(text, "loop_config", None)
        if isinstance(loop_config, Mapping):
            start, end = loop_config.get("core_start"), loop_config.get("core_end")
            if type(start) is int and type(end) is int:
                loop_core = range(start, end)
    if not isinstance(loop_core, (range, list, tuple)) or tuple(loop_core) != tuple(MINI_LOOP_CORE):
        raise MooncakeContractError("Mini Mooncake requires loop core layers 6..17")
    return text


def _mini_draft_config(spec: Any, *, target_parallel: Any, max_model_len: int) -> Any:
    if getattr(spec, "method", None) != "dspark" or getattr(spec, "custom_method", None):
        raise MooncakeContractError("Mini Mooncake supports only the official DSpark speculation")
    if getattr(spec, "num_speculative_tokens", None) != MINI_DRAFT_TOKENS:
        raise MooncakeContractError("Mini Mooncake DSpark requires seven speculative tokens")
    if getattr(spec, "draft_sample_method", None) not in ("greedy", "probabilistic"):
        raise MooncakeContractError("Mini Mooncake DSpark requires a supported draft sampler")
    if getattr(spec, "rejection_sample_method", None) != "standard":
        raise MooncakeContractError("Mini Mooncake DSpark requires standard rejection")
    for name in (
        "enable_adaptive_verification",
        "prefill_context_kv_only",
        "use_local_argmax_reduction",
    ):
        if getattr(spec, name, False):
            raise MooncakeContractError(f"Mini Mooncake DSpark does not support {name}")
    if getattr(spec, "kv_cache_dtype", "auto") not in ("auto", "bfloat16"):
        raise MooncakeContractError("Mini Mooncake DSpark requires BF16 draft KV")
    for name in ("quantization", "draft_lm_head_quantization", "dspark_draft_topk"):
        if getattr(spec, name, None) is not None:
            raise MooncakeContractError(f"Mini Mooncake DSpark does not support {name}")
    if getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None:
        raise MooncakeContractError("Mini Mooncake DSpark requires fixed proposal width")
    if getattr(spec, "draft_tensor_parallel_size", 1) != 1:
        raise MooncakeContractError("Mini Mooncake DSpark requires draft TP1")
    if getattr(spec, "draft_load_config", None) is not None:
        raise MooncakeContractError("Mini Mooncake DSpark does not support draft_load_config")
    if getattr(target_parallel, "data_parallel_size", 1) != 1:
        raise MooncakeContractError("Mini Mooncake requires data parallel size 1")
    draft = getattr(spec, "draft_model_config", None)
    if draft is None:
        raise MooncakeContractError("Mini Mooncake DSpark requires a draft model config")
    spec_model = getattr(spec, "model", None)
    draft_model = getattr(draft, "model", None)
    if not isinstance(spec_model, str) or spec_model != draft_model:
        raise MooncakeContractError("Mini Mooncake DSpark requires one local draft model snapshot")
    if str(getattr(draft, "dtype", "")).removeprefix("torch.") != "bfloat16":
        raise MooncakeContractError("Mini Mooncake DSpark requires a BF16 draft model")
    if getattr(draft, "quantization", None) is not None:
        raise MooncakeContractError("Mini Mooncake DSpark requires an unquantized draft model")
    hf = getattr(draft, "hf_config", None)
    if hf is None:
        raise MooncakeContractError("Mini Mooncake DSpark requires a draft hf_config")
    model_type = getattr(hf, "model_type", None)
    if model_type not in (None, "inkling2_dspark"):
        raise MooncakeContractError("Mini Mooncake DSpark requires inkling2_dspark")
    architectures = getattr(hf, "architectures", None)
    if not isinstance(architectures, (list, tuple)) or tuple(architectures) != (MINI_DRAFT,):
        raise MooncakeContractError("Mini Mooncake DSpark requires Inkling2DSparkModel")
    for field_name, expected in MINI_DRAFT_FIELDS.items():
        if getattr(hf, field_name, None) != expected:
            raise MooncakeContractError(f"Mini Mooncake unsupported DSpark geometry field {field_name}")
    dtype = getattr(hf, "torch_dtype", None) or getattr(hf, "dtype", None)
    if str(dtype).removeprefix("torch.") != "bfloat16":
        raise MooncakeContractError("Mini Mooncake DSpark requires bfloat16 checkpoint precision")
    if getattr(hf, "q_bias", None) is not False or getattr(hf, "o_bias", None) is not False:
        raise MooncakeContractError("Mini Mooncake DSpark geometry changed q_bias/o_bias")
    local = getattr(hf, "local_layer_ids", None)
    if (
        not isinstance(local, (list, tuple))
        or any(type(index) is not int for index in local)
        or list(local) != list(MINI_DRAFT_LOCAL_LAYERS)
    ):
        raise MooncakeContractError("Mini Mooncake unsupported DSpark local layer inventory")
    draft_block = getattr(hf, "draft_block_size", getattr(hf, "block_size", None))
    if draft_block != 8 or getattr(hf, "dspark_block_size", MINI_DRAFT_TOKENS) != MINI_DRAFT_TOKENS:
        raise MooncakeContractError("Mini Mooncake DSpark requires block geometry 8 with seven proposals")
    if getattr(hf, "markov_head_type", None) != "rnn_hidden":
        raise MooncakeContractError("Mini Mooncake DSpark requires the rnn_hidden Markov head")
    target_layers = getattr(hf, "target_layer_ids", ())
    if (
        not isinstance(target_layers, (list, tuple))
        or any(type(index) is not int for index in target_layers)
        or list(target_layers) != [5, 23, 41, 48]
    ):
        raise MooncakeContractError("Mini Mooncake DSpark target feature captures changed")
    if getattr(hf, "is_causal", None) is not False or getattr(hf, "sample_from_anchor", None) is not False:
        raise MooncakeContractError("Mini Mooncake DSpark requires non-causal fill-in drafting")
    if max_model_len > getattr(hf, "max_position_embeddings", 0):
        raise MooncakeContractError("Mini Mooncake DSpark max_model_len exceeds draft positions")
    return draft


def _validate_mini_dspark_interface(config: Any, spec: Any, *, depth: int) -> None:
    """Fail closed unless the pinned DSpark context-KV/lookahead interface is intact.

    vLLM 0.35's DFlash/DSpark speculator config sets
    ``projects_context_kv=True``. MooncakeConnectorWorker uses that value for
    ``projects_draft_context_kv`` and sends ``requires_draft_context_kv`` on
    the wire, so both P and D must configure the same DSpark drafter and must
    not lose the context-KV projection interface. DSpark drafts seven tokens in
    fill-in layout (anchor plus seven queries): ``num_lookahead_tokens`` is 8,
    ``num_prefill_lookahead_tokens`` is 1, and ``num_hash_lookahead_tokens`` is
    0 because DFlash/DSpark does not depend on lookahead hashes.
    """
    expected_lookahead = MINI_DFLASH_LOOKAHEAD if depth else 0
    if getattr(config, "num_lookahead_tokens", None) != expected_lookahead:
        raise MooncakeContractError(
            f"Mini Mooncake DSpark requires num_lookahead_tokens={expected_lookahead}"
        )
    expected_prefill_lookahead = 1 if depth else 0
    if getattr(config, "num_prefill_lookahead_tokens", None) != expected_prefill_lookahead:
        raise MooncakeContractError(
            f"Mini Mooncake DSpark requires num_prefill_lookahead_tokens={expected_prefill_lookahead}"
        )
    if not depth:
        return
    try:
        speculator = getattr(spec, "speculator_config", None)
    except Exception as exc:
        raise MooncakeContractError(
            "Mini Mooncake DSpark requires the pinned speculator_config interface"
        ) from exc
    if speculator is None:
        raise MooncakeContractError("Mini Mooncake DSpark requires the pinned speculator_config interface")
    if getattr(speculator, "projects_context_kv", None) is not True:
        raise MooncakeContractError(
            "Mini Mooncake DSpark requires projects_context_kv=True for transferred draft context KV"
        )
    if getattr(speculator, "num_lookahead_tokens", None) != MINI_DFLASH_LOOKAHEAD:
        raise MooncakeContractError(f"Mini Mooncake DSpark lookahead must be {MINI_DFLASH_LOOKAHEAD}")
    if getattr(speculator, "num_scheduled_spec_tokens", None) != MINI_DRAFT_TOKENS:
        raise MooncakeContractError(
            f"Mini Mooncake DSpark requires num_scheduled_spec_tokens={MINI_DRAFT_TOKENS}"
        )
    if getattr(speculator, "num_hash_lookahead_tokens", None) != 0:
        raise MooncakeContractError("Mini Mooncake DSpark requires num_hash_lookahead_tokens=0")
    if getattr(speculator, "num_prefill_lookahead_tokens", None) != 1:
        raise MooncakeContractError("Mini Mooncake DSpark prefill lookahead must be 1")
    if getattr(speculator, "draft_kv_depends_on_lookahead", None) is not False:
        raise MooncakeContractError("Mini Mooncake DSpark requires draft_kv_depends_on_lookahead=False")


def validate_mini_model_config(
    config: Any,
    *,
    scheduler_block_size: int | None = None,
    allow_reuse_pd_transfer_engine: bool = False,
    env: Mapping[str, str] | None = None,
) -> TransferSettings:
    """Strict model-side admission for opt-in Mini Mooncake offload/P-D.

    Model construction runs before vLLM's hybrid layout resolution, so the
    default requires the official 32-token base block size. Connector admission
    runs after EngineCore resolves the hybrid groups and rewrites
    ``cache_config.block_size`` to the minimum participating group size (8 for
    Mini's convolution groups). Passing the resolved scheduler block size
    accepts that post-resolution pair only when it is still 32 and the actual
    cache layout is validated separately.

    The validated transfer config may be Store-only, direct MooncakeConnector
    P/D or combined MultiConnector (MooncakeConnector first, project Store
    wrapper second). DSpark configuration and publisher precision are only
    read; they are never modified.
    """
    model_config = getattr(config, "model_config", None)
    if model_config is None:
        raise MooncakeContractError("Mini Mooncake requires a model config")
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        raise MooncakeContractError("Mini Mooncake requires an Inkling 2 Mini config")
    if getattr(hf_config, "model_type", None) != "inkling2_loop":
        raise MooncakeContractError("Mini Mooncake requires the inkling2_loop model type")
    architectures = getattr(hf_config, "architectures", None)
    if not isinstance(architectures, (list, tuple)) or MINI_TARGET not in architectures:
        raise MooncakeContractError("Mini Mooncake requires Inkling2LoopForConditionalGeneration")
    _mini_text_config(hf_config)
    if str(getattr(model_config, "dtype", "")).removeprefix("torch.") != "bfloat16":
        raise MooncakeContractError("Mini Mooncake requires BF16 model dtype")
    max_model_len = getattr(model_config, "max_model_len", None)
    if type(max_model_len) is not int or max_model_len not in (
        MINI_MAX_MODEL_LEN_4K,
        MINI_MAX_MODEL_LEN_256K,
    ):
        raise MooncakeContractError(
            "Mini Mooncake supports only the official 4K (4096) or packed 256K (262928) profiles"
        )
    cache = getattr(config, "cache_config", None)
    if cache is None:
        raise MooncakeContractError("Mini Mooncake requires a cache config")
    if getattr(cache, "cache_dtype", None) not in ("auto", "bfloat16"):
        raise MooncakeContractError("Mini Mooncake requires BF16 KV cache")
    cache_block_size = getattr(cache, "block_size", None)
    if scheduler_block_size is None:
        if cache_block_size != MINI_ATTENTION_BLOCK_SIZE:
            raise MooncakeContractError("Mini Mooncake requires base block_size=32")
    elif type(scheduler_block_size) is not int or scheduler_block_size != MINI_ATTENTION_BLOCK_SIZE:
        raise MooncakeContractError("Mini Mooncake requires base block_size=32")
    elif cache_block_size not in (MINI_ATTENTION_BLOCK_SIZE, MINI_CONV_BLOCK_SIZE):
        raise MooncakeContractError("Mini Mooncake requires base block_size=32")
    if getattr(cache, "use_replayssm", False):
        raise MooncakeContractError("Mini Mooncake does not support ReplaySSM")
    if getattr(cache, "kv_cache_dtype_skip_layers", None):
        raise MooncakeContractError("Mini Mooncake does not support KV precision overrides")
    if getattr(cache, "prefix_match_unit", None) is not None:
        raise MooncakeContractError("Mini Mooncake requires prefix_match_unit unset")
    if getattr(cache, "prefix_caching_hash_algo", None) not in HASH_ALGOS:
        raise MooncakeContractError(f"Mini Mooncake requires prefix_caching_hash_algo in {HASH_ALGOS}")
    parallel = getattr(config, "parallel_config", None)
    if parallel is None:
        raise MooncakeContractError("Mini Mooncake requires a parallel config")
    if (
        getattr(parallel, "tensor_parallel_size", 1) != 1
        or getattr(parallel, "pipeline_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or getattr(parallel, "data_parallel_size", 1) != 1
        or getattr(parallel, "enable_expert_parallel", False) is not False
    ):
        raise MooncakeContractError("Mini Mooncake requires TP1, PP1, DP1, CP1 and no expert parallel")
    scheduler = getattr(config, "scheduler_config", None)
    if scheduler is None:
        raise MooncakeContractError("Mini Mooncake requires a scheduler config")
    if getattr(scheduler, "disable_hybrid_kv_cache_manager", False) is not False:
        raise MooncakeContractError("Mini Mooncake requires the hybrid KV cache manager")
    if getattr(scheduler, "async_scheduling", None) is False:
        raise MooncakeContractError("Mini Mooncake requires async scheduling with depth 2")
    if getattr(scheduler, "async_scheduling_depth", 2) != 2:
        raise MooncakeContractError("Mini Mooncake requires async scheduling with depth 2")
    if getattr(scheduler, "enable_chunked_prefill", True) is not True:
        raise MooncakeContractError("Mini Mooncake requires chunked prefill enabled")
    if getattr(config, "num_hash_lookahead_tokens", 0) != 0:
        raise MooncakeContractError("Mini Mooncake requires num_hash_lookahead_tokens=0")
    max_seqs = getattr(scheduler, "max_num_seqs", None)
    max_batched = getattr(scheduler, "max_num_batched_tokens", None)
    enable_prefix = getattr(cache, "enable_prefix_caching", None)
    if type(enable_prefix) is not bool:
        raise MooncakeContractError("Mini Mooncake requires a boolean prefix caching policy")

    spec = getattr(config, "speculative_config", None)
    draft = None
    if spec is not None:
        draft = _mini_draft_config(spec, target_parallel=parallel, max_model_len=max_model_len)
        if getattr(spec, "num_speculative_tokens", None) != MINI_DRAFT_TOKENS:
            raise MooncakeContractError("Mini Mooncake DSpark requires seven speculative tokens")
    _validate_mini_dspark_interface(config, spec, depth=MINI_DRAFT_TOKENS if draft is not None else 0)

    if max_model_len == MINI_MAX_MODEL_LEN_4K:
        if enable_prefix is not False:
            raise MooncakeContractError("Mini Mooncake 4K profile requires prefix caching disabled")
        if type(max_seqs) is not int or not 1 <= max_seqs <= 4:
            raise MooncakeContractError("Mini Mooncake 4K profile requires 1-4 sequences")
        if type(max_batched) is not int or not 1 <= max_batched <= 512:
            raise MooncakeContractError("Mini Mooncake 4K profile requires at most 512 batched tokens")
        if getattr(scheduler, "scheduler_cls", None) is not None:
            raise MooncakeContractError("Mini Mooncake 4K profile requires the default scheduler")
    else:
        if spec is None or draft is None:
            raise MooncakeContractError("Mini Mooncake 256K profile requires DSpark speculation")
        if getattr(spec, "draft_sample_method", None) != "probabilistic":
            raise MooncakeContractError("Mini Mooncake 256K DSpark profile requires probabilistic drafting")
        if enable_prefix is not True:
            raise MooncakeContractError("Mini Mooncake 256K profile requires prefix caching enabled")
        if max_batched != 4096:
            raise MooncakeContractError("Mini Mooncake 256K profile requires 4096 batched tokens")
        if max_seqs not in (2, 4):
            raise MooncakeContractError("Mini Mooncake 256K profile requires two or four sequences")
        retention = getattr(cache, "prefix_cache_retention_interval", None)
        scheduler_cls = getattr(scheduler, "scheduler_cls", None)
        shared_name = "vllm_cdna2.models.inkling2_mini.mini_shared.SharedPrefixScheduler"
        shared_name_class = getattr(scheduler_cls, "__name__", None)
        if max_seqs == 2:
            if retention != 0 or scheduler_cls is not None:
                raise MooncakeContractError(
                    "Mini Mooncake 256K profile with two sequences requires the chats profile"
                )
        else:
            if retention != 16384 or (
                scheduler_cls != shared_name
                and not (isinstance(scheduler_cls, type) and shared_name_class == "SharedPrefixScheduler")
            ):
                raise MooncakeContractError(
                    "Mini Mooncake 256K profile with four sequences requires the shared profile"
                )

    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is None:
        raise MooncakeContractError("Mini Mooncake offload requires kv_transfer_config")
    settings = validate_transfer_config(
        transfer,
        env=env,
        allow_reuse_pd_transfer_engine=allow_reuse_pd_transfer_engine,
    )
    if settings.pd is not None:
        validate_heterogeneous_pd_profile(
            family="mini",
            local_tp_size=1,
            depth=MINI_DRAFT_TOKENS if draft is not None else 0,
            mode=settings.mode,
            peer_tp_size=settings.pd.peer_tp_size,
        )
    return settings


# ---------------------------------------------------------------------------
# Metrics contract (same operations/fields as stock MooncakeStoreConnector).
# ---------------------------------------------------------------------------


def _nearest_rank_percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(percentile * len(ordered) - 1e-12)))
    return ordered[rank]


@dataclass
class ContractStats:
    """Serializable metrics with the stock MooncakeStoreConnector field names."""

    data: dict[str, list[dict[str, int | float | str]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = {operation: list(rows) for operation, rows in self.data.items()}

    def reset(self) -> None:
        self.data = {}

    def is_empty(self) -> bool:
        return not self.data

    def to_dict(self) -> dict[str, list[dict[str, int | float | str]]]:
        return {operation: [dict(row) for row in rows] for operation, rows in self.data.items()}

    def aggregate(self, other: "ContractStats") -> "ContractStats":
        if other.is_empty():
            return self
        for operation, rows in other.data.items():
            self.data.setdefault(operation, []).extend(dict(row) for row in rows)
        return self

    def reduce(self) -> dict[str, int | float]:
        reduced: dict[str, int | float] = {}
        for operation, records in sorted(self.data.items()):
            if not records:
                continue
            durations = [float(record["duration_seconds"]) for record in records]
            reduced[f"{operation}_count"] = len(records)
            reduced[f"{operation}_avg_ms"] = round(fmean(durations) * 1e3, 3)
            reduced[f"{operation}_p90_ms"] = round(_nearest_rank_percentile(durations, 0.9) * 1e3, 3)
            reduced[f"{operation}_total_keys"] = sum(int(record["num_keys"]) for record in records)
            reduced[f"{operation}_total_bytes"] = sum(int(record["num_bytes"]) for record in records)
            reduced[f"{operation}_failed_keys"] = sum(int(record["num_failed_keys"]) for record in records)
            reduced[f"{operation}_error_count"] = sum(1 for record in records if record["status"] == "error")
        return reduced

    def record_operation(
        self,
        operation: str,
        duration_seconds: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        if not isinstance(operation, str) or not operation:
            raise MooncakeContractError("Metric operation must be a non-empty string")
        if duration_seconds < 0 or num_keys < 0 or num_bytes < 0 or num_failed_keys < 0:
            raise MooncakeContractError("Metric values must be non-negative")
        self.data.setdefault(operation, []).append(
            {
                "duration_seconds": float(duration_seconds),
                "num_keys": int(num_keys),
                "num_bytes": int(num_bytes),
                "status": status,
                "num_failed_keys": int(num_failed_keys),
            }
        )


class MetricClock:
    """Small timer used by connector hooks; patch in CPU tests if desired."""

    def __enter__(self) -> "MetricClock":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *unused: Any) -> None:
        self.elapsed = time.perf_counter() - self.start


def _lazy_loader(module_path: str, class_name: str) -> Callable[[], Any]:
    def load() -> Any:
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    return load


def register_connector() -> bool:
    """Register the project connector lazily only when explicitly opted in."""
    if not opt_in():
        return False
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    registry = getattr(KVConnectorFactory, "_registry", {})
    if CONNECTOR_NAME not in registry:
        KVConnectorFactory.register_connector(CONNECTOR_NAME, CONNECTOR_MODULE, CONNECTOR_CLASS)
    return True


def register_pd_connectors() -> bool:
    """Redirect pinned upstream P/D loaders to project admission wrappers.

    Runs only behind the existing Mooncake opt-in. When the opt-in is off the
    upstream registry is left untouched, preserving the default-off posture.
    """
    if not opt_in():
        return False
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    registry = getattr(KVConnectorFactory, "_registry", None)
    if not isinstance(registry, dict):
        raise MooncakeContractError("Pinned vLLM connector registry is unavailable")
    missing = [name for name in (PD_CONNECTOR_NAME, MULTI_CONNECTOR_NAME) if name not in registry]
    if missing:
        raise MooncakeContractError("Pinned vLLM connector registry is missing: " + ", ".join(missing))
    registry[PD_CONNECTOR_NAME] = _lazy_loader(PD_WRAPPER_MODULE, PD_WRAPPER_CLASS)
    registry[MULTI_CONNECTOR_NAME] = _lazy_loader(PD_WRAPPER_MODULE, MULTI_WRAPPER_CLASS)
    # Upstream MultiConnector groups child stats by concrete class name and
    # reconstructs them by registry name in the API server. Expose the wrapper
    # class names under the same opt-in so stats logging and /metrics work.
    registry[PD_WRAPPER_CLASS] = _lazy_loader(PD_WRAPPER_MODULE, PD_WRAPPER_CLASS)
    registry[MULTI_WRAPPER_CLASS] = _lazy_loader(PD_WRAPPER_MODULE, MULTI_WRAPPER_CLASS)
    return True
