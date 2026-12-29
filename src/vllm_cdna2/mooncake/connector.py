"""Opt-in project connector around stock vLLM MooncakeStoreConnector.

This module is imported lazily by vLLM only after the plugin registers the
project connector. It fails closed when the pinned stock connector interface,
the project plugin, the contracted Nano or Mini layout/state, the hash
contract, namespace or backend is missing or incompatible.
"""

from __future__ import annotations

import inspect
import math
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreConnector as _StockMooncakeStoreConnector,
)

from vllm_cdna2 import mooncake as contract

REQUIRED_STOCK_METHODS = (
    "__init__",
    "on_new_request",
    "get_num_new_matched_tokens",
    "update_state_after_alloc",
    "build_connector_meta",
    "build_kv_connector_stats",
    "build_prom_metrics",
    "get_kv_connector_stats",
    "reset_cache",
    "request_finished_all_groups",
    "register_kv_caches",
    "start_load_kv",
    "wait_for_save",
    "get_finished",
    "get_transfer_results",
)


def require_stock_interface(stock_cls: Any) -> None:
    """Fail closed unless the pinned MooncakeStoreConnector API is present."""
    if stock_cls.__name__ != "MooncakeStoreConnector":
        raise RuntimeError("Unexpected Mooncake Store connector class")
    missing = [name for name in REQUIRED_STOCK_METHODS if not hasattr(stock_cls, name)]
    if missing:
        raise RuntimeError(
            "Incompatible vLLM MooncakeStoreConnector interface; missing: " + ", ".join(missing)
        )
    if not callable(getattr(stock_cls, "kv_cache_access", None)):
        raise RuntimeError("Incompatible vLLM MooncakeStoreConnector interface; missing kv_cache_access")
    try:
        parameter = inspect.signature(stock_cls.__init__).parameters.get("kv_cache_config")
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cannot inspect MooncakeStoreConnector signature") from exc
    if parameter is None:
        raise RuntimeError("MooncakeStoreConnector does not accept kv_cache_config")


require_stock_interface(_StockMooncakeStoreConnector)

_STORE_CHILD_CONTEXT: ContextVar[str | None] = ContextVar("cdna2_mooncake_store_child_context", default=None)


@contextmanager
def multi_store_child_context():
    """Explicit context for the admitted Store child of MultiConnector.

    Upstream MultiConnector constructs its children by calling
    ``connector_cls(temp_config, role, kv_cache_config)`` without a parent
    argument. This narrowly scoped context lets only that second-child
    construction enable ``reuse_pd_transfer_engine``; standalone Store
    admission outside the context remains fail-closed.
    """
    token = _STORE_CHILD_CONTEXT.set("multi_store_child")
    try:
        yield
    finally:
        _STORE_CHILD_CONTEXT.reset(token)


def store_child_context_active() -> bool:
    return _STORE_CHILD_CONTEXT.get() == "multi_store_child"


@dataclass(frozen=True)
class Admission:
    layout: contract.LayoutContract
    settings: contract.ConnectorSettings
    effective_namespace: str


@dataclass(frozen=True)
class PDAdmission:
    layout: contract.LayoutContract
    settings: contract.PDTransportSettings


@dataclass(frozen=True)
class MultiAdmission:
    layout: contract.LayoutContract
    settings: contract.TransferSettings
    store_settings: contract.ConnectorSettings
    effective_namespace: str


def _role_name(role: Any) -> str:
    name = getattr(role, "name", None)
    if isinstance(name, str) and name.upper() in ("SCHEDULER", "WORKER"):
        return name.upper()
    text = str(role).upper()
    if "SCHEDULER" in text:
        return "SCHEDULER"
    if "WORKER" in text:
        return "WORKER"
    raise contract.MooncakeContractError("Mooncake connector requires a scheduler or worker role")


def _model_name(model_config: Any) -> str:
    name = getattr(model_config, "model_name", None)
    if not name:
        model = str(getattr(model_config, "model", "") or "")
        name = model.rstrip("/").split("/")[-1]
    if type(name) is not str or not contract.MODEL_NAME_PATTERN.fullmatch(name):
        raise contract.MooncakeContractError("Invalid model name for Mooncake namespace")
    return name


def _model_identity(model_config: Any) -> str:
    hf_config = getattr(model_config, "hf_config", None)
    commit = getattr(hf_config, "_commit_hash", None)
    return str(commit) if isinstance(commit, str) and commit else ""


def _project_build_identity() -> str:
    from vllm_cdna2 import runtime

    try:
        site = runtime.site_hash()
        lock = runtime.runtime()
    except Exception as exc:
        raise contract.MooncakeContractError("Cannot establish project build identity") from exc
    return f"{site}:vllm={lock['vllm']}"


def _resolved_layout_name(cache_config: Any) -> str:
    getter = getattr(cache_config, "get_resolved_kv_cache_layout", None)
    if callable(getter):
        try:
            value = getter()
        except Exception as exc:
            raise contract.MooncakeContractError("KV cache layout is not resolved") from exc
    else:
        value = getattr(cache_config, "kv_cache_layout", None)
    name = getattr(value, "name", value)
    if not isinstance(name, str) or not name:
        raise contract.MooncakeContractError("KV cache layout is not resolved")
    return name


def _attention_signature(spec: Any, *, role: str | None = None) -> str:
    content = getattr(spec, "state_content_bytes", None)
    if content is None:
        content = spec.state_content_size_bytes
    return contract.attention_signature(
        content_bytes=int(content),
        page_bytes=int(spec.page_size_bytes),
        dtype=str(spec.dtype).removeprefix("torch."),
        num_heads=int(spec.num_heads),
        head_size=int(spec.head_size),
        max_tp_shards=(None if getattr(spec, "max_tp_shards", None) is None else int(spec.max_tp_shards)),
        tokens_per_state=str(spec.tokens_per_state),
        role=role,
    )


def _conv_signature(spec: Any, *, role: str | None = None) -> str:
    content = getattr(spec, "state_content_bytes", None)
    if content is None:
        content = spec.state_content_size_bytes
    return contract.conv_signature(
        content_bytes=int(content),
        page_bytes=int(spec.page_size_bytes),
        dtype=str(spec.dtype).removeprefix("torch."),
        num_heads=int(spec.num_heads),
        head_size=int(spec.head_size),
        max_tp_shards=(None if getattr(spec, "max_tp_shards", None) is None else int(spec.max_tp_shards)),
        tokens_per_state=str(spec.tokens_per_state),
        role=role,
    )


def _mamba_signature(spec: Any) -> str:
    mamba_type = getattr(spec, "mamba_type", None)
    return contract.mamba_signature(
        mamba_type=getattr(mamba_type, "name", str(mamba_type)),
        shapes=tuple(tuple(int(dim) for dim in shape) for shape in spec.shapes),
        dtypes=tuple(str(dtype) for dtype in spec.dtypes),
        content_bytes=int(spec.state_content_size_bytes),
        page_bytes=int(spec.page_size_bytes),
        alignment=int(spec.state_alignment),
        tp_replicated=bool(spec.tp_replicated),
        block_size=int(spec.block_size),
    )


def _manager_options(params: Any) -> tuple[tuple[str, Any], ...]:
    if params is None:
        raise contract.MooncakeContractError("KV cache group manager Params unavailable")
    try:
        param_fields = fields(params)
    except TypeError as exc:
        raise contract.MooncakeContractError("KV cache group manager Params is not a dataclass") from exc
    options = []
    for field_info in param_fields:
        value = getattr(params, field_info.name)
        if type(value) not in (bool, int, str):
            raise contract.MooncakeContractError(
                f"Unsupported KV cache manager option type for {field_info.name}"
            )
        options.append((field_info.name, value))
    return tuple(options)


def _extract_state(
    layer: str,
    role: str,
    spec: Any,
    *,
    include_role_signature: bool = False,
) -> contract.StateSpec:
    cls_name = type(spec).__name__
    if ".conv_state" in layer:
        kind = "conv"
        if not (cls_name.endswith("AttentionSpec") or hasattr(spec, "num_kv_heads")):
            raise contract.MooncakeContractError(f"Unsupported conv KV cache spec for layer {layer}")
        signature = _conv_signature(spec, role=role if include_role_signature else None)
    elif cls_name == "MambaSpec" or (hasattr(spec, "shapes") and hasattr(spec, "dtypes")):
        kind = "mamba"
        signature = _mamba_signature(spec)
    elif cls_name.endswith("AttentionSpec") or hasattr(spec, "num_kv_heads"):
        kind = "attention"
        signature = _attention_signature(spec, role=role if include_role_signature else None)
    else:
        raise contract.MooncakeContractError(f"Unsupported KV cache spec for layer {layer}")
    return contract.StateSpec(
        layer=layer,
        role=role,
        kind=kind,
        page_bytes=int(spec.page_size_bytes),
        signature=signature,
    )


def extract_groups(
    kv_cache_config: Any,
    *,
    draft_layer: str = contract.NANO_DRAFT_LAYER,
    draft_layers: tuple[str, ...] | None = None,
    include_manager_options: bool = False,
    include_role_signature: bool = False,
) -> tuple[contract.GroupSpec, ...]:
    """Convert a real vLLM KVCacheConfig into pure contract descriptors."""
    if kv_cache_config is None:
        raise contract.MooncakeContractError("kv_cache_config is required for Mooncake offload")
    raw_groups = getattr(kv_cache_config, "kv_cache_groups", None)
    if not raw_groups:
        raise contract.MooncakeContractError("KV cache has no cache groups")
    draft_set = {draft_layer} if draft_layers is None else set(draft_layers)
    actual: list[contract.GroupSpec] = []
    for group in raw_groups:
        specs_map = getattr(group, "kv_cache_specs", None)
        if not isinstance(specs_map, dict) or not specs_map:
            raise contract.MooncakeContractError("KV cache group has no layer specs")
        names = getattr(group, "layer_names", None)
        if names is None:
            names = list(specs_map)
        names = tuple(names)
        if tuple(specs_map) != names:
            raise contract.MooncakeContractError("KV cache group layer order is inconsistent")
        states = []
        for layer in names:
            role = "draft" if layer in draft_set else "target"
            states.append(
                _extract_state(
                    layer,
                    role,
                    specs_map[layer],
                    include_role_signature=include_role_signature,
                )
            )
        states_tuple = tuple(states)
        kinds = {state.kind for state in states_tuple}
        roles = {state.role for state in states_tuple}
        manager_cls = getattr(group, "manager_cls", None)
        manager = getattr(manager_cls, "__name__", None)
        if not isinstance(manager, str):
            raise contract.MooncakeContractError("KV cache group has no manager class")
        params = getattr(getattr(group, "manager_config", None), "params", None)
        if manager == "MambaManager":
            if getattr(params, "enable_prefix_caching", None) is not True:
                raise contract.MooncakeContractError(
                    "Mooncake Store requires Mamba group prefix caching enabled"
                )
        prefix_cacheable = getattr(group, "prefix_cacheable", None)
        if type(prefix_cacheable) is not bool:
            raise contract.MooncakeContractError("KV cache group prefix-cacheable policy unavailable")
        block_size = getattr(group, "block_size", None)
        if type(block_size) is not int or block_size <= 0:
            raise contract.MooncakeContractError("KV cache group has invalid block size")
        page_bytes = sum(state.page_bytes for state in states_tuple)
        declared_page = getattr(group, "page_size_bytes", None)
        if declared_page is not None and declared_page != page_bytes:
            raise contract.MooncakeContractError("KV cache group page size is inconsistent")
        options = _manager_options(params) if include_manager_options else ()
        actual.append(
            contract.GroupSpec(
                role=roles.pop() if len(roles) == 1 else "mixed",
                kind=kinds.pop() if len(kinds) == 1 else "mixed",
                layers=names,
                block_size=block_size,
                page_bytes=page_bytes,
                manager=manager,
                prefix_cacheable=prefix_cacheable,
                states=states_tuple,
                options=options,
            )
        )
    return tuple(actual)


def _validate_cache_config(
    vllm_config: Any,
    kv_cache_config: Any,
    layout: contract.LayoutContract,
) -> None:
    cache_config = vllm_config.cache_config
    layout_name = _resolved_layout_name(cache_config)
    expected_layout = layout.kv_cache_layout or "BLHNC"
    if layout_name != expected_layout:
        raise contract.MooncakeContractError(
            f"Mooncake {layout.family} contract requires {expected_layout} layout, got {layout_name}"
        )
    family_mini = layout.family == "mini"
    draft_layers = (
        tuple(state.layer for state in layout.states if state.role == "draft") if family_mini else None
    )
    actual = extract_groups(
        kv_cache_config,
        draft_layers=draft_layers,
        include_manager_options=family_mini,
        include_role_signature=family_mini,
    )
    contract.validate_layout(layout, actual)
    if getattr(kv_cache_config, "num_blocks", None) is not None and kv_cache_config.num_blocks <= 0:
        raise contract.MooncakeContractError("KV cache has no usable blocks")
    expected_alignment = (
        layout.cache_hit_alignment_tokens
        if layout.cache_hit_alignment_tokens is not None
        else layout.hash_block_size
    )
    for field_name, expected in (
        ("hash_block_size", layout.hash_block_size),
        ("cache_hit_alignment_tokens", expected_alignment),
    ):
        value = getattr(kv_cache_config, field_name, None)
        if value is not None and value != expected:
            raise contract.MooncakeContractError(
                f"kv_cache_config.{field_name}={value} does not match contract {expected}"
            )
    cfg_layout = getattr(kv_cache_config, "kv_cache_layout", None)
    if cfg_layout is not None:
        name = getattr(cfg_layout, "name", cfg_layout)
        if name != expected_layout:
            raise contract.MooncakeContractError(f"kv_cache_config layout does not match {expected_layout}")
    expected_ids = tuple(range(len(actual)))
    for field_name in ("prefix_cacheable_group_ids", "transfer_group_ids"):
        ids = getattr(kv_cache_config, field_name, None)
        if ids is not None and tuple(ids) != expected_ids:
            raise contract.MooncakeContractError(
                f"kv_cache_config.{field_name} does not match contracted groups"
            )


def _resolved_scheduler_block_size(kv_cache_config: Any) -> int | None:
    """Return the resolved LCM block size from the actual hybrid cache groups."""
    groups = getattr(kv_cache_config, "kv_cache_groups", None)
    if not groups:
        return None
    sizes = [getattr(group, "block_size", None) for group in groups]
    if any(type(size) is not int or size <= 0 for size in sizes):
        return None
    return math.lcm(*sizes)


def _require_opt_in(env: Any, connector_name: str) -> None:
    if not contract.opt_in(env):
        raise contract.MooncakeContractError(
            f"{contract.ENV_FLAG}=1 is required to construct {connector_name}"
        )


def _nano_model_layout(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    identity: Any,
    env: Any = None,
    allow_reuse_pd_transfer_engine: bool = False,
    required_mode: str | None = None,
) -> tuple[contract.LayoutContract, contract.TransferSettings]:
    model_config = vllm_config.model_config
    hf_config = getattr(model_config, "hf_config", None)
    model_type = getattr(hf_config, "model_type", None)
    architectures = tuple(getattr(hf_config, "architectures", None) or ())
    if model_type != "cdna2_nano":
        raise contract.MooncakeContractError(
            "Project Mooncake connector requires the Nano model or contracted Mini model"
        )
    if contract.NANO_TARGET not in architectures:
        raise contract.MooncakeContractError("Project Mooncake connector requires Nano target architecture")
    transfer_settings = contract.validate_nano_model_config(
        vllm_config,
        allow_reuse_pd_transfer_engine=allow_reuse_pd_transfer_engine,
        env=env,
    )
    if required_mode is not None and transfer_settings.mode != required_mode:
        raise contract.MooncakeContractError(
            f"Expected {required_mode} Mooncake transfer mode, got {transfer_settings.mode}"
        )
    cache_config = vllm_config.cache_config
    parallel = vllm_config.parallel_config
    layout = contract.nano_contract(
        depth=vllm_config.num_speculative_tokens,
        block_size=cache_config.block_size,
        tp_size=parallel.tensor_parallel_size,
        model_name=_model_name(model_config),
        model_identity=_model_identity(model_config),
        build_identity=identity,
        hash_algo=cache_config.prefix_caching_hash_algo,
    )
    _validate_cache_config(vllm_config, kv_cache_config, layout)
    return layout, transfer_settings


def is_mini_model_config(vllm_config: Any) -> bool:
    """Return whether vllm_config targets the contracted Inkling 2 Mini model."""
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    return getattr(hf_config, "model_type", None) == "inkling2_loop"


def _mini_model_layout(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    identity: Any,
    env: Any = None,
    allow_reuse_pd_transfer_engine: bool = False,
    required_mode: str | None = None,
) -> tuple[contract.LayoutContract, contract.TransferSettings]:
    model_config = getattr(vllm_config, "model_config", None)
    cache_config = vllm_config.cache_config
    parallel = vllm_config.parallel_config
    scheduler_block_size = _resolved_scheduler_block_size(kv_cache_config)
    transfer_settings = contract.validate_mini_model_config(
        vllm_config,
        scheduler_block_size=scheduler_block_size,
        allow_reuse_pd_transfer_engine=allow_reuse_pd_transfer_engine,
        env=env,
    )
    if required_mode is not None and transfer_settings.mode != required_mode:
        raise contract.MooncakeContractError(
            f"Expected {required_mode} Mini Mooncake transfer mode, got {transfer_settings.mode}"
        )
    hf_config = getattr(model_config, "hf_config", None)
    architectures = tuple(getattr(hf_config, "architectures", None) or ())
    if contract.MINI_TARGET not in architectures:
        raise contract.MooncakeContractError("Project Mooncake connector requires Mini target architecture")
    depth = contract.MINI_DRAFT_TOKENS if getattr(vllm_config, "speculative_config", None) is not None else 0
    layout = contract.mini_contract(
        depth=depth,
        max_model_len=model_config.max_model_len,
        block_size=scheduler_block_size if scheduler_block_size is not None else cache_config.block_size,
        tp_size=parallel.tensor_parallel_size,
        model_name=_model_name(model_config),
        model_identity=_model_identity(model_config),
        build_identity=identity,
        hash_algo=cache_config.prefix_caching_hash_algo,
    )
    _validate_cache_config(vllm_config, kv_cache_config, layout)
    return layout, transfer_settings


def _model_layout(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    identity: Any,
    env: Any = None,
    allow_reuse_pd_transfer_engine: bool = False,
    required_mode: str | None = None,
) -> tuple[contract.LayoutContract, contract.TransferSettings]:
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    model_type = getattr(hf_config, "model_type", None)
    if model_type == "cdna2_nano":
        return _nano_model_layout(
            vllm_config,
            kv_cache_config,
            identity=identity,
            env=env,
            allow_reuse_pd_transfer_engine=allow_reuse_pd_transfer_engine,
            required_mode=required_mode,
        )
    if model_type == "inkling2_loop":
        return _mini_model_layout(
            vllm_config,
            kv_cache_config,
            identity=identity,
            env=env,
            allow_reuse_pd_transfer_engine=allow_reuse_pd_transfer_engine,
            required_mode=required_mode,
        )
    raise contract.MooncakeContractError(
        "Project Mooncake connector requires the Nano model or contracted Mini model"
    )


def _admit_store_connector(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    env: Any,
    backend_loader: Any,
    identity: Any,
) -> Admission:
    layout, transfer_settings = _model_layout(
        vllm_config,
        kv_cache_config,
        identity=identity,
        env=env,
        allow_reuse_pd_transfer_engine=store_child_context_active(),
        required_mode="store",
    )
    settings = transfer_settings.store
    if settings is None:
        raise contract.MooncakeContractError("Store connector settings are missing")
    contract.validate_store_config_path(env=env)
    contract.require_backend(loader=backend_loader)
    effective = contract.effective_namespace(layout, settings.namespace)
    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    existing_prefix = extra.get("cache_prefix")
    if existing_prefix is not None and existing_prefix != effective:
        raise contract.MooncakeContractError(
            "cache_prefix is derived from namespace and layout and must not be overridden"
        )
    extra["cache_prefix"] = effective
    return Admission(layout=layout, settings=settings, effective_namespace=effective)


def admit_connector(
    vllm_config: Any,
    role: Any,
    kv_cache_config: Any,
    *,
    env: Any = None,
    backend_loader: Any = None,
    build_identity: Any = None,
) -> Admission:
    """Validate every admission condition before stock connector construction."""
    _require_opt_in(env, contract.CONNECTOR_NAME)
    _role_name(role)
    identity = _project_build_identity() if build_identity is None else build_identity
    return _admit_store_connector(
        vllm_config,
        kv_cache_config,
        env=env,
        backend_loader=backend_loader,
        identity=identity,
    )


def admit_pd_connector(
    vllm_config: Any,
    role: Any,
    kv_cache_config: Any,
    *,
    env: Any = None,
    engine_loader: Any = None,
    build_identity: Any = None,
) -> PDAdmission:
    """Validate direct upstream MooncakeConnector P/D before construction."""
    _require_opt_in(env, contract.PD_CONNECTOR_NAME)
    _role_name(role)
    identity = _project_build_identity() if build_identity is None else build_identity
    layout, transfer_settings = _model_layout(
        vllm_config,
        kv_cache_config,
        identity=identity,
        env=env,
        required_mode="pd",
    )
    pd_settings = transfer_settings.pd
    if pd_settings is None:
        raise contract.MooncakeContractError("MooncakeConnector transport settings are missing")
    contract.require_engine(loader=engine_loader)
    return PDAdmission(layout=layout, settings=pd_settings)


def admit_multi_connector(
    vllm_config: Any,
    role: Any,
    kv_cache_config: Any,
    *,
    env: Any = None,
    backend_loader: Any = None,
    engine_loader: Any = None,
    build_identity: Any = None,
) -> MultiAdmission:
    """Validate combined MultiConnector P/D plus Store before construction."""
    _require_opt_in(env, contract.MULTI_CONNECTOR_NAME)
    _role_name(role)
    identity = _project_build_identity() if build_identity is None else build_identity
    layout, transfer_settings = _model_layout(
        vllm_config,
        kv_cache_config,
        identity=identity,
        env=env,
        required_mode="multi",
    )
    store_settings = transfer_settings.store
    if store_settings is None:
        raise contract.MooncakeContractError("MultiConnector Store child settings are missing")
    contract.validate_store_config_path(env=env)
    contract.require_backend(loader=backend_loader)
    contract.require_engine(loader=engine_loader)
    effective = contract.effective_namespace(layout, store_settings.namespace)
    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    connectors = extra.get("connectors")
    if not isinstance(connectors, (list, tuple)) or len(connectors) != 2:
        raise contract.MooncakeContractError("MultiConnector requires two ordered children")
    first, second = connectors
    if not isinstance(first, dict) or not isinstance(second, dict):
        raise contract.MooncakeContractError("MultiConnector children must be mutable mappings")
    if first.get("kv_connector") != contract.PD_CONNECTOR_NAME:
        raise contract.MooncakeContractError(f"MultiConnector child 0 must be {contract.PD_CONNECTOR_NAME}")
    if second.get("kv_connector") != contract.CONNECTOR_NAME:
        raise contract.MooncakeContractError(f"MultiConnector child 1 must be {contract.CONNECTOR_NAME}")
    store_extra = second.get("kv_connector_extra_config")
    if not isinstance(store_extra, dict):
        raise contract.MooncakeContractError(
            "MultiConnector Store child kv_connector_extra_config must be a mapping"
        )
    existing_prefix = store_extra.get("cache_prefix")
    if existing_prefix is not None and existing_prefix != effective:
        raise contract.MooncakeContractError(
            "cache_prefix is derived from namespace and layout and must not be overridden"
        )
    store_extra["cache_prefix"] = effective
    return MultiAdmission(
        layout=layout,
        settings=transfer_settings,
        store_settings=store_settings,
        effective_namespace=effective,
    )


class CDNA2MooncakeStoreConnector(_StockMooncakeStoreConnector):
    """Project-admitted wrapper around stock MooncakeStoreConnector."""

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any = None):
        admission = admit_connector(vllm_config, role, kv_cache_config)
        self._contract = admission.layout
        self._settings = admission.settings
        self._effective_namespace = admission.effective_namespace
        self._project_stats = contract.ContractStats()
        self._project_stats_lock = threading.Lock()
        self._integrity_service = None
        super().__init__(vllm_config, role, kv_cache_config)
        if self._settings.verify_checksum:
            worker = getattr(self, "connector_worker", None)
            service = getattr(worker, "store_service", None)
            if service is not None:
                from vllm_cdna2.mooncake import integrity

                wrapper = integrity.VerifiedStoreService(service)
                service.put = wrapper.put
                service.get = wrapper.get
                self._integrity_service = wrapper

    def register_kv_caches(self, kv_caches: Any):
        if self._integrity_service is not None:
            from vllm_cdna2.mooncake import integrity

            self._integrity_service.set_regions(integrity.collect_tensor_regions(kv_caches))
        return super().register_kv_caches(kv_caches)

    def _record_metric(
        self,
        operation: str,
        elapsed: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        with self._project_stats_lock:
            self._project_stats.record_operation(
                operation,
                elapsed,
                num_keys,
                num_bytes=num_bytes,
                status=status,
                num_failed_keys=num_failed_keys,
            )

    def _validate_request(self, request: Any) -> int:
        family = self._contract.family.capitalize()
        for name in ("lora_request", "prompt_embeds"):
            if getattr(request, name, None) is not None:
                raise contract.MooncakeContractError(
                    f"{family} Mooncake contract does not support request {name}"
                )
        if getattr(request, "mm_features", None):
            raise contract.MooncakeContractError(
                f"{family} Mooncake contract does not support multimodal request features"
            )
        if getattr(request, "cache_salt", None):
            raise contract.MooncakeContractError(
                f"{family} Mooncake contract does not support request cache_salt"
            )
        tokens = getattr(request, "all_token_ids", None)
        if tokens is None:
            raise contract.MooncakeContractError("Request has no token IDs for hash validation")
        hashes = getattr(request, "block_hashes", None)
        if hashes is None:
            raise contract.MooncakeContractError("Request has no block hashes")
        contract.validate_request_hashes(
            self._contract,
            list(tokens),
            list(hashes),
        )
        return len(hashes)

    def on_new_request(self, request: Any) -> None:
        start = contract.MetricClock()
        try:
            with start:
                self._validate_request(request)
        except Exception:
            self._record_metric("contract_validation", start.elapsed, 0, status="error", num_failed_keys=1)
            raise
        self._record_metric(
            "contract_validation",
            start.elapsed,
            len(getattr(request, "block_hashes", ())),
        )
        return super().on_new_request(request)

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int):
        start = contract.MetricClock()
        try:
            with start:
                num_keys = self._validate_request(request)
        except Exception:
            self._record_metric("contract_validation", start.elapsed, 0, status="error", num_failed_keys=1)
            self._record_metric("contract_lookup", start.elapsed, 0, status="error", num_failed_keys=1)
            raise
        lookup_start = contract.MetricClock()
        try:
            with lookup_start:
                result = super().get_num_new_matched_tokens(request, num_computed_tokens)
                if (
                    not isinstance(result, tuple)
                    or len(result) != 2
                    or (result[0] is not None and (type(result[0]) is not int or result[0] < 0))
                    or type(result[1]) is not bool
                ):
                    raise contract.MooncakeContractError("Invalid Mooncake lookup result")
        except Exception:
            self._record_metric(
                "contract_lookup",
                lookup_start.elapsed,
                num_keys,
                status="error",
                num_failed_keys=num_keys,
            )
            raise
        matched, _async = result
        status = (
            "hit" if isinstance(matched, int) and matched > 0 else "pending" if matched is None else "miss"
        )
        self._record_metric("contract_lookup", lookup_start.elapsed, num_keys, status=status)
        return result

    def get_kv_connector_stats(self):
        with self._project_stats_lock:
            project_data = self._project_stats.to_dict()
            if project_data:
                self._project_stats = contract.ContractStats()
        project_stats = self.build_kv_connector_stats(project_data) if project_data else None
        worker_stats = None
        if getattr(self, "connector_worker", None) is not None:
            worker_stats = super().get_kv_connector_stats()
        if worker_stats is not None and project_stats is not None:
            return worker_stats.aggregate(project_stats)
        return worker_stats if worker_stats is not None else project_stats
