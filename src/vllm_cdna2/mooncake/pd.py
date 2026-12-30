"""Project admission wrappers for pinned vLLM MooncakeConnector and MultiConnector.

The plugin redirects the upstream registry entries for ``MooncakeConnector``
and ``MultiConnector`` to these thin subclasses only while the project
Mooncake opt-in is active. Each wrapper validates the complete project
contract before delegating to the pinned upstream implementation.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector as _UpstreamMooncakeConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector as _UpstreamMultiConnector,
)

from vllm_cdna2 import mooncake as _contract
from vllm_cdna2.mooncake import connector as _admission

LOGGER = logging.getLogger(__name__)


def _install_nano_worker_tp_plan(worker: Any) -> bool:
    """Fix pinned upstream asymmetric-TP planning for Nano replicated KV.

    Nano's contracted Mamba and sparse-attention groups are replicated on both
    TP ranks (Mamba ``tp_replicated=True``; sparse attention ``max_tp_shards=1``),
    so every TP rank holds the complete KV payload. Pinned vLLM 0.35 marks the
    producer cache replicated only when ``tp_size > total_num_kv_heads`` and
    passes ``total_num_kv_heads=None`` for hybrid Mamba models. That handles
    TP2 prefill -> TP1 decode, but for TP1 prefill -> TP2 decode its sender
    plan offsets the source by ``remote_tp_rank * block_len`` and rejects or
    mis-slices the single replicated producer block. The wrapper marks the
    contracted Nano producer cache replicated and rejects unequal P/D region
    payload lengths before delegating to the pinned plan.
    """
    if worker is None or getattr(worker, "_cdna2_nano_replicated_tp_plan", False):
        return False
    original = getattr(worker, "_get_sender_transfer_plan", None)
    if not callable(original):
        raise RuntimeError("MooncakeConnector worker is missing sender transfer planning")

    def producer_cache_is_replicated() -> bool:
        return True

    def sender_transfer_plan(
        local_kv_block_len: int,
        remote_kv_block_len: int,
        remote_tp_rank: int,
        remote_tp_size: int,
    ):
        local_tp_size = getattr(worker, "tp_size", None)
        local_tp_rank = getattr(worker, "tp_rank", None)
        if (
            type(local_tp_size) is not int
            or local_tp_size < 1
            or type(remote_tp_size) is not int
            or remote_tp_size < 1
        ):
            raise ValueError("Nano heterogeneous TP requires positive integer TP sizes")
        if max(local_tp_size, remote_tp_size) % min(local_tp_size, remote_tp_size) != 0:
            raise ValueError(
                "Nano heterogeneous TP requires divisible TP sizes "
                f"(local={local_tp_size}, remote={remote_tp_size})"
            )
        if local_kv_block_len != remote_kv_block_len:
            raise ValueError(
                "Nano replicated KV requires matching P/D region byte lengths "
                f"(local={local_kv_block_len}, remote={remote_kv_block_len})"
            )
        if local_tp_size not in (1, 2) or remote_tp_size not in (1, 2):
            raise ValueError("Nano heterogeneous TP supports only TP1 and TP2")
        if local_tp_size < remote_tp_size:
            # Each consumer TP rank holds a full replica and pulls one full
            # producer block from every paired producer rank.
            plan = (True, 0, 0, local_kv_block_len)
        else:
            plan = original(
                local_kv_block_len=local_kv_block_len,
                remote_kv_block_len=remote_kv_block_len,
                remote_tp_rank=remote_tp_rank,
                remote_tp_size=remote_tp_size,
            )
        LOGGER.info(
            "CDNA2 Nano replicated-TP sender plan: local_tp_rank=%s local_tp_size=%s "
            "remote_tp_rank=%s remote_tp_size=%s local_block_bytes=%s remote_block_bytes=%s "
            "should_transfer=%s src_offset=%s dst_offset=%s transfer_len=%s",
            local_tp_rank,
            local_tp_size,
            remote_tp_rank,
            remote_tp_size,
            local_kv_block_len,
            remote_kv_block_len,
            *plan,
        )
        return plan

    worker._producer_cache_is_replicated = producer_cache_is_replicated
    worker._get_sender_transfer_plan = sender_transfer_plan
    worker._cdna2_nano_replicated_tp_plan = True
    LOGGER.info(
        "CDNA2 Nano replicated-TP transfer plan enabled: local_tp_rank=%s local_tp_size=%s",
        getattr(worker, "tp_rank", None),
        getattr(worker, "tp_size", None),
    )
    return True


REQUIRED_PD_METHODS = (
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
)
REQUIRED_MULTI_METHODS = (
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
)


def _require_interface(
    cls: Any,
    expected_name: str,
    required_methods: tuple[str, ...],
) -> None:
    if getattr(cls, "__name__", None) != expected_name:
        raise RuntimeError(f"Unexpected {expected_name} connector class")
    missing = [name for name in required_methods if not hasattr(cls, name)]
    if missing:
        raise RuntimeError(f"Incompatible vLLM {expected_name} interface; missing: " + ", ".join(missing))
    try:
        parameter = inspect.signature(cls.__init__).parameters.get("kv_cache_config")
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Cannot inspect {expected_name} signature") from exc
    if parameter is None:
        raise RuntimeError(f"{expected_name} does not accept kv_cache_config")


def require_pd_interfaces(
    pd_cls: Any = _UpstreamMooncakeConnector,
    multi_cls: Any = _UpstreamMultiConnector,
) -> None:
    """Fail closed unless the pinned upstream P/D and MultiConnector APIs exist."""
    _require_interface(pd_cls, "MooncakeConnector", REQUIRED_PD_METHODS)
    _require_interface(multi_cls, "MultiConnector", REQUIRED_MULTI_METHODS)


require_pd_interfaces()


class CDNA2MooncakeConnector(_UpstreamMooncakeConnector):
    """Project-admitted wrapper around pinned upstream MooncakeConnector."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: Any):
        # Pinned MooncakeConnector prefers LBHNC for heterogeneous-TP transfer.
        # Mini is contracted at TP1 and was qualified on the LBNHC layout, and
        # its attention backends declare no layout preference, so without this
        # override vLLM would resolve LBHNC and fail closed at Mini admission.
        # Nano and other models keep the unchanged upstream preference.
        if _admission.is_mini_model_config(vllm_config):
            return _contract.MINI_LAYOUT
        return super().get_required_kvcache_layout(vllm_config)

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any = None):
        admission = _admission.admit_pd_connector(vllm_config, role, kv_cache_config)
        super().__init__(vllm_config, role, kv_cache_config)
        if admission.layout.family == "nano":
            worker = getattr(self, "connector_worker", None)
            if worker is not None:
                _install_nano_worker_tp_plan(worker)


class CDNA2MultiConnector(_UpstreamMultiConnector):
    """Project-admitted wrapper around pinned upstream MultiConnector."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: Any):
        if _admission.is_mini_model_config(vllm_config):
            return _contract.MINI_LAYOUT
        return super().get_required_kvcache_layout(vllm_config)

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any = None):
        _admission.admit_multi_connector(vllm_config, role, kv_cache_config)
        with _admission.multi_store_child_context():
            super().__init__(vllm_config, role, kv_cache_config)
