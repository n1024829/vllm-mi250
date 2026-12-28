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
import os
import pickle
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

CONTRACT_VERSION = 1
ENV_FLAG = "VLLM_CDNA2_MOONCAKE"
CONNECTOR_NAME = "CDNA2MooncakeStoreConnector"
CONNECTOR_MODULE = "vllm_cdna2.mooncake.connector"
CONNECTOR_CLASS = "CDNA2MooncakeStoreConnector"
STORE_CONFIG_ENV = "MOONCAKE_CONFIG_PATH"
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
}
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

    @property
    def extra_config(self) -> dict[str, Any]:
        values = asdict(self)
        return values


def validate_extra_config(extra: Any) -> ConnectorSettings:
    """Validate the project'd kv_connector_extra_config block fail-closed."""
    if not isinstance(extra, Mapping):
        raise MooncakeContractError("kv_connector_extra_config must be a mapping")
    unknown = sorted(set(extra) - ALLOWED_EXTRA_CONFIG - REJECTED_EXTRA_CONFIG)
    if unknown:
        raise MooncakeContractError("Unsupported Mooncake connector config: " + ", ".join(unknown))
    rejected = sorted(set(extra) & REJECTED_EXTRA_CONFIG)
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
    return ConnectorSettings(namespace=namespace, **bools)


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

    Nano is text-only under this contract, so MM, LoRA, cache salt and prompt
    embeddings are absent. With MTP enabled vLLM sets one hash-lookahead token
    and adds ``(None, next_token)`` to each block hash input.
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
) -> str:
    return (
        f"attention:{dtype}:heads={num_heads}:head={head_size}:content={content_bytes}:"
        f"page={page_bytes}:shards={max_tp_shards}:tps={tokens_per_state}"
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
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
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
            "groups": [
                {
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
                for group in self.groups
            ],
        }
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


def validate_nano_model_config(
    config: Any, *, draft: bool = False, require_resolved_layout: bool = True
) -> ConnectorSettings:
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
    if getattr(transfer, "kv_connector", None) != CONNECTOR_NAME:
        raise MooncakeContractError(f"Nano Mooncake offload requires kv_connector={CONNECTOR_NAME}")
    if getattr(transfer, "kv_role", None) not in ("kv_producer", "kv_consumer", "kv_both"):
        raise MooncakeContractError("Nano Mooncake offload requires a valid kv_role")
    module_path = getattr(transfer, "kv_connector_module_path", None)
    if module_path not in (None, CONNECTOR_MODULE):
        raise MooncakeContractError("Unexpected kv_connector_module_path for project Mooncake connector")
    policy = getattr(transfer, "kv_load_failure_policy", None)
    if policy not in ("fail", "recompute"):
        raise MooncakeContractError("Mooncake kv_load_failure_policy must be 'fail' or 'recompute'")
    return validate_extra_config(getattr(transfer, "kv_connector_extra_config", None))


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


def register_connector() -> bool:
    """Register the project connector lazily only when explicitly opted in."""
    if not opt_in():
        return False
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    registry = getattr(KVConnectorFactory, "_registry", {})
    if CONNECTOR_NAME not in registry:
        KVConnectorFactory.register_connector(CONNECTOR_NAME, CONNECTOR_MODULE, CONNECTOR_CLASS)
    return True
