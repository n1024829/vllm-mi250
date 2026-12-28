# Mooncake KV offload contract

**CPU contract and single-node MI210 evidence · 28 December 2026 · #118/#120**

This guide defines the opt-in project integration around vLLM 0.35.0
`MooncakeStoreConnector` and the shared cache-layout interface used by Nano and,
from #119, Mini. It changes no serving default and makes no performance claim.
Real host-DRAM offload on MI210 is covered for one MI210 node by the
[single-node qualification report](../research/2026-12-28-nano-mooncake-single-node-mi210.md);
cross-node pooling (#121), Mini (#122) and lifecycle/failure coverage (#123)
remain open. The pinned `mooncake-transfer-engine-rocm` wheel and image
packaging belong to #117 and must be installed from that outcome before GPU use.

## Opt-in and rollback

Mooncake is off unless **all** of these are explicit:

- `VLLM_CDNA2_ENABLE=1`, `VLLM_CDNA2_NANO=1` and `VLLM_CDNA2_MOONCAKE=1`;
- Nano with prefix caching enabled and the standard hybrid KV cache manager;
- `MOONCAKE_CONFIG_PATH` naming a readable Mooncake store JSON file;
- the Mooncake Store Python backend (`mooncake.store` with
  `MooncakeDistributedStore` and `ReplicateConfig`) installed; and
- a valid `kv_transfer_config` for `CDNA2MooncakeStoreConnector` with an
  explicit `kv_connector_extra_config.namespace` and a supported reproducible
  hash algorithm.

Example (the surrounding serving profile is deliberately unchanged):

~~~sh
VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_NANO=1 VLLM_CDNA2_MOONCAKE=1 \
MOONCAKE_CONFIG_PATH=/run/mooncake/store.json \
vllm serve /model --enable-prefix-caching \
  --prefix-caching-hash-algo sha256_cbor \
  --kv-transfer-config '{
    "kv_connector": "CDNA2MooncakeStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {"namespace": "team-a-nano-v1"}
  }'
~~~

`VLLM_CDNA2_MOONCAKE` must be absent, `0` or `1`; every other value fails.
Without the opt-in, Nano keeps its existing prefix-cache and `kv_transfer_config`
rejection and the runnable reference path is unchanged. Rollback is disabling
the flag (or removing the connector/prefix-cache flags) and returning to that
path; for a deployed image, keep the previous image from #117 as the rollback.
No deploy or image recipe is changed by #118.

## Shared interface for #119 and later families

The pure-stdlib module `vllm_cdna2.mooncake` owns the shared contract and never
imports Torch or vLLM. `vllm_cdna2.mooncake.connector` is the lazy vLLM adapter;
`vllm_cdna2.plugin` registers `CDNA2MooncakeStoreConnector` only when
`VLLM_CDNA2_MOONCAKE=1`.

| Interface item | Definition |
|---|---|
| `StateSpec` | One cache layer: `layer` name, `role` (`target` or `draft`), `kind` (`attention`, `mamba`, and future `conv`/`draft` kinds), `page_bytes`, and canonical `signature`. |
| `GroupSpec` | One vLLM `KVCacheGroup` in exact ID order: `role` (`target`, `draft` or `mixed`), `kind`, ordered `layers`, `block_size`, group `page_bytes`, manager class name, `prefix_cacheable`, and ordered `states`. |
| `LayoutContract` | Family/architecture/model/build identity, TP/depth, packed block and hash block sizes, hash algorithm/lookahead, ordered `groups`, and a SHA-256 layout `fingerprint`. |
| `nano_contract` | Pinned Nano builder. #119 adds a Mini builder for hybrid conv/attention and DSpark draft state using the same `GroupSpec`/`StateSpec`/`LayoutContract` structures and extends the adapter's spec extraction. |
| `validate_layout` | Exact group-count/order, layer-order, manager, prefix-cache policy, block size, page-byte, and state-signature comparison. Any drift fails closed. |
| `state_key` | Maps a contracted layer to its stock Mooncake rank-local group key; `group_index` resolves the layer's group. |
| `validate_request_hashes` | Recomputes and compares the request's chained block hashes under the contract. |
| `ContractStats` | Stock-compatible per-operation metrics records and reduced fields for CPU contract tests and the wrapper's producer/admission hooks. |

### Nano state layout

Nano has 32 recurrent (`M`) layers, 8 sparse attention (`*`) layers, and one
optional MTP draft attention layer at `model.layers.72.attention`. With vLLM
0.35's block-outermost packing (`BLHNC`) the contract is:

- four `MambaManager` groups, each holding every fourth recurrent layer in
  layer order (8 layers per group), with one `MambaSpec` state per layer:
  conv `(3 + depth, 16896)` BF16 and memory `(24, 64, 128)` FP32, `GDN_ATTN`,
  alignment 1, `tp_replicated=True`;
- one final `FullAttentionManager` group with the 8 target sparse layers
  (660 bytes per token each, `uint8`, one head slot, max TP shards 1); and
- when MTP depth is 1 or 2, that final group is `mixed`: it also carries the
  MTP draft layer as a distinct state region with 1156 bytes per token. In
  pinned vLLM 0.35 the draft layer shares the target-sparse block table and
  payload key, so separation is enforced by the distinct layer signature/page
  bytes, by requiring its presence at the end of that group only when depth > 0,
  and by the MTP-only lookahead hash and layout namespace. Depth 0 rejects a
  draft layer; depth 1/2 reject its absence or relocation.

Minimum packed block sizes are 1408 (depth 0), 1152 (depth 1) and 1216
(depth 2). Read-only helpers in `vllm_cdna2.mooncake` define the state bytes,
packed block sizes and layer roles so tests cannot silently drift from the
contracted layout.

### State keys and namespace

The user supplies `kv_connector_extra_config.namespace` (1-64 letters, digits,
`.` `_` `:` `-`; not `auto`). The wrapper derives the stock `cache_prefix` as:

~~~
cdna2.<family>.v<version>.<fingerprint[:32]>.<namespace>
~~~

and writes it into `kv_connector_extra_config.cache_prefix`. A supplied
`cache_prefix` is accepted only when it already equals that derived value;
any override is rejected. The layout fingerprint covers the family, architecture,
contract version, model name/identity, plugin build identity (project site hash
and pinned vLLM version), TP size, depth, block/hash sizes, hash algorithm,
lookahead, groups and every state signature. A stale prefix from another build,
model, TP, depth, block size, hash algorithm or layout cannot match.

The key matches stock vLLM 0.35 `PoolKey` for the rank-local Store layout
(`store_tp_size` and store-TP options are rejected by this contract):

~~~
<effective_cache_prefix>@<model_name>@tp_rank:<r>@pcp<p>@dcp<d>@pp_rank:<p>@group:<gid>@<block_hash_hex>
~~~

`store_namespace` is empty for this rank-local path. All layers in a group share
that group's key; the contract validates each layer's distinct state region
within it. If #119 gives a conv/attention or DSpark draft state its own vLLM
group, it receives its own validated group ID and therefore its own key. The
layout fingerprint is also part of the namespace, so changing a group or state
layout isolates existing entries even when a group ID happens to stay assigned.

### Block hash inputs

Only reproducible SHA-256 algorithms are admitted: `sha256_cbor` (canonical
CBOR; recommended and reproducible across languages/processes) and `sha256`
(Pickle, deterministic on the pinned runtime). `xxhash` and `xxhash_cbor` fail
closed. The Seed/`NONE_HASH` is derived from the fixed string `"vllm-none-hash"`.
Each full block hashes the exact vLLM tuple:

~~~
(parent_hash_or_NONE_HASH, tuple(block_token_ids), extra_keys)
~~~

Nano is text-only under this contract; LoRA, multimodal features, prompt
embeddings and request `cache_salt` fail closed. Without MTP,
`extra_keys=None`. With MTP depth 1/2, vLLM sets one hash-lookahead token, so
each block includes `extra_keys=(None, next_token)` and the last full block is
not hashed until its lookahead token exists; `hash_block_size` is the packed
`block_size` and `prefix_match_unit` must be unset or equal to it. The wrapper
recomputes every request's full chained hash list and rejects a wrong count,
wrong digest, or unsupported extra keys before a lookup or save. Changing a
lookahead token changes the MTP hash while leaving the target-only hash alone.

### Metrics fields

The stock Prometheus names are inherited unchanged:
`vllm:mooncake_store_operation_time_seconds`, `..._operation_total`,
`..._operation_keys_total`, `..._operation_bytes_total` and
`..._operation_failed_keys_total`, with operation/status labels. Every operation
reduces to:

`<operation>_count`, `_avg_ms`, `_p90_ms`, `_total_keys`, `_total_bytes`,
`_failed_keys`, `_error_count`

Stock operations are `lookup_exists`, `lookup_lease`, `save_exists`, `save_put`
and `load_get`. Project scheduling adds `contract_lookup` (`hit`, `miss`,
`pending` or `error`; `num_keys` is the request's hash count) and
`contract_validation` (`ok` or `error`; validation failures count one failed
key). The wrapper merges its project records with the stock worker records in
`get_kv_connector_stats()`; `ContractStats` mirrors the same reduction and
serialization fields for CPU tests. No byte metric is claimed as real transfer
evidence without #120/#121.

### Failure semantics

All admission and request-contract failures raise
`MooncakeContractError` (a `ValueError`) or a specific stock error; none falls
back to a stock connector or to a silent recompute of an invalid cache entry.
When a wrapper instance exists, failed lookups/validations are recorded as error
metrics before propagating. Stock `kv_load_failure_policy` remains `fail` by
default (`recompute` is allowed only when explicitly configured; ordinary
missing/evicted store entries are misses).

| Failure | Result |
|---|---|
| Opt-in absent/0/invalid; direct connector use without flag | Reject; Nano defaults unchanged. |
| Missing vLLM `MooncakeStoreConnector` or changed required API | Lazy import/interface check raises `RuntimeError`; no partial connector. |
| Missing/invalid `MOONCAKE_CONFIG_PATH` or JSON | Reject before stock connector construction. |
| Missing `mooncake.store` backend or symbols | Reject before store setup. |
| Missing/unsafe/`auto` namespace or unknown/rejected connector options | Reject before stock connector construction. |
| Wrong model/architecture, layout, group count/order, layer, spec/page bytes, manager, prefix caching or hybrid manager | Reject before stock connector construction. |
| Non-reproducible hash algorithm, tampered/wrong-count/wrong-length request hashes, unsupported request features | Reject requests at `on_new_request` / lookup; record error metrics. |
| Stock lookup raises or returns malformed result | Propagate error; record `contract_lookup` error; no fallback. |

## Evidence

Focused CPU tests are in `tests/cpu/test_mooncake_contract.py`,
`tests/cpu/test_mooncake_connector.py` and
`tests/draft_cpu/test_nano_mooncake.py`. They cover default-off/rollback,
valid/invalid Nano and MTP layouts, MTP state separation, exact group/state
validation, deterministic cross-process hashes, hash mismatch, namespace and
stale-prefix isolation, metrics reduction/merging, missing store/backend/stock
interfaces and lookup failures using only CPU stand-ins. They also cover
deferring the resolved hybrid block/mamba layout check from model construction
to connector admission, which runs after vLLM aligns the packed block size.

The [single-node MI210 qualification](../research/2026-12-28-nano-mooncake-single-node-mi210.md)
exercised the opt-in connector with a real Mooncake Store host-DRAM owner:
Store PUT/GET bytes, exact contract keys, cached tokens, forced fresh-worker
load without local prefill, exact parity, bounded memory, clean shutdown and
flag-off rollback passed on one MI210 node. Cross-node pooling (#121), Mini
(#122), lifecycle/failure coverage (#123) and performance qualification remain
outstanding.
