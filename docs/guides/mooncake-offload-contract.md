# Mooncake KV offload contract

**CPU contract and MI210 evidence · 28 December 2026 · #118, #119, #120, #121, #122 and #123**

This guide defines the opt-in project integration around vLLM 0.35.0
`MooncakeStoreConnector` and the shared cache-layout interface used by Nano and
Mini. It changes no serving default and makes no performance claim. Real
host-DRAM offload on MI210 is covered for one MI210 node by the
[single-node Nano qualification report](../research/2026-12-28-nano-mooncake-single-node-mi210.md),
the two-node InfiniBand host-DRAM pool by the
[cross-node Nano qualification report](../research/2026-12-28-nano-mooncake-cross-node-mi210.md),
both single-node and two-node Mini qualification by the
[Mini qualification report](../research/2026-12-28-mini-mooncake-mi210.md),
and the Nano pool lifecycle/failure matrix by the
[lifecycle qualification report](../research/2026-12-28-nano-mooncake-lifecycle-mi210.md);
Mini lifecycle/failure coverage remains deferred. The pinned
`mooncake-transfer-engine-rocm` wheel and image packaging belong to #117 and
must be installed from that outcome before GPU use. The
[Milestone 7 evidence audit](../research/2026-12-28-mooncake-milestone-7-audit.md)
consolidates exit criteria, artifact hashes, non-results, model/transport limits
and explicit non-claims.

## Opt-in and rollback

Mooncake is off unless **all** of these are explicit:

- `VLLM_CDNA2_ENABLE=1`, `VLLM_CDNA2_MOONCAKE=1` and, for Nano,
  `VLLM_CDNA2_NANO=1`;
- a supported contracted family/profile: Nano with prefix caching enabled and
  the standard hybrid KV cache manager, or one of the official Mini 4K/256K
  profiles described below with the standard hybrid KV cache manager;
- `MOONCAKE_CONFIG_PATH` naming a readable Mooncake store JSON file;
- the Mooncake Store Python backend (`mooncake.store` with
  `MooncakeDistributedStore` and `ReplicateConfig`) installed; and
- a valid `kv_transfer_config` for `CDNA2MooncakeStoreConnector` with an
  explicit `kv_connector_extra_config.namespace` and a supported reproducible
  hash algorithm.

Nano example (the surrounding serving profile is deliberately unchanged):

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

Mini example (use `configs/mini-4k.yaml` with or without the official DSpark
speculative config, or `configs/mini-256k.yaml`/`configs/mini-shared-256k.yaml`;
the DSpark profile and BF16 caches stay unchanged):

~~~sh
VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_MOONCAKE=1 \
MOONCAKE_CONFIG_PATH=/run/mooncake/store.json \
vllm serve /model --config configs/mini-shared-256k.yaml \
  --kv-transfer-config '{
    "kv_connector": "CDNA2MooncakeStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {"namespace": "team-a-mini-v1"}
  }'
~~~

`VLLM_CDNA2_MOONCAKE` must be absent, `0` or `1`; every other value fails.
Without the opt-in, Nano keeps its existing prefix-cache and
`kv_transfer_config` rejection, Mini keeps its existing `kv_transfer_config`
rejection in `mini_kv`, `mini_kv_dspark` and model admission, and both runnable
reference paths are unchanged. Mini validation reads the official DSpark and
publisher precision configuration without changing it. Rollback is disabling
the flag (or removing the connector/prefix-cache flags) and returning to that
path; for a deployed image, keep the previous image from #117 as the rollback.
No deploy or image recipe is changed by #118 or #119.

### Optional payload checksums

Stock vLLM 0.35 `MooncakeStoreConnector` transfers raw KV bytes without a
content checksum. The project contract adds an **off-by-default** per-key
integrity guard: set `kv_connector_extra_config.verify_checksum` to `true`
(boolean, default `false`). When enabled, the worker wrapper computes a SHA-256
over each key's ordered physical cache segments after a successful Store put
and writes it to a fixed-length sidecar key
`cdna2.integrity.v1.sha256.<sha256(kv_key)>`. When loading, it requires the 64
hex character sidecar, verifies the bytes written into the destination KV
segments, and treats a missing sidecar, wrong-size payload, or digest mismatch
as a failed load: the destination segments are zeroed, the corrupt KV key and
its sidecar are removed for a later fresh save, and stock
`kv_load_failure_policy` applies (`fail` returns a failed request; `recompute`
recomputes and repopulates). Sidecar keys are namespace-qualified through the
KV key digest and never alter the contracted KV keys. With the default off, the
wrapper leaves stock Store puts/gets untouched. The CPU/draft tests cover the
option validation, fixed sidecar naming, checksum/zero helpers and
fail-closed corruption handling; the Nano MI210 lifecycle qualification
exercised the enabled option across capacity, exhaustion, concurrency,
corruption, owner/master loss, restart repopulation and rollback.

## Shared interface for #119 and later families

The pure-stdlib module `vllm_cdna2.mooncake` owns the shared contract and never
imports Torch or vLLM. `vllm_cdna2.mooncake.connector` is the lazy vLLM adapter;
`vllm_cdna2.plugin` registers `CDNA2MooncakeStoreConnector` only when
`VLLM_CDNA2_MOONCAKE=1`.

| Interface item | Definition |
|---|---|
| `StateSpec` | One cache layer: `layer` name, `role` (`target` or `draft`), `kind` (`attention`, `mamba`, `conv`), `page_bytes`, and canonical `signature`. |
| `GroupSpec` | One vLLM `KVCacheGroup` in exact ID order: `role` (`target`, `draft` or `mixed`), `kind`, ordered `layers`, `block_size`, group `page_bytes`, manager class name, `prefix_cacheable`, ordered `states`, and optional canonical manager `options`. |
| `LayoutContract` | Family/architecture/model/build identity, TP/depth, base block and hash block sizes, hash algorithm/lookahead, ordered `groups`, and a SHA-256 layout `fingerprint`. Mini also binds its resolved `kv_cache_layout`, `cache_hit_alignment_tokens` and `max_model_len`; Nano's #118 fingerprint is unchanged. |
| `nano_contract` | Pinned Nano builder for Mamba/sparse-attention/MTP groups. |
| `mini_contract` | Pinned Mini builder for hybrid conv/attention and DSpark draft state using the same `GroupSpec`/`StateSpec`/`LayoutContract` structures. |
| `validate_layout` | Exact group-count/order, layer-order, manager, manager options, prefix-cache policy, block size, page-byte, and state-signature comparison. Any drift fails closed. |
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

### Mini state layout

Mini has 24 decoder layers and 48 visits: loop core layers 6..17 run three
passes and the remaining layers run once. The target has 48 convolution-state
visits (`model.layers.i.conv_state[.passp]`), 40 local-attention visits
(`SlidingWindowManager` sliding window 1024) and 8 full-attention visits at
layers 5, 11, 17 and 23. Target-only Mini therefore owns 96 cache layers.
Official DSpark (`depth=7`, seven proposals) adds three separate draft
attention layers: local `model.layers.0.self_attn.attn`,
`model.layers.2.self_attn.attn` and full
`model.layers.1.self_attn.attn` (99 cache layers).

Pinned vLLM 0.35 resolves Mini's default `LBNHC` layer-compact block-compact
layout (the Mini attention backend declares no layout preference); the
contract fails closed on any other layout. Page unification scales the 4-token
convolution pages to 8-token blocks so every state page is 131072 bytes:

- target conv: `AttentionSpec` BF16, 8 KV heads, packed head size 1024
  (content 2048 bytes per token, 16384 bytes per token of state), 8-token
  block, 131072-byte page; six `SlidingWindowManager` groups of eight states
  with `sliding_window=4`;
- target local attention: BF16, 8 KV heads, head size 128 (512-byte content
  per head, 4096 bytes per token), 32-token block, 131072-byte page; five
  `SlidingWindowManager` groups of eight states with `sliding_window=1024`;
- target full attention: same attention geometry, 32-token block,
  131072-byte page; one `FullAttentionManager` group with eight target states.
  With DSpark this group is `mixed` and carries the ninth draft full-attention
  state at the end with a distinct `role=draft` signature; and
- DSpark draft local attention: one `DFlashSlidingWindowManager` group with
  the two local draft states, 32-token blocks, 131072-byte state pages, and
  manager options `sliding_window=1024`, `num_speculative_tokens=7`,
  `max_in_flight_steps=2`, `num_lookahead_tokens=8`.

Target-only Mini has 12 groups (6 conv, 5 local, 1 full); DSpark Mini has 13
groups (the same 11 plus the mixed full group and the draft local group). The
base/scheduler block size is 32, but the conv groups have 8-token blocks, so
the contract hash block size is **8**, `cache_hit_alignment_tokens` is 32 and
`hash_lookahead_tokens` is 0 (DSpark does not add hash lookahead). State
signatures include the state role, so the draft full state in the mixed group
cannot be mistaken for a target state even though both share the group key.
The draft local group has its own group ID and therefore its own key; the
layout fingerprint, namespace and hash block sizes isolate target-only, DSpark,
4K and 256K entries.

### Mini admission rules

Opt-in Mini Mooncake accepts only the official profile geometry and formats and
fails closed before stock connector construction otherwise:

- TP1, PP1, DP1, CP1, no expert parallel; BF16 model and BF16 KV cache
  (`auto`/`bfloat16`), base block size 32, hybrid KV cache manager enabled,
  chunked prefill enabled, async scheduling at depth 2, `prefix_match_unit`
  unset, `num_hash_lookahead_tokens=0`, and a supported reproducible hash
  algorithm;
- target text geometry matches the locked Mini configuration (24 layers,
  hidden size 2304, 24/8 attention heads, head dim 128, 1024 sliding window,
  conv kernel 4, relative extent 1024, `d_rel=16`, loop core 6..17 with three
  passes, expected local layers);
- official 4K profile (`max_model_len=4096`): prefix caching disabled, 1-4
  sequences, at most 512 batched tokens and the default scheduler; target-only
  or official DSpark (4K DSpark accepts greedily or probabilistically sampled
  drafting); or
- official packed 256K profile (`max_model_len=262928`): DSpark required,
  prefix caching enabled, 4096 batched tokens, probabilistic drafting and
  either the independent chats profile (2 sequences, retention 0, default
  scheduler) or the shared-prefix profile (4 sequences, retention 16384,
  `SharedPrefixScheduler`). Target-only 256K and non-DSpark or wrong-depth
  speculation fail closed; and
- DSpark geometry: unquantized BF16 draft, method `dspark`, seven proposals,
  standard rejection, non-causal fill-in (`sample_from_anchor=False`), three
  layers with local layers 0 and 2, hidden 2304, 24/8 heads, head dim 128,
  intermediate 9216, sliding window 1024, draft block 8 (seven proposals),
  Markov rank 256 (`rnn_hidden`), maximum positions 1048576, target captures
  `[5, 23, 41, 48]`, no biases and no unsupported options or precision
  overrides. The validator only reads this configuration; official DSpark
  defaults and publisher precision are preserved.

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
and pinned vLLM version), TP size, depth, base/hash block sizes, hash algorithm,
lookahead, groups, every state signature, manager options and, for Mini, the
layout name, cache-hit alignment and `max_model_len`. A stale prefix from
another build, model, TP, depth, profile, block size, hash algorithm or layout
cannot match.

The key matches stock vLLM 0.35 `PoolKey` for the rank-local Store layout
(`store_tp_size` and store-TP options are rejected by this contract):

~~~
<effective_cache_prefix>@<model_name>@tp_rank:<r>@pcp<p>@dcp<d>@pp_rank:<p>@group:<gid>@<block_hash_hex>
~~~

`store_namespace` is empty for this rank-local path. All layers in a group
share that group's key; the contract validates each layer's distinct state
region within it. Mini conv groups have their own group IDs and keys; the two
DSpark local draft states have their own draft-only group/key, while the full
draft state shares the mixed target-full group key as in pinned vLLM and is
separated by its draft role/signature and layout namespace.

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
embeddings and request `cache_salt` fail closed. Mini is also text-only under
this contract and rejects the same unsupported request features. Without Nano
MTP, `extra_keys=None`. With Nano MTP depth 1/2, vLLM sets one hash-lookahead
token, so each block includes `extra_keys=(None, next_token)` and the last full
block is not hashed until its lookahead token exists; `hash_block_size` is the
packed `block_size` and `prefix_match_unit` must be unset or equal to it. For
Mini, request hashes are computed at the contracted 8-token hash block size
with `extra_keys=None` for both target-only and DSpark profiles (DSpark has no
hash lookahead). The wrapper recomputes every request's full chained hash list
and rejects a wrong count, wrong digest, or unsupported extra keys before a
lookup or save. Changing a lookahead token changes the Nano MTP hash while
leaving the target-only hash alone.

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
serialization fields for CPU tests. CPU contract tests use stand-ins; real
device transfer evidence is recorded in the #120 single-node and #121
cross-node qualification reports.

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
| Opt-in absent/0/invalid; direct connector use without flag | Reject; Nano and Mini defaults unchanged. |
| Missing vLLM `MooncakeStoreConnector` or changed required API | Lazy import/interface check raises `RuntimeError`; no partial connector. |
| Missing/invalid `MOONCAKE_CONFIG_PATH` or JSON | Reject before stock connector construction. |
| Missing `mooncake.store` backend or symbols | Reject before store setup. |
| Missing/unsafe/`auto` namespace or unknown/rejected connector options | Reject before stock connector construction. |
| Wrong model/architecture, layout, group count/order, layer, spec/page bytes, manager, manager options, prefix caching or hybrid manager | Reject before stock connector construction. |
| Unsupported Mini profile, geometry, draft geometry, speculative/length combination or Mini `kv_transfer_config` without opt-in | Reject before allocation/stock connector construction. |
| Non-reproducible hash algorithm, tampered/wrong-count/wrong-length request hashes, unsupported request features | Reject requests at `on_new_request` / lookup; record error metrics. |
| Stock lookup raises or returns malformed result | Propagate error; record `contract_lookup` error; no fallback. |
| Corrupted, truncated or modified KV payload, or missing checksum sidecar, with `verify_checksum=true` | Failed load: zero destination segments, remove corrupt key/sidecar, then `kv_load_failure_policy` (`fail` fails request; `recompute` recomputes and repopulates). With the default `verify_checksum=false`, stock raw-byte behaviour is unchanged. |

## Evidence

Focused CPU tests are in `tests/cpu/test_mooncake_contract.py`,
`tests/cpu/test_mooncake_connector.py`, `tests/cpu/test_mini_mooncake_contract.py`,
`tests/cpu/test_mini_mooncake_connector.py`,
`tests/draft_cpu/test_nano_mooncake.py`, `tests/draft_cpu/test_mini_mooncake.py`
and `tests/draft_cpu/test_mooncake_integrity.py`. They cover default-off/rollback,
valid/invalid Nano and Mini layouts, Mini hybrid conv/attention and DSpark draft
state separation, exact group/state/options validation, deterministic
cross-process hashes, hash mismatch, namespace and stale-prefix isolation,
Mini geometry/profile/speculation rejection, metrics reduction/merging, missing
store/backend/stock interfaces and lookup failures using only CPU stand-ins.
They also cover deferring the resolved hybrid block/mamba layout check from
Nano model construction to connector admission, which runs after vLLM aligns
the packed block size.

The [single-node Nano MI210 qualification](../research/2026-12-28-nano-mooncake-single-node-mi210.md)
exercised the opt-in Nano connector with a real Mooncake Store host-DRAM owner:
Store PUT/GET bytes, exact contract keys, cached tokens, forced fresh-worker
load without local prefill, exact parity, bounded memory, clean shutdown and
flag-off rollback passed on one MI210 node. The
[cross-node Nano MI210 qualification](../research/2026-12-28-nano-mooncake-cross-node-mi210.md)
extended the same opt-in connector and Nano contract to two MI210 nodes sharing
one Mooncake Store pool over InfiniBand RDMA (`mlx5_0`): each node contributed
its configured host-DRAM share, a fresh worker on either node loaded a prefix
written by the other with no local prefill, both directions recorded
35,844,096 PUT/GET bytes, exact parity and flag-off rollback passed, and the
pool, memory accounting and cleanup were bounded and recorded. The
[Mini MI210 qualification](../research/2026-12-28-mini-mooncake-mi210.md)
extended single-node host-DRAM offload and the two-node RDMA pool to Mini's
hybrid conv/attention plus DSpark draft state with the official 4K greedy
DSpark profile and publisher precision: on one node and in both cross-node
directions it recorded the same exact contract keys and PUT/GET bytes
(68 keys / 66,060,288 bytes stored, 62 keys / 59,768,832 bytes loaded), 256
cached tokens, 256 external prefix-cache hits with zero local prefix-cache
hits, 16- and 64-decision teacher reference checks, exact
continuation/rollback parity, bounded memory, clean shutdown and flag-off
rollback; the two-node run pooled 575,374,622,720 bytes (535.86 GiB) of
host DRAM over InfiniBand RDMA (`mlx5_0`). 256K probabilistic Mini profiles
remain outside that qualification. Mini device qualification (#122) is now
recorded there. The
[Nano pool lifecycle/failure qualification](../research/2026-12-28-nano-mooncake-lifecycle-mi210.md)
recorded capacity/eviction, space exhaustion, concurrent writers and readers,
stale-prefix isolation, checksummed corruption under fail/recompute policies,
owner/master loss, master/owner restart repopulation and flag-off rollback on
MI210, plus two-node RDMA peer-loss behavior with fail-closed and recompute
paths as recorded there; Mini lifecycle/failure coverage remains deferred and
performance qualification remains outstanding. The two-node failure injection
is process-level owner loss over RDMA (owner `SIGSTOP`/`SIGKILL`), not physical
RDMA link-down or a network partition, and the `verify_checksum` guard remains
off by default. No performance claim is made; the
[Milestone 7 evidence audit](../research/2026-12-28-mooncake-milestone-7-audit.md)
records the complete claim boundaries.
