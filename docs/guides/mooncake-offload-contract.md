# Mooncake KV offload contract

**CPU contract and MI210 evidence · 28 December 2026 · #118–#123, #175 and #176**

This guide defines the opt-in project integration around vLLM 0.35.0
`MooncakeStoreConnector`, direct `MooncakeConnector` P/D and `MultiConnector`
combined P/D+Store transfer, and the shared cache-layout interface used by
Nano and Mini. It changes no serving default and makes no performance claim.
The #175 Nano and #176 Mini P/D/MultiConnector gates are CPU-only; device
qualification is recorded for direct and combined P/D plus offload in #177,
#178 (Nano) and #179 (Mini). Real host-DRAM
offload on MI210 is covered for one MI210 node by the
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
reference paths are unchanged. The direct P/D and combined MultiConnector modes
documented below use the same opt-in flag and add `mooncake.engine` (and for
combined mode `MOONCAKE_CONFIG_PATH` plus `mooncake.store`). Mini P and D must
run the same official profile and, for DSpark profiles, the same DSpark
configuration. Mini validation reads the official DSpark and publisher
precision configuration without changing it. Rollback is disabling the flag
(or removing the connector/prefix-cache flags) and returning to that path; for
a deployed image, keep the previous image from #117 as the rollback. No deploy
or image recipe is changed by #118, #119 or #176.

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

## Direct P/D and combined MultiConnector contract (#175)

Issue #175 adds the CPU-only early compatibility and integration gate for
Nano disaggregated prefill/decode and simultaneous Store offload. It changes
no serving default, no deploy/image recipe and no model/publisher precision.
The contract is opt-in and default-off exactly as above.

### Early-gate verdict for pinned upstream

Inspected source is vLLM `0.35.0` at
`4cc0dd4cb95e7cbe783e2532778520cfda95b914` (pinned upstream tree; paths below
are relative to that tree).

**Verdict:** the pinned upstream path supports the Nano hybrid cache state and
optional MTP draft state at the layout, registration and transfer-planning
level, with two explicit upstream behavior limits recorded for device
qualification. This is a CPU/source verdict only: no RDMA, GPU, proxy-network,
numerical-parity or performance claim is made here. Unsupported or ambiguous
configurations fail closed at model/connector admission.

Evidence from the pinned source and CPU probe:

- `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`
  defines `MooncakeConnector(KVConnectorBase_V1, SupportsHMA)` (line 800) and
  `get_required_kvcache_layout` (lines 854-876) returning `LBHNC` for non-MLA
  models. The Nano attention backend supports only `BLHNC`;
  `vllm/v1/attention/backends/utils.py::resolve_kv_cache_layout` treats the
  connector value as a preference, logs a warning and resolves `BLHNC` when it
  is the only supported candidate. The CPU probe confirmed
  `connector_required_layout=LBHNC`, `nano_supported_layouts=[BLHNC]`,
  `resolved_layout=BLHNC`.
- The same connector preserves hybrid group identity and Mamba/GDN state:
  `MooncakeConnectorScheduler._get_remote_prefill_token_count` (lines
  1113-1119) returns `N-1` prompt tokens for Mamba, and
  `_truncate_mamba_request_for_prefill` (lines 1122-1153) drops the final
  prompt token on P before lookup/caching and calls
  `request.truncate_block_hashes(hash_block_size, num_hash_lookahead_tokens)`.
  `MooncakeConnectorWorker._get_request_block_runs` (lines 2224-2290) keeps
  per-group block-id identity and skips null Mamba placeholder blocks;
  `_logical_to_kernel_block_ids` (lines 2061-2086) expands attention groups
  without expanding Mamba groups.
- Nano's discovery loop is `NanoSpeculatorConfig(MTPSpeculatorConfig)` with
  `EagleSpeculatorConfig.draft_kv_depends_on_lookahead = True`
  (`vllm/v1/worker/gpu/spec_decode/eagle/config.py:42`). The pinned MTP
  speculator config therefore has `num_prefill_lookahead_tokens = 1`,
  `num_hash_lookahead_tokens = 1` and `projects_context_kv = False`
  (`vllm/v1/worker/gpu/spec_decode/speculator_config.py:49,70,152-165`);
  `MooncakeConnectorWorker.projects_draft_context_kv` is false (lines
  1399-1401), so the upstream `requires_draft_context_kv` guard (lines 3250,
  3463) does not reject Nano MTP. The optional draft attention layer
  `model.layers.72.attention` shares the final mixed attention group with the
  eight sparse target layers.
- A CPU probe using the pinned source, real pinned `KVCacheConfig` planning
  and CPU KV-cache allocation, and `MooncakeConnectorWorker.register_kv_caches`
  confirmed the exact 5 contracted Nano groups and per-group page bytes for
  depth 0, 1 and 2. It registered 40 layer regions at depth 0 and 41 at depth
  1/2 (including the draft layer), coalesced to 5 transfer regions, and built
  transfer descriptors covering every byte of one block: `35,844,096` bytes
  at depth 0, `36,905,472` at depth 1 and `38,398,720` at depth 2. This
  verifies the state/layer/transfer-region contract, not a device transfer.
- `MultiConnector` (`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`)
  implements the expected combined semantics: `get_num_new_matched_tokens`
  (lines 524-556) checks children in order, returns `(None, False)` while any
  child is asynchronously pending, and selects the first child with a positive
  match; `update_state_after_alloc` (lines 557-569) gives the selected child
  the external token count and gives every other child the same real blocks
  with zero external tokens; `request_finished_all_groups` (lines 704-719)
  calls every child, aggregates async saves and merges disjoint
  `kv_transfer_params`; `register_kv_caches`, `start_load_kv`,
  `wait_for_save` and `get_transfer_results` fan out/aggregate to all children.
  Both `MooncakeConnector` and the project Store wrapper implement
  `SupportsHMA` and support lookahead block hashes, so HMA and Nano MTP depth
  1/2 are admitted.
- The upstream Store worker exposes `reuse_pd_transfer_engine`
  (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py`
  lines 1521-1526, 1642-1646, 2122; connector `supports_sleep_mode` line 145):
  the Store child attaches to the shared TransferEngine only when the first
  child MooncakeConnector has already registered it, otherwise worker startup
  raises. The Store lookup path (`worker.py` lines 2863-2917, 2897-3045)
  uses configurable `lookup_timeout_s` (default `1.0`, must be positive) with a
  fixed `CircuitBreaker` of 3 consecutive failures, 30 s cooldown and a probe
  window equal to `lookup_timeout_s`; lookup timeout/error returns a miss.
  `kv_load_failure_policy` (`fail` default or `recompute`) remains the vLLM
  scheduler policy (`vllm/v1/core/sched/scheduler.py:204-205`).

**Recorded upstream limits (not silent scope reductions):**

1. `MooncakeConnector` does not clip trailing Mamba speculative scratch blocks
   from its P/D block-id exchange. The shared helper
   `clip_ssm_state_blocks` exists in
   `vllm/distributed/kv_transfer/kv_connector/utils.py:89-96` and is used by
   NIXL (`nixl/base_scheduler.py:163,312-314`) and MoRIIO
   (`moriio/moriio_connector.py:1449,1682`), but not by MooncakeConnector.
   Mamba managers reserve `num_speculative_blocks` equal to Nano MTP depth
   (`vllm/model_executor/layers/mamba/abstract.py:111-116`), so depth 1/2
   direct P/D transfers the running-state block plus scratch slots. The target
   state block is at the same leading position on both sides, and the probe
   registers/plans the transfer correctly, so this is not a state-format
   blocker; #177/#178 must confirm output parity, byte accounting and that
   scratch-slot bytes do not affect decode. If device evidence shows an issue,
   the recorded resolution is a follow-up upstream use of
   `clip_ssm_state_blocks` (or fail-closed depth 0) rather than silent
   weakening.
2. With MTP depth 1/2, P's truncated prefill computes the draft KV entry at the
   final truncated position using the token P samples after the shortened
   prompt, whereas D runs the full prompt and caches block hashes with the true
   next prompt token as the one-token lookahead. Hash lookahead prevents Store
   reuse of that mismatched block; direct P/D nevertheless transfers the
   unhashed suffix without a hash check. Target verification still governs
   sampled outputs, but #177/#178 must validate MTP depth 1/2 acceptance and
   continuation parity against the non-disaggregated reference, and must not
   claim MTP device qualification from this CPU gate.

### Mini early-gate verdict for pinned upstream (#176)

Issue #176 extends the same `TransferSettings`/`PDTransportSettings` validation
and guarded `CDNA2MooncakeConnector`/`CDNA2MultiConnector` admission wrappers to
the official Mini profiles, including hybrid convolution/local/full attention
groups and DSpark draft history. It remains CPU/source contract evidence only;
no GPU, RDMA, proxy-network, numerical-parity or performance claim is made here.

**Verdict:** the pinned upstream path supports the contracted Mini hybrid and
DSpark states at the layout, registration, transfer-planning and context-KV
requirement level, with the explicit upstream behavior limits recorded below.
A CPU probe using the pinned vLLM planner, CPU KV allocation and
`MooncakeConnectorWorker.register_kv_caches`/transfer planning for the exact
contracted Mini layout verified:

- real `get_kv_cache_groups` and `contract.mini_contract` agree group-for-group
  at target-only depth 0 (12 groups, 96 cache layers) and official DSpark depth
  7 (13 groups, 99 cache layers), including the mixed full-attention group
  carrying the ninth draft full-attention state and the separate
  `DFlashSlidingWindowManager` draft-local group with its exact manager
  options;
- `MooncakeConnectorWorker` registers one region per cache layer (96 target
  layers; 99 with DSpark), expands a single block into 96 or 99 transfer
  descriptors covering every contracted state byte (12,582,912 bytes for
  target-only; 12,976,128 bytes with DSpark; including the mixed 9-state group
  and draft-local 2-state group) with no missing or overlapping state and no
  prepare error;
- `DFlashSpeculatorConfig` (inherited by `DSparkSpeculatorConfig` and
  `Inkling2DSparkSpeculatorConfig`) declares `projects_context_kv=True`, so
  `MooncakeConnectorWorker.projects_draft_context_kv` is true for official
  Mini DSpark and the pull metadata carries `requires_draft_context_kv=True`.
  The peer check accepts Mini DSpark only when both sides configure the same
  drafter (`projects_draft_context_kv=True`); otherwise it returns the fail-
  closed error `Missing draft context KV. Configure the same drafter on
  prefill.` Target-only and DSpark endpoints also differ in their registered
  draft layers and fail transfer alignment. The project contract rejects
  `prefill_context_kv_only` and thus requires the same full official DSpark
  configuration on P and D, not an asymmetric prefill-only drafter;
- DSpark exposes `num_lookahead_tokens=8` for seven fill-in proposals,
  `num_prefill_lookahead_tokens=1` and `num_hash_lookahead_tokens=0`
  (`draft_kv_depends_on_lookahead=False`). These values, the
  `speculator_config.projects_context_kv` interface and the
  `DFlashSlidingWindowManager` options (`sliding_window=1024`,
  `num_speculative_tokens=7`, `max_in_flight_steps=2`,
  `num_lookahead_tokens=8`) are gated at Mini admission and fail closed if
  missing or changed;
- the pinned Mini attention backends declare no KV cache layout preference, so
  upstream `MooncakeConnector.get_required_kvcache_layout` would resolve its
  general `LBHNC` preference instead of the contracted Mini `LBNHC` layout.
  The project wrapper overrides the layout preference to `LBNHC` only for
  `inkling2_loop`/Mini (`CDNA2MooncakeConnector` and `CDNA2MultiConnector`);
  Nano keeps the upstream preference and its backend-resolved `BLHNC`, and
  other layouts fail closed at Mini admission.

**Recorded Mini upstream behavior limits (not silent scope reductions):**

1. Mini convolution, local sliding-window and DSpark draft-local groups use
   leading null blocks for out-of-window positions. `MooncakeConnectorScheduler`
   clips sliding-window groups to `cdiv(window, block_size)+1` blocks and
   `_get_request_block_runs` explicitly skips null blocks only for
   `MambaManager`; for Mini the clipped suffix alignment drops leading nulls in
   the normal scheduler path, and the CPU gate validates the options and
   transfer plan rather than the device bytes. #179 must verify long-prompt and
   boundary-length byte accounting, no null-block writes, and continuation/
   teacher parity for both 4K and 256K profiles before any device claim.
2. Mini DSpark context KV is produced on P from target hidden states and then
   transferred with the mixed full-attention and draft-local groups. D still
   recomputes the final prompt token after loading external KV (the scheduler
   decrements `num_computed_tokens` by one when a full prompt is loaded), which
   overwrites the final token's target/conv/DSpark-context state locally. The
   CPU gate does not claim that P and D hidden states are numerically identical
   at every earlier position or that MTP/DSpark acceptance is device-qualified;
   #179 must compare official Mini DSpark P/D outputs and teacher references
   against the unchanged reference and record the result. No upstream blocker
   was found for the contracted DSpark states at the CPU state/layout level.
3. `MooncakeConnectorScheduler` applies its Mamba/DeepSeek-V4.1 `N-1` prefill
   truncation only to Mamba or bounded-replay groups, not Mini's
   convolution/sliding groups; Mini therefore uses the standard full-prompt
   transfer plus D's one-token recomputation above. This is recorded as a
   qualification requirement, not a reason to narrow Mini profiles.
4. Mini 4K target-only/DSpark and 256K DSpark profiles are contract-admitted;
   #122/Milestone 7 device-qualified only the 4K greedy DSpark Store path.
   Direct P/D and combined MultiConnector device qualification for Mini is
   #179; 256K probabilistic profiles remain contract-only until qualified.
   Mini lifecycle/failure coverage remains deferred and no performance claim is
   made.

### Roles, configuration and validation

The plugin redirects the pinned factory entries for `MooncakeConnector` and
`MultiConnector` to project admission subclasses (`vllm_cdna2.mooncake.pd`)
only when `VLLM_CDNA2_MOONCAKE=1`; with the flag off the upstream registry,
Nano/Mini defaults and the non-disaggregated reference path are untouched. The
wrapper class names `CDNA2MooncakeConnector` and `CDNA2MultiConnector` are also
registered as opt-in aliases so upstream `MultiConnector` child-stat
reconstruction and Prometheus metrics resolve them in the API server.
`CDNA2MooncakeStoreConnector` remains registered by the plugin as the
project-admitted Store wrapper. Direct P/D needs `mooncake.engine`; combined
mode also needs `MOONCAKE_CONFIG_PATH` and the `mooncake.store` backend because
its second child is the project Store wrapper. The same roles, child order,
extras, engine-id and timeout/lease/lookup policies apply to both Nano and
Mini; Mini additionally validates the official Mini geometry/DSpark state and
derives the `LBNHC` layout preference (see Mini sections below).

Supported modes are mutually exclusive and strictly validated:

| Mode | Top-level `kv_connector` | Allowed roles and children |
|---|---|---|
| Store offload (existing) | `CDNA2MooncakeStoreConnector` | `kv_producer`, `kv_consumer` or `kv_both`; optional `lookup_timeout_s`; `reuse_pd_transfer_engine` rejected standalone. |
| Direct P/D | `MooncakeConnector` | `kv_producer` on P or `kv_consumer` on D only (no `kv_both`); `kv_connector_module_path` must be unset; extras limited to `bootstrap_server_address`, `kv_lease_duration`, `num_workers`, `mooncake_protocol` (`rdma`/`tcp`), `device_name`, optional `peer_tp_size`. |
| Combined P/D + Store | `MultiConnector` | Top-level `kv_producer` or `kv_consumer`; exactly two ordered dict children: child 0 `MooncakeConnector` with the same role as top-level, child 1 `CDNA2MooncakeStoreConnector` (the project Store wrapper). P Store child role `kv_producer` or `kv_both`; D Store child role `kv_consumer`. Top-level extra contains only `connectors`. Child `engine_id`, child `kv_load_failure_policy`, unknown child keys, stock `MooncakeStoreConnector` child, reversed/unordered children and unknown extras fail closed. |

In combined mode the Store child accepts `namespace` (required),
`reuse_pd_transfer_engine` (boolean; true is recommended and requires child 0
first), `lookup_timeout_s`, `save_decode_cache` and the other existing Store
fields; unsupported Store TP/chunk/pool options remain rejected. Runtime
Store-wrapper admission enables `reuse_pd_transfer_engine` only inside the
explicit MultiConnector Store-child construction context; a standalone
`CDNA2MooncakeStoreConnector` admission with `reuse_pd_transfer_engine: true`
is rejected before stock connector construction. Direct P/D
`kv_connector_extra_config` and MultiConnector child 0's
`kv_connector_extra_config` must be mappings (explicit `null` or other
non-mapping values fail closed). P and D Store
children sharing a pool must use the same namespace and matching layout/model/
depth/hash/TP configuration; the contract derives each Store child's
`cache_prefix` from that namespace and layout fingerprint. D's optional
`save_decode_cache: true` lets the Store child also save newly completed decode
blocks; both children still receive every save/finish hook from
`MultiConnector`, with the first positive child (`MooncakeConnector`) chosen
for load when both match.

Heterogeneous tensor-parallel direct P/D (#306) adds an optional
`peer_tp_size` to the same direct `MooncakeConnector` extras (and MultiConnector
child 0 extras). When omitted, local-only admission is unchanged. When declared
on both role endpoints it must be a positive integer and fails closed on a
non-divisible ratio, unsupported TP size, or unsupported family/profile:
Nano admits only target-only (depth 0) direct P/D between TP1 and TP2
(`peer_tp_size=1` on TP2, `peer_tp_size=2` on TP1); Nano heterogeneous MTP
depth 1/2 and heterogeneous combined `MultiConnector`/Store mode are rejected.
Mini remains TP1-only and rejects any declared TP2 or heterogeneous peer.
Same-TP declarations keep the existing Nano TP1/TP2 and combined rules. The
project wrapper marks the contracted Nano replicated KV cache (Mamba
`tp_replicated=True`, sparse attention `max_tp_shards=1`) for pinned
`MooncakeConnector` sender planning and requires equal P/D region payload byte
lengths, so pinned upstream's TP1->TP2 sender offset path cannot mis-slice the
single full replicated producer block while TP2->TP1 keeps single-rank dedup.
The project Store layout fingerprint and `tp_rank` keys remain TP-local: cross-TP
Store entries are not loadable and heterogeneous combined offload stays
unsupported; combined mode remains same-TP only. Rollback is omitting the
declaration/disabling the opt-in flags and returning to the TP1 P/D or
non-disaggregated reference path; no serving default changes.

`engine_id` is optional at top level; vLLM generates one if absent and the
proxy discovers P's actual value from the bootstrap `/query` response. If
provided it must be a 1-128 character whitespace-free token and is inherited
by both children. `MultiConnector._get_connector_classes_and_configs` passes
`KVTransferConfig(**ktc, engine_id=engine_id)` (pinned upstream lines
304-319), so a child `engine_id` is rejected before it can raise a duplicate
keyword `TypeError`.

Bootstrap/timeout policy is validated from the existing upstream environment
variables and extras:

| Item | Default | Contract |
|---|---|---|
| `VLLM_MOONCAKE_BOOTSTRAP_PORT` | `8998` | Integer 1-65535; P's proxy `--prefill URL BOOTSTRAP_PORT` must use this port, or the external address when `bootstrap_server_address` is set. |
| `VLLM_MOONCAKE_CONNECTOR_TIMEOUT` | `30.0` | Positive finite seconds; applies to bootstrap registration/metadata HTTP phases. |
| `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` | `480` | Positive integer seconds; P block expiry/pull wait bound. |
| `bootstrap_server_address` | unset | Optional `host:port` (IPv6 bracketed) in MooncakeConnector extras; disables the embedded P bootstrap server. |
| `kv_lease_duration` | unset | Optional positive finite seconds in MooncakeConnector extras; set the same value on P and D (D renews, P enforces). |
| `peer_tp_size` | unset | Optional positive integer declaration in direct P/D or MultiConnector child 0 extras; Nano heterogeneous TP1/TP2 requires target-only depth 0 direct P/D, Mini rejects any peer TP>1, and heterogeneous combined Store mode is rejected. |
| `lookup_timeout_s` | `1.0` | Positive finite seconds in Store extras; circuit breaker remains fixed at 3 failures / 30 s cooldown with this probe window. |
| `kv_load_failure_policy` | `fail` | `fail` or `recompute`, validated on the top-level transfer config. |

The proxy contract is mirrored by
`proxy_request_kv_transfer_params` / `validate_proxy_kv_transfer_params`:
P requests carry exactly `do_remote_decode=true`,
`do_remote_prefill=false` and `transfer_id=xfer-<request_id>` with
`max_tokens=1` and `stream=false`; D requests carry
`do_remote_decode=false`, `do_remote_prefill=true`, the P bootstrap
`http://host:port` URL built by the upstream proxy (MooncakeConnector appends
`/query` to it), P's discovered `remote_engine_id` and the same transfer id. The
upstream proxy uses `/health` on the P API and `/query` on the bootstrap
server. No new health or metrics endpoint is added; existing upstream
MooncakeConnector transfer metrics and Store/project metrics remain in place
(`MultiConnector` groups child stats by connector class name).

Direct P/D example (P shown; D uses `kv_role: kv_consumer` on the decode node,
with the same model/cache/MTP configuration):

~~~sh
VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_NANO=1 VLLM_CDNA2_MOONCAKE=1 VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 vllm serve /model --enable-prefix-caching   --prefix-caching-hash-algo sha256_cbor   --kv-transfer-config '{
    "kv_connector": "MooncakeConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {"kv_lease_duration": 120}
  }'
# Proxy: --prefill http://PREFILL_HOST:8010 8998 --decode http://DECODE_HOST:8020
~~~

Combined P/D + Store example (P shown; D uses top-level `kv_consumer`, child 0
`kv_consumer`, child 1 `kv_consumer` with the same namespace and optional
`save_decode_cache: true`):

~~~sh
VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_NANO=1 VLLM_CDNA2_MOONCAKE=1 MOONCAKE_CONFIG_PATH=/run/mooncake/store.json vllm serve /model --enable-prefix-caching   --prefix-caching-hash-algo sha256_cbor   --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
      "connectors": [
        {
          "kv_connector": "MooncakeConnector",
          "kv_role": "kv_producer",
          "kv_connector_extra_config": {"kv_lease_duration": 120}
        },
        {
          "kv_connector": "CDNA2MooncakeStoreConnector",
          "kv_role": "kv_both",
          "kv_connector_extra_config": {
            "namespace": "team-a-nano-pd",
            "reuse_pd_transfer_engine": true
          }
        }
      ]
    }
  }'
~~~

Mini direct P/D uses the same direct `MooncakeConnector` config and the unchanged
Mini profile/DSpark config on P and D (P shown; D uses `kv_role: kv_consumer`):

~~~sh
VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_MOONCAKE=1 VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 \
vllm serve /model --config configs/mini-4k.yaml \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {"kv_lease_duration": 120}
  }'
# The official DSpark speculative config is added as usual; P and D must match.
~~~

Mini combined P/D + Store (P shown; D uses top-level `kv_consumer`, child 0
`kv_consumer`, child 1 `kv_consumer` with the same namespace and optional
`save_decode_cache: true`):

~~~sh
VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_MOONCAKE=1 \
MOONCAKE_CONFIG_PATH=/run/mooncake/store.json \
vllm serve /model --config configs/mini-4k.yaml \
  --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
      "connectors": [
        {
          "kv_connector": "MooncakeConnector",
          "kv_role": "kv_producer",
          "kv_connector_extra_config": {"kv_lease_duration": 120}
        },
        {
          "kv_connector": "CDNA2MooncakeStoreConnector",
          "kv_role": "kv_both",
          "kv_connector_extra_config": {
            "namespace": "team-a-mini-pd",
            "reuse_pd_transfer_engine": true
          }
        }
      ]
    }
  }'
~~~

Rollback remains disabling the opt-in flags/connector/prefix-cache flags and
returning to the unchanged non-disaggregated reference path; for combined
deployments, removing the Store child or using direct P/D or Store-only mode
provides P/D-only or offload-only rollback. `mooncake_protocol` accepts `rdma`
or `tcp` in the contract, but only RDMA is in scope for cross-node
qualification; TCP is diagnostic only and no TCP qualification is claimed.

### Mini direct P/D and combined MultiConnector contract (#176)

The #176 extension reuses the same `TransferSettings`/`PDTransportSettings`,
role/config/bootstrap/timeout/lease/lookup/proxy validators, child ordering
rules, first-positive-child load and both-children-save semantics and guarded
`CDNA2MooncakeConnector`/`CDNA2MultiConnector` admission path as #175. It adds
Mini-specific layout/state admission without weakening Nano checks:

- `validate_mini_model_config` validates the official Mini geometry, profile,
  DSpark configuration/precision and upstream DSpark context-KV/lookahead
  interface, then dispatches the transfer config through the shared
  `validate_transfer_config` for Store-only, direct P/D or combined mode; its
  returned `TransferSettings` gives `mode`, `role`, `pd`/`store`, `children`
  and `store_role`. Mini Store-only behavior and its #119 layout fingerprint
  are unchanged;
- direct `MooncakeConnector` P/D and combined `MultiConnector` (strictly
  `[MooncakeConnector, CDNA2MooncakeStoreConnector]`) admit the same official
  Mini 4K target-only/DSpark and 256K DSpark profiles as Store-only, with the
  same role, engine-id, timeout, lease, lookup-breaker, cache-prefix and
  `reuse_pd_transfer_engine` context rules; unsupported Mini profiles,
  geometry, draft/length/speculation combinations, layouts, manager options,
  draft-state layer order, missing DSpark `speculator_config`/lookahead
  interfaces, missing backends/engine or malformed children fail closed before
  upstream construction;
- the project layout preference override returns `LBNHC` for contracted Mini
  in direct and combined modes. Store-only Mini remains `LBNHC`; a resolved
  `LBHNC` or any other layout fails admission. `VLLM_CDNA2_MOONCAKE` remains
  off by default and disabling it restores Mini's prior `kv_transfer_config`
  rejection and non-disaggregated reference path;
- target/draft separation remains exact: the mixed full-attention group
  carries the eight target full states plus the ninth `role=draft` full state
  at the end with a distinct signature; the two local DSpark draft states own
  a separate `DFlashSlidingWindowManager` group/key; target-only vs DSpark and
  4K vs 256K layouts have distinct fingerprints and namespaces. Mini P and D
  must run the same profile and DSpark configuration because
  `requires_draft_context_kv` is sent by DSpark workers; mismatched endpoints
  fail transfer preparation/alignment. No Mini state or DSpark draft layer is
  silently dropped or narrowed.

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
| `TransferSettings` / `PDTransportSettings` | Pure validation result for Store-only, direct P/D or combined Multi mode: mode, roles, engine id, child order, Store settings, validated bootstrap/timeout/lease/proxy fields. |
| `validate_transfer_config`, `validate_pd_transfer_config`, `validate_multi_transfer_config` | Fail-closed family-mode config validators used by `validate_nano_model_config`, `validate_mini_model_config` and guarded runtime admission; enforce roles, exact child order, extras, engine-id and Store child rules. |
| `validate_mooncake_env`, `validate_pd_extra_config`, `validate_bootstrap_address`, `validate_proxy_bootstrap_url`, `validate_engine_id`, `store_lookup_policy`, `require_engine` | Validate timeout/bootstrap/lease/engine/backend contracts and the fixed 3-failure/30 s Store lookup circuit-breaker policy. |
| `proxy_request_kv_transfer_params`, `validate_proxy_kv_transfer_params` | Exact upstream disaggregation proxy P/D `kv_transfer_params` hook contract; decode `remote_bootstrap_addr` is the upstream `http://host:port` URL. |
| `register_pd_connectors` and `vllm_cdna2.mooncake.pd` | Opt-in-only factory redirection to project admission wrappers around pinned upstream `MooncakeConnector`/`MultiConnector`; unchanged upstream registry when opt-in is off. |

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
contract fails closed on any other layout. Upstream `MooncakeConnector` asks
for `LBHNC` (its heterogeneous-TP preference); because Mini is contracted and
qualified at TP1 on `LBNHC`, the project P/D and MultiConnector wrappers return
`LBNHC` for Mini only, preserving the #119 layout and Store-only behavior.
Page unification scales the 4-token convolution pages to 8-token blocks so
every state page is 131072 bytes:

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
4K and 256K entries. Direct P/D transfers the same 12/13 groups (96/99 cache
layers) by layer/group page identity and does not use Store keys; combined
MultiConnector gives the Store child the namespace-derived `cache_prefix` for
the same layout fingerprint. DSpark P/D requires the same drafter on P and D
because the mixed full group and draft-local group participate in the
`requires_draft_context_kv` handshake described above.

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
  defaults and publisher precision are preserved;
- DSpark upstream interface gate: `speculator_config.projects_context_kv=True`,
  `num_lookahead_tokens=8`, `num_prefill_lookahead_tokens=1`,
  `num_hash_lookahead_tokens=0`, `draft_kv_depends_on_lookahead=False` and
  `num_scheduled_spec_tokens=7`; model config
  `num_lookahead_tokens`/`num_prefill_lookahead_tokens` must match, and
  missing/changed interfaces or options fail closed. `prefill_context_kv_only`,
  adaptive verification, local argmax reduction, custom loaders/options and
  precision overrides remain rejected; and
- direct P/D and combined MultiConnector accept only the shared roles/child
  order/extras/engine-id rules in the table above, with both P and D using the
  same profile and DSpark configuration, and the same `LBNHC` layout.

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
| Unsupported Mini profile, geometry, draft geometry, speculative/length combination, DSpark context-KV/lookahead interface, Mini layout/hybrid/DSpark state or Mini `kv_transfer_config` without opt-in | Reject before allocation/stock connector construction. |
| Non-reproducible hash algorithm, tampered/wrong-count/wrong-length request hashes, unsupported request features | Reject requests at `on_new_request` / lookup; record error metrics. |
| Stock lookup raises or returns malformed result | Propagate error; record `contract_lookup` error; no fallback. |
| Corrupted, truncated or modified KV payload, or missing checksum sidecar, with `verify_checksum=true` | Failed load: zero destination segments, remove corrupt key/sidecar, then `kv_load_failure_policy` (`fail` fails request; `recompute` recomputes and repopulates). With the default `verify_checksum=false`, stock raw-byte behaviour is unchanged. |
| Direct P/D or MultiConnector config with unsupported role, extra, child order/name, child `engine_id`, Store option, unsupported Mini profile/state or malformed model family | Reject at model/connector admission before upstream construction; missing `mooncake.engine`, `mooncake.store`, `MOONCAKE_CONFIG_PATH`, DSpark `speculator_config`/lookahead interface or upstream interface fails closed. |
| Mini P and D with different profile/DSpark drafter or target-only vs DSpark mismatch | Reject at transfer preparation/alignment (`requires_draft_context_kv`/layer mismatch); no silent fallback to a mismatched layout. |
| Invalid timeout/bootstrap/lease/engine-id/lookup-timeout value or standalone Store `reuse_pd_transfer_engine` | Reject before construction; fixed lookup circuit breaker thresholds cannot be overridden. |
| Declared heterogeneous TP ratio non-divisible/unsupported, Nano heterogeneous depth != 0 or combined Store mode, or Mini TP != 1 | Reject at model/connector admission before upstream construction; runtime sender planning also rejects unequal replicated region payload lengths and unsupported/non-divisible TP sizes. |
| Missing upstream `MooncakeConnector`/`MultiConnector` registry entries or required API | Opt-in plugin registration fails closed; default-off leaves upstream registry untouched. |

## Evidence

Focused CPU tests are in `tests/cpu/test_mooncake_contract.py`,
`tests/cpu/test_mooncake_connector.py`, `tests/cpu/test_mini_mooncake_contract.py`,
`tests/cpu/test_mini_mooncake_connector.py`,
`tests/cpu/test_mini_mooncake_disaggregation.py`,
`tests/cpu/test_mooncake_disaggregation.py`,
`tests/draft_cpu/test_nano_mooncake.py`, `tests/draft_cpu/test_mini_mooncake.py`
and `tests/draft_cpu/test_mooncake_integrity.py`. They cover default-off/rollback,
direct P/D and combined MultiConnector config/role/child-order/engine-id/
bootstrap/timeout/lease/lookup-breaker/proxy hook contracts, guarded wrapper
admission, first-child load priority with both children saving,
valid/invalid Nano and Mini layouts, Mini hybrid conv/attention and DSpark draft
state separation, exact group/state/options validation, deterministic
cross-process hashes, hash mismatch, namespace and stale-prefix isolation,
Mini geometry/profile/speculation rejection, metrics reduction/merging, missing
store/backend/stock interfaces and lookup failures using only CPU stand-ins.
They also cover deferring the resolved hybrid block/mamba layout check from
Nano model construction to connector admission, which runs after vLLM aligns
the packed block size. The Mini disaggregation tests cover direct and combined
Mini admission across 4K/256K profiles, same role/child-order/timeout/lease/
lookup-breaker/wrapper guards, Mini `LBNHC` layout preference preservation,
first-child load plus both-children-save semantics, DSpark interface/lookahead
gating, target/draft state and manager-option rejection, missing upstream
interfaces and default-off rollback; the CPU source/planner probe described in
the Mini early-gate verdict is retained outside Git with the #176 evidence.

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

The [Mini combined P/D plus Store MI210 qualification](../research/2026-12-31-mini-combined-pd-store-mi210.md)
extended combined `MultiConnector` `[MooncakeConnector, CDNA2MooncakeStoreConnector]`
qualification to the official Mini 4K greedy DSpark profile on two MI210 nodes
over InfiniBand RDMA (`mlx5_0`, protocol `rdma`): direct P→D transferred
72,744,960 bytes / 99 descriptors covering all 99 target/draft state layers;
the P Store child wrote 59,768,832 bytes / 62 keys, and a fresh decode worker
loaded the aligned 256-token prefix (59,768,832 GET bytes / 62 keys,
`cached_tokens=256`, `external_unspecified=256`, `p2p=0`, `local_compute=1`,
zero local prefix hits) with exact reference parity and strict Mini teacher
checks (< 0.02 nat). P/D-only, offload-only and Mooncake-off reference
rollbacks passed; 256K probabilistic Mini profiles, TP2/heterogeneous-TP Mini,
Mini lifecycle/failure coverage and performance qualification remain open.
