# Two-node Mooncake P/D and KV offload runbook

**Draft operator runbook · 30 December 2026 · Issue [#183](https://github.com/n1024829/vllm-mi250/issues/183) · Milestone [#8](https://github.com/n1024829/vllm-mi250/milestone/8)**

Use this guide to deploy and operate the MI210 two-node Mooncake prefill/decode
(P/D) topology with optional host-DRAM KV offload. It is based on merged,
qualified evidence only: the Milestone 7 Store offload and lifecycle reports
for #120–#123 and the qualified direct Nano P/D run through the upstream
disaggregation proxy for #177. Combined P/D plus Store qualification (#178
Nano, #179 Mini), the full failure/capacity/recovery matrix (#180) and
numerical acceptance (#181) are still pending; sections that must be finalised
after those results land are marked **Pending** and must not be claimed as
qualified.

Mooncake is **opt-in and off by default**. No serving default, decoder or
publisher precision changes. This guide makes **no performance claim**: early
timings are diagnostic only until #181/#182 complete.

## Qualified scope

| Issue | Status | Qualified scope | Explicit limits / pending work |
|---|---|---|---|
| [#175](https://github.com/n1024829/vllm-mi250/issues/175) | Closed, CPU contract (`f84a158`) | Pinned vLLM 0.35 `MooncakeConnector`, `MultiConnector` with `MooncakeConnector` first and project `CDNA2MooncakeStoreConnector` second, role/config/engine-id/bootstrap/timeout/lease/lookup-breaker/proxy contract; Nano layout and admission tests. | CPU/source only; no device, RDMA, proxy-network, parity or performance claim. Recorded upstream limits: Mamba speculative scratch slots are not clipped for depth 1/2; lookahead hash mismatch on the final truncated draft position for depth 1/2. |
| [#176](https://github.com/n1024829/vllm-mi250/issues/176) | Closed, CPU contract (`73d7637`) | Shared Mini contract for direct P/D and combined `MultiConnector` across official 4K/256K profiles, hybrid conv/local/full attention and DSpark draft state, `LBNHC` layout preference, same-profile/DSpark handshake and fail-closed admission. | CPU/source only; no Mini device P/D or combined claim. Direct P/D and combined Mini device qualification is #179; 256K probabilistic Mini profiles remain contract-only. |
| [#177](https://github.com/n1024829/vllm-mi250/issues/177) | Closed, qualified (`2fee413`; tested source `7052c99`) | Mistral 5 Nano target-only depth 0 (`configs/nano-4k.yaml`, BF16, TP1/PP1, eager, 4,096-token model context, two request slots), two exclusive MI210 nodes, one GPU each, separate P and D through pinned upstream proxy and project-admitted direct `MooncakeConnector` over InfiniBand RDMA (`mlx5_0`, protocol `rdma`). Exact output/log-probability parity vs non-disaggregated reference, no prompt recomputation on fresh D, 35,844,096-byte direct transfer, clean shutdown, basic producer-unavailable `fail`/`recompute` controls and flag-off reference rollback. | No combined P/D+Store, no Store reuse, no Nano MTP depth 1/2 device P/D, no Mini, no full failure/capacity matrix, no physical RDMA link-down/partition test, no performance claim. |
| [#178](https://github.com/n1024829/vllm-mi250/issues/178) | **Pending** | Placeholder for Nano combined P/D plus Store offload in one run using `MultiConnector` with both upstream children saving and both paths evidenced. | Not qualified. Do not deploy combined mode from this draft. Finalise topology, Store reuse after fresh/restarted D, byte/key evidence, P/D-only and offload-only rollback and memory accounting after #178 merges. |
| [#179](https://github.com/n1024829/vllm-mi250/issues/179) | **Pending** | Placeholder for Mini combined P/D plus Store offload with official DSpark, hybrid cache state and draft history on two MI210 nodes. | Not qualified. Finalise Mini profile/DSpark limits, long-prompt/null-block and teacher/reference checks after #179 merges. |
| [#180](https://github.com/n1024829/vllm-mi250/issues/180) | **Pending** | Placeholder for the full failure/capacity/recovery matrix: Store outage, lost RDMA, P/D restart, full/evicted pool, bounded timeouts, circuit breaker, `fail`/`recompute`, stale-prefix isolation and cleanup. | Only #177 basic direct P/D failure and Milestone 7 Nano Store lifecycle evidence are qualified separately. Finalise recovery matrix and breaker/full-pool results after #180 merges. |
| [#181](https://github.com/n1024829/vllm-mi250/issues/181) | **Pending** | Placeholder for ADR 0002/#105 numerical acceptance applied to disaggregated and combined offload workloads. | No claimable timing until this gate passes. |
| [#182](https://github.com/n1024829/vllm-mi250/issues/182) | **Pending** | Placeholder for protocol comparison against non-disaggregated-plus-offload, disaggregated-without-offload and reference baselines. | No performance claim. |
| [#184](https://github.com/n1024829/vllm-mi250/issues/184) | **Pending** | Final dated evidence/claim-boundary audit. | Pending all prior evidence issues. |

Milestone 7 Store-only evidence is also in scope as supporting evidence:

| Issue | Qualified scope |
|---|---|
| #120 | One MI210 node, Nano target-only Store host-DRAM offload over RDMA `mlx5_0`; fresh worker loaded a 1,408-token prefix with 5 keys / 35,844,096 bytes and no local prefill. |
| #121 | Two MI210 nodes, one shared Mooncake Store pool over InfiniBand RDMA, Nano both directions, 5 keys / 35,844,096 bytes, 535.86 GiB aggregate pool from observed entitlement. |
| #122 | Mini official 4K greedy DSpark single-node and two-node Store host-DRAM offload over RDMA `mlx5_0`: 68 keys / 66,060,288 bytes stored, 62 keys / 59,768,832 bytes loaded, 256 cached tokens and zero local hits. |
| #123 | Nano Store lifecycle/failure matrix on one and two MI210 nodes with `verify_checksum=true`: capacity/eviction, exhaustion, concurrent writers/readers, stale-prefix isolation, corruption, owner/master loss and restart repopulation. Mini lifecycle/failure coverage remains deferred/pending #180. |

## Topology and architecture

The qualified topology has two separate exclusive MI210 nodes, one GPU per
node. The prefill (P) worker and decode (D) worker are separate processes on
separate nodes; the upstream disaggregation proxy sends the prefill request and
streams the decode response. In combined mode there is also one shared
Mooncake Store pool: a master process and one host-DRAM owner segment per node.
Store data is held in host DRAM, not GPU VRAM.

~~~text
                 operator/client
                       |
                [proxy API :PROXY_PORT]
                       |  (default loopback on node A; put behind
                       |   authenticated/TLS ingress for remote clients)
          +------------+-------------+
          |                          |
   Node A (MI210)              Node B (MI210)
   P worker API                D worker API
   role kv_producer            role kv_consumer
   engine_id P                 engine_id D
   bootstrap /query            remote_bootstrap_addr = http://P:BOOTSTRAP
          |  direct MooncakeConnector P->D over InfiniBand RDMA (mlx5_0)
          +--------------------------+
          |  (combined MultiConnector only; pending #178/#179)
          |  direct P->D first-child path
          |  project CDNA2MooncakeStoreConnector second child
          |        |                         |
          |   Store master :RPC_PORT  (one per pool, usually node A)
          |   Store owner A segment   Store owner B segment
          |   (host DRAM share A)     (host DRAM share B)
          +------------------------------------+
                  P2P handshake / RDMA transfers
~~~

### Roles, engine IDs and request flow

- **P worker:** `kv_role: kv_producer`; direct `MooncakeConnector` or child 0
  of `MultiConnector`. Serves the prefill API and embeds the upstream
  `MooncakeBootstrapServer` unless `bootstrap_server_address` is set.
- **D worker:** `kv_role: kv_consumer`; direct `MooncakeConnector` or child 0
  of `MultiConnector`; reads KV from P or, in combined mode, can also load
  from Store. The Store child on P may be `kv_producer` or `kv_both`; on D it
  must be `kv_consumer`.
- **Proxy:** pinned upstream `mooncake_connector_proxy.py`; forwards
  `/v1/completions` and `/v1/chat/completions`, waits for P `/health` and P
  bootstrap `/query`, then sends P requests with `do_remote_decode=true`,
  `do_remote_prefill=false`, `transfer_id=xfer-<request_id>`, `max_tokens=1`
  and `stream=false`, and D requests with `do_remote_decode=false`,
  `do_remote_prefill=true`, `remote_bootstrap_addr=http://host:port`,
  `remote_engine_id` and the same `transfer_id`.
- **Engine IDs:** `engine_id` is optional at the top level, 1–128
  whitespace-free characters, and is inherited by both `MultiConnector`
  children. Child `engine_id` is rejected. If omitted, vLLM generates one and
  the proxy discovers P's actual value from bootstrap `/query`; give P and D
  distinct explicit IDs for operator clarity. Restart the proxy after changing
  P's engine ID so it re-discovers the new value.
- **Store master/owners:** the master tracks segments and metadata; each node
  contributes one host-DRAM segment through `mooncake_client` (or a Store
  worker requester with `global_segment_size=0`). The master must be started
  before owners and workers. In Milestone 7 production-side evidence the
  producer set `MOONCAKE_PREFERRED_SEGMENT` to its own node's segment so a
  written prefix stayed on the producer node's DRAM; consumers then read
  remotely. This is a Store-only / combined-mode setting, not a direct-P/D
  requirement.

### Direct P/D vs combined `MultiConnector`

| Mode | Top-level connector | Allowed configuration | Status |
|---|---|---|---|
| Direct P/D | `MooncakeConnector` | P `kv_producer`, D `kv_consumer` only; no `kv_both`; no `kv_connector_module_path`; extras limited to `bootstrap_server_address`, `kv_lease_duration`, `num_workers`, `mooncake_protocol`, `device_name`; needs `mooncake.engine`; top-level `kv_load_failure_policy` is `fail` or `recompute`. | Nano device-qualified #177 (target-only depth 0); Mini CPU contract only #176; pending #179. |
| Combined P/D + Store | `MultiConnector` | Top-level `kv_producer`/`kv_consumer`; exactly two ordered children: child 0 `MooncakeConnector` with the same role as top-level, child 1 `CDNA2MooncakeStoreConnector`; top-level extras only `connectors`; Store child requires `namespace` and optionally `reuse_pd_transfer_engine` (true recommended and requires child 0 first), `lookup_timeout_s`, `save_decode_cache`, `verify_checksum` and existing Store fields; no child `engine_id`, child `kv_load_failure_policy`, unknown keys, reversed children or stock Store child; needs `mooncake.engine`, `MOONCAKE_CONFIG_PATH` and `mooncake.store`. | **Pending #178/#179**; CPU contract #175/#176 only. Do not claim device combined operation yet. |
| Store offload only | `CDNA2MooncakeStoreConnector` | `kv_producer`, `kv_consumer` or `kv_both`; namespace required; `verify_checksum` optional (default false); `reuse_pd_transfer_engine` rejected standalone. | Nano #120/#121/#123 and Mini 4K greedy DSpark #122 qualified; Mini lifecycle pending. |

In combined mode the first child with a positive match is selected for loading
(`MooncakeConnector` has priority); both children receive save/finish hooks
and both save. P and D Store children sharing a pool must use the same
namespace and matching model/layout/depth/hash/TP configuration; the contract
derives each Store child's `cache_prefix` and rejects an override. P and D
must use the same model profile; for Mini DSpark profiles they must configure
the same official DSpark drafter (asymmetric drafter/target-only mismatches
fail closed).

### RDMA transport and cache layout

- **Transport:** cross-node qualification requires InfiniBand RDMA; the
  qualified device is `mlx5_0`, port 1, `InfiniBand`, `4: ACTIVE`,
  `5: LinkUp`, `200 Gb/sec (4X HDR)`. Set `mooncake_protocol: "rdma"` and
  `device_name: "mlx5_0"` (Store JSON uses `protocol: "rdma"` and
  `device_name: "mlx5_0"`; owners use `-protocol=rdma -device_names=mlx5_0`).
  TCP is accepted by the contract only as an explicit diagnostic and is not
  qualified or counted. Set `VLLM_HOST_IP` to the node's reachable host
  address so P2P handshakes use the correct interface.
- **Namespace and keys:** user namespace is 1–64 letters, digits, `.`, `_`,
  `:`, `-`; not `auto`. Effective namespace is
  `cdna2.<family>.v1.<fingerprint[:32]>.<namespace>`. The rank-local Store key
  is
  `<effective_cache_prefix>@<model_name>@tp_rank:<r>@pcp<p>@dcp<d>@pp_rank:<p>@group:<gid>@<block_hash_hex>`.
  The fingerprint covers family/architecture/build identity, TP, depth,
  block/hash sizes, hash algorithm, lookahead, groups, every state signature,
  manager options and Mini layout/profile identity. Use `sha256_cbor`
  (cross-process reproducible; `xxhash`/`xxhash_cbor` fail closed).
- **Nano layout:** `BLHNC` (5 groups, 4 Mamba groups + 1 full/mixed attention
  group); one 1,408-token target-only block is 35,844,096 bytes. Depth 1/2
  adds the draft layer and speculative scratch bytes; depth 1/2 device P/D is
  not claimed by #177.
- **Mini layout:** `LBNHC` (12 target-only groups; 13 with official DSpark
  depth 7); conv groups use 8-token blocks and the contract hash block size is
  8. Official 4K greedy DSpark Store qualification stored 68 keys /
  66,060,288 bytes and loaded 62 keys / 59,768,832 bytes for a 256-token
  prefix. 256K probabilistic profiles are contract-only until qualified.
- **Share limits:** host-DRAM owner segments only; no GPU-direct/VRAM RDMA,
  no SSD/NVMe tier, no cross-node TCP qualification. Store TP and chunk/pool
  options are rejected by the contract (`store_tp_size` etc.); the qualified
  shape is TP1/PP1 with rank-local Store layout. Do not apply the 80% DRAM
  share per rank; compute one node budget and divide across ranks.

## Pool sizing and allocation

### Observed entitlement, never Slurm memory fields

Slurm's `mem=1M` and `RealMemory=1` fields are unusable on these MI210 nodes.
Do not use them as budget inputs. On the tested nodes the cgroup v1 limit was
unset (`9223372036854771712`) and the cgroup accounting was not a usable
allocation limit; record that mismatch and the actual observed entitlement.
Collect the runtime facts inside the allocation with commands such as:

~~~sh
awk '/MemTotal/ {printf "MemTotal bytes: %d\n", $2 * 1024}' /proc/meminfo
awk '/MemAvailable/ {printf "MemAvailable bytes: %d\n", $2 * 1024}' /proc/meminfo
cat /sys/fs/cgroup/memory.max 2>/dev/null || true
cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || true
scontrol show node "$SLURMD_NODENAME" | tr ' ' '\n' \
  | grep -E '^(RealMemory|MemSpecLimit|AllocMem|FreeMem)=' || true
ibv_devices && ibstat mlx5_0 && rdma link show
ls -l /dev/infiniband
~~~

Record both the Slurm-reported fields and the observed values in the
sanitised evidence record, state explicitly whether they disagree, and use the
observed runtime entitlement for the budget.

### Procedure

Compute one budget per node, then divide it across the ranks on that node:

~~~text
entitlement     = min(/proc/meminfo MemTotal, finite cgroup limit if present)
gross_budget    = floor(0.80 * entitlement)
reserves        = 16 GiB OS/kernel/agent
                  + 1 GiB owner local buffer per node
                  + ranks_per_node * (12 GiB vLLM worker
                    + 2 GiB requester local buffer
                    + 3 GiB allocator/overhead)
node_budget     = floor(0.80 * entitlement) - reserves
per_rank_share  = floor(node_budget / ranks_per_node / 16 MiB) * 16 MiB
node_contribution = per_rank_share * ranks_per_node
pool_capacity   = sum(node_contribution for each node)
~~~

- Never apply 80% per rank: the 80% ceiling applies to the node's observed
  entitlement before reserves and before dividing across ranks.
- Keep reserves explicit and match them to the actual local buffers
  (`local_buffer_size` owner and requester settings, OS/agent, workers and
  allocator headroom). For the qualified TP1 case, `ranks_per_node=1`, the
  reserve total is 34 GiB (36,507,222,016 bytes) per node and the owner local
  buffer is 1 GiB; requester local buffer was 2 GiB per worker. If a node has
  multiple ranks, count the per-rank vLLM/requester/allocator reserves for
  every rank and do not reuse the one-rank total blindly.
- Align each rank share down to 16 MiB; do not round up past the node
  budget.
- Verify deployed segment capacities against the master's
  `/get_segments_detail` and `/metrics` (`master_total_capacity_bytes`) and
  compare with the configured shares and allocator capacities byte-for-byte.
  A mismatch is a fail-closed preflight failure, not a tuning opportunity.

### Worked example from Milestone 7 / #177 nodes

Both Milestone 7 cross-node runs and the #177 direct P/D run used the same two
MI210 node classes. The qualified M7 budget (Node A and Node B, one rank per
node, 16 MiB alignment) was:

| Budget item | Node A | Node B |
|---|---:|---:|
| Observed `/proc/meminfo` `MemTotal` (bytes) | 540,612,485,120 | 269,898,194,944 |
| Observed in GiB | 503.48 | 251.36 |
| 80% gross budget (bytes) | 432,489,988,096 | 215,918,555,955 |
| Reserves, 1 rank/node (bytes) | 36,507,222,016 | 36,507,222,016 |
| Node budget after reserves (bytes) | 395,982,766,080 | 179,411,333,939 |
| Ranks per node | 1 | 1 |
| Per-rank share aligned down to 16 MiB (bytes) | 395,975,852,032 | 179,398,770,688 |
| Node contribution to pool (bytes) | 395,975,852,032 | 179,398,770,688 |
| **Aggregate pool capacity (bytes)** | **575,374,622,720 (535.86 GiB)** | |

In the #121/#122 qualification the master reported two `OK` RDMA segments with
capacities 395,975,852,032 and 179,398,770,688 bytes and
`master_total_capacity_bytes=575374622720`, matching the table. `MemAvailable`
stayed above 69 GiB on Node B and 114 GiB on Node A during the pool run; HBM
peak stayed below 97% of 68,702,699,520 bytes on both nodes. The smaller
single-node and lifecycle runs used explicit 128 MiB–8 GiB owner segments,
not the full pool; those small sizes and short lease TTLs are test settings,
not production defaults.

The #177 direct P/D run used no Store owner pool; its memory accounting used
the same observed entitlement and recorded bounded host `MemAvailable`
(minimum 526,998,839,296 bytes on Node A and 258,650,411,008 bytes on Node B),
peak process-tree RSS 5.67/5.27 GiB, and peak HBM 94.63%/94.75% of 63.98 GiB.
Do not copy its observed process RSS as a capacity reservation: use the
explicit reserve formula above.

### Capacity, eviction, checksum, timeout and circuit-breaker settings

All Mooncake features remain off unless explicitly enabled
(`VLLM_CDNA2_ENABLE=1`, `VLLM_CDNA2_MOONCAKE=1`, and for Nano
`VLLM_CDNA2_NANO=1`; valid `kv_transfer_config`, and for Store modes a
readable `MOONCAKE_CONFIG_PATH` with `mooncake.store`; direct P/D also needs
`mooncake.engine`). Unknown values fail closed.

| Setting | Safe/default value | Qualified behavior and operator note |
|---|---|---|
| `kv_load_failure_policy` | `fail` | `fail` returns a failed request (HTTP 500 or bounded transport error) rather than corrupt output; `recompute` recomputes locally and repopulates exact parity. Validated on top-level transfer config only; child policy keys are rejected. |
| `verify_checksum` | `false` (off by default) | Opt-in per-key SHA-256 sidecar `cdna2.integrity.v1.sha256.<sha256(kv_key)>`; enables fail-closed load verification and zeroes destination segments on corrupt/missing sidecar. Milestone 7 Nano lifecycle exercised true; Mini/combined qualification pending. No performance cost/benefit claim; choose explicitly. |
| `lookup_timeout_s` | `1.0` s | Positive finite seconds for Store lookup; fixed circuit breaker is **3 consecutive failures**, **30 s cooldown**, probe window equal to `lookup_timeout_s`; timeout/error returns a miss. Fixed breaker thresholds cannot be overridden. Full internal breaker-open device behavior is pending #180. |
| `VLLM_MOONCAKE_CONNECTOR_TIMEOUT` | `30.0` s | Positive finite seconds for bootstrap registration/metadata HTTP phases. |
| `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` | `480` s | Positive integer seconds; P block expiry/pull wait bound. |
| `VLLM_MOONCAKE_BOOTSTRAP_PORT` | `8998` | Integer 1–65535; must match proxy `--prefill URL BOOTSTRAP_PORT`, or use `bootstrap_server_address` (host:port, IPv6 bracketed) to disable the embedded server. |
| `kv_lease_duration` | unset | Optional positive finite seconds in `MooncakeConnector` extras; set the same value on P and D (D renews, P enforces). |
| Master `--default_kv_lease_ttl` | explicit per deployment | Main M7 runs used `3600000`; the 5-minute capacity test used a short test value. Test leases are not production defaults; choose from workload reuse/expiry needs and record it. |
| Owner segment capacity + local buffers | sized from node budget | Full segment returns partial PUT failures and failed keys rather than corrupt data; keep total pool + buffers + reserves within the node budget. |
| Store child `save_decode_cache` | unset/false | Optional `true` in combined D Store child lets D save newly completed decode blocks; both children already receive save hooks. Pending #178 device qualification. |
| `reuse_pd_transfer_engine` | `false`; `true` recommended in combined | Only valid inside `MultiConnector` Store child; requires `MooncakeConnector` child 0 first. Standalone Store admission with `true` is rejected. Pending #178 device qualification. |
| Namespace | explicit unique string | Never `auto`; rotate namespace to isolate tenants/builds/pools. Stale namespace, old-build fingerprint and wrong-hash keys are isolated and not served. |

Capacity and eviction observations from Milestone 7 Nano lifecycle: a 128 MiB
segment held 15 of 20 keys before partial PUT failures (4 keys /
28,409,856 bytes stored, 1 failed key per write); a full segment rejected 2 of
4 keys with `codes={-200}` and returned `cached_tokens=0` with exact local
recompute, not corrupt output. Missing/evicted keys become misses; the master
log exposed no eviction counter (`eviction_metrics_seen=0`). Do not assume
fairness, multi-tenant quotas or an automatic retry budget beyond these
qualified behaviors.

## Ports, bind addresses and security

The upstream proxy, vLLM worker APIs, bootstrap server and Mooncake Store
RPC/P2P endpoints have **no built-in TLS or authentication** in the qualified
combination. The #177 run relied on an exclusive private-cluster Slurm
allocation, node-IP-scoped worker APIs, a loopback-only proxy and stopping all
processes at the end. Treat the nodes and fabric as a trusted deployment
boundary; if clients are remote, put an authenticated/TLS ingress or gateway
in front of the proxy. Do not hardcode private IPs, hostnames, credentials or
tokens in Git, docs or examples; use placeholders and runtime injection.

| Component | Required port / endpoint | Qualified bind / addressing | Firewall guidance |
|---|---|---|---|
| P API | `<P_API_PORT>` (example `8010`) | Node A private node address; loopback only if proxy is co-located and ingress fronts it. | Allow proxy (and P health checks) only; do not expose publicly. |
| D API | `<D_API_PORT>` (example `8020`) | Node B private node address; proxy must reach it. | Allow proxy/node-local health checks only. |
| Proxy API | `<PROXY_PORT>` (upstream default `8000`, example `8080`) | Default upstream bind is `127.0.0.1`; #177 bound proxy to Node A loopback. Bind a restricted internal address only behind authenticated ingress if clients are remote. | Allow client ingress path only; proxy has no built-in auth/TLS. |
| P bootstrap `/query` | `<P_BOOTSTRAP_PORT>` (default `8998`; #177 used a free port) | #177 embedded bootstrap listened on `0.0.0.0` on an ephemeral reachable port; restrict to node addresses or bind/reachably scope it. Proxy/worker D queries `/query`. | Allow D worker and proxy readiness queries; block other sources. |
| Mooncake master RPC | `<MASTER_RPC_PORT>` (explicit; e.g. `--rpc_port`; #121 used a free port) | Master host (Node A in M7), `rpc_address=0.0.0.0` observed by default in master log. | Allow only owners/workers on the two allocated nodes. |
| Mooncake master metrics/admin HTTP | `<MASTER_METRICS_PORT>` | Master host; `/metrics`, `/get_segments_detail`, `/query_key` admin endpoints used in qualification. | Allow monitoring/admin host only; sanitise query keys/logs. |
| Owner client / Store transfer endpoint | `<OWNER_CLIENT_PORT>` and Transfer Engine P2P handshake/listener ports | Owner `mooncake_client` binds a client service and P2P handshake listener on the node address (ephemeral ports observed; `P2PHANDSHAKE` metadata). | Allow allocated nodes to reach each other on owner client, P2P handshake and segment listener TCP/UDP ports plus the ephemeral range used by `P2PHANDSHAKE`; open only between the two node addresses. |
| Worker Transfer Engine | ephemeral P2P handshake/listener port | Worker binds its node's address via `VLLM_HOST_IP`; mooncake logs print the listening endpoint. | Same node-to-node allowlist as Store transfer. |
| InfiniBand fabric | RDMA `mlx5_0`, port 1 | Requires `/dev/infiniband` (uverbs/umad/rdma_cm/issm), active 200 Gb/s 4X HDR InfiniBand port and matching SM fabric; container must not mount `/dev/infiniband` `nodev`. | Use the cluster's IB partition/fabric isolation; no TCP substitution claim. |

Sanitised placeholders used throughout this guide:

~~~sh
PREFILL_HOST=192.0.2.10      # example RFC 5737 address; replace at runtime
DECODE_HOST=192.0.2.20
MASTER_HOST="$PREFILL_HOST"
MASTER_RPC_PORT=<rpc-port>
MASTER_METRICS_PORT=<metrics-port>
P_API_PORT=8010
D_API_PORT=8020
P_BOOTSTRAP_PORT=8998
PROXY_PORT=8080
OWNER_CLIENT_PORT_A=<port>
OWNER_CLIENT_PORT_B=<port>
OWNER_CLIENT_PORT=<port>
NODE_HOST=<node-reachable-address>
NODE_NAME=<node-a-or-node-b>
NODE_SHARE_BYTES=<aligned-node-share-bytes>
MASTER_PID=<pid>
OWNER_A_PID=<pid>
OWNER_B_PID=<pid>
PREFILL_PID=<pid>
DECODE_PID=<pid>
PROXY_PID=<pid>
STORE_CONFIG=/run/mooncake/store.json
NANO_MOONCAKE_YAML=<private-copy-of-configs-nano-4k.yaml>
UPSTREAM_PROXY=<pinned-upstream-mooncake_connector_proxy.py>
LOG_DIR=<private-log-dir>
~~~

Use environment/secret injection for any API key; do not commit credentials or
private paths. The upstream proxy forwards an `Authorization: Bearer
$OPENAI_API_KEY` header if set, but that is not proxy authentication. Keep
Mooncake config, Store JSON, checkpoint paths and raw logs outside Git and
store only sanitised evidence.

## Configuration and process management examples

### Store master, owners and requester JSON

Start the master before owners and workers. In the pinned 0.3.14 master log,
`--port` is accepted but deprecated in favour of `--rpc_port`; choose explicit
ports to keep firewall rules stable. The tested M7 master used local
`/metrics` on `--metrics_port` with `--enable_metric_reporting=false`; the
owner and worker P2P endpoints are advertised by P2P handshake, so record
their allocated host/port pairs from the logs.

~~~sh
# Node A: master (one per pool)
mooncake_master --rpc_port="$MASTER_RPC_PORT" \
  --metrics_port="$MASTER_METRICS_PORT" \
  --enable_metric_reporting=false \
  --default_kv_lease_ttl=3600000 \
  >"$LOG_DIR/mooncake-master.log" 2>&1 &

# On each node: host-DRAM owner segment (start after master)
mooncake_client -host="$NODE_HOST" -port="$OWNER_CLIENT_PORT" \
  -master_server_address="$MASTER_HOST:$MASTER_RPC_PORT" \
  -metadata_server=P2PHANDSHAKE -protocol=rdma -device_names=mlx5_0 \
  -global_segment_size="${NODE_SHARE_BYTES}B" \
  -local_buffer_size=1073741824B \
  >"$LOG_DIR/mooncake-owner-${NODE_NAME}.log" 2>&1 &
~~~

Requester JSON for both P and D Store children (pass via
`MOONCAKE_CONFIG_PATH="$STORE_CONFIG"`; set `local_buffer_size` to match the
reserve you recorded):

~~~json
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "<MASTER_HOST>:<MASTER_RPC_PORT>",
  "protocol": "rdma",
  "device_name": "mlx5_0",
  "global_segment_size": 0,
  "local_buffer_size": "2GB",
  "enable_offload": false
}
~~~

Before starting workers, verify Store readiness with a fresh requester
(18-byte put/get or 1 MiB SHA-256 probe in both directions for cross-node) and
check the master:

~~~sh
curl -fsS "http://$MASTER_HOST:$MASTER_METRICS_PORT/metrics" \
  | grep -E 'master_(total_capacity|allocated|mount_segment)' || true
curl -fsS "http://$MASTER_HOST:$MASTER_METRICS_PORT/get_segments_detail" || true
~~~

The exact admin path/response is part of the pinned 0.3.14 master used in
qualification; treat query keys and host addresses as private. Expect two
`OK` `rdma` segments whose capacities equal the configured shares, and
`master_total_capacity_bytes` equal to the pool total. For direct P/D only,
skip the Store master/owners and requester JSON.

### P and D workers

Use an unchanged official profile for the reference path; for Mooncake
workers keep a private copy that adds only the opt-in settings tested in
qualification. For Nano, the #177 profile copy enabled prefix caching and set
`prefix-caching-hash-algo: sha256_cbor` on top of `configs/nano-4k.yaml`. For
Mini, use the unchanged official `configs/mini-4k.yaml` (4K greedy DSpark with
the official speculative settings) plus `sha256_cbor`; keep local prefix
caching disabled as required by the 4K admission rules. Mini direct/combined
device commands remain **pending #179**.

~~~sh
# Direct P/D, P side (Nano example; D uses kv_role kv_consumer and its own engine_id)
export VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_NANO=1 VLLM_CDNA2_MOONCAKE=1
export VLLM_CDNA2_NANO_4K=1 VLLM_CDNA2_NANO_INDEX=scalar
export VLLM_PLUGINS=vllm_cdna2 VLLM_HOST_IP="$PREFILL_HOST"
export VLLM_MOONCAKE_BOOTSTRAP_PORT="$P_BOOTSTRAP_PORT"
vllm serve /model --host "$PREFILL_HOST" --port "$P_API_PORT" \
  --config "$NANO_MOONCAKE_YAML" --served-model-name nano-4k \
  --enable-prompt-tokens-details \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail",
    "engine_id": "prefill-1",
    "kv_connector_extra_config": {
      "mooncake_protocol": "rdma",
      "device_name": "mlx5_0",
      "num_workers": 10,
      "kv_lease_duration": 120
    }
  }' >"$LOG_DIR/prefill.log" 2>&1 &
~~~

Set the equivalent variables and config on D with `VLLM_HOST_IP="$DECODE_HOST"`
and `"kv_role": "kv_consumer"` (and a distinct `engine_id`, e.g.
`decode-1`). For Mini, use the official Mini config and DSpark settings on
both P and D; P and D must match exactly. Do not set `kv_connector_module_path`;
the opt-in plugin must redirect `MooncakeConnector`/`MultiConnector` to the
project admission wrappers. Verify that redirect before relying on admission:

~~~sh
python -B - <<'PY'
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
for name in ("MooncakeConnector", "MultiConnector"):
    cls = KVConnectorFactory.get_connector_class_by_name(name)
    print(name, cls.__module__, cls.__qualname__)
PY
~~~

### Combined `MultiConnector` (contract only, pending #178/#179)

The combined shape is strictly two children in this order: child 0
`MooncakeConnector`, child 1 `CDNA2MooncakeStoreConnector` with the same
namespace on P and D. The following is the #175 contract shape for P; D uses
top-level `kv_consumer`, child 0 `kv_consumer`, child 1 `kv_consumer` with the
same namespace and optional `save_decode_cache: true`. Do not deploy this
combined configuration as qualified until #178 (Nano) and #179 (Mini) evidence
is merged and this section is finalised.

~~~sh
export VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_NANO=1 VLLM_CDNA2_MOONCAKE=1
export MOONCAKE_CONFIG_PATH="$STORE_CONFIG" VLLM_PLUGINS=vllm_cdna2
export VLLM_HOST_IP="$PREFILL_HOST" VLLM_MOONCAKE_BOOTSTRAP_PORT="$P_BOOTSTRAP_PORT"
vllm serve /model --host "$PREFILL_HOST" --port "$P_API_PORT" \
  --config "$NANO_MOONCAKE_YAML" --served-model-name nano-4k \
  --enable-prompt-tokens-details \
  --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail",
    "engine_id": "prefill-1",
    "kv_connector_extra_config": {
      "connectors": [
        {
          "kv_connector": "MooncakeConnector",
          "kv_role": "kv_producer",
          "kv_connector_extra_config": {
            "mooncake_protocol": "rdma",
            "device_name": "mlx5_0",
            "num_workers": 10,
            "kv_lease_duration": 120
          }
        },
        {
          "kv_connector": "CDNA2MooncakeStoreConnector",
          "kv_role": "kv_both",
          "kv_connector_extra_config": {
            "namespace": "team-a-nano-pd-v1",
            "reuse_pd_transfer_engine": true,
            "verify_checksum": true
          }
        }
      ]
    }
  }' >"$LOG_DIR/prefill.log" 2>&1 &
~~~

`verify_checksum` is opt-in (default off); enabling it adds sidecar keys and
fail-closed load checks as described above. The top-level `kv_load_failure_policy`
is the validated policy; child policies and child `engine_id` are rejected.

### Proxy and readiness

Start the proxy on Node A loopback (or a restricted internal interface). It
waits for P `/health` and P bootstrap `/query`; clients get HTTP 503 until all
prefillers are ready. The upstream proxy has no `/health` route in the pinned
source: judge readiness from the log line `All prefiller instances are ready.`
and an API request no longer returning 503.

~~~sh
python "$UPSTREAM_PROXY" \
  --prefill "http://$PREFILL_HOST:$P_API_PORT" "$P_BOOTSTRAP_PORT" \
  --decode "http://$DECODE_HOST:$D_API_PORT" \
  --host 127.0.0.1 --port "$PROXY_PORT" \
  >"$LOG_DIR/proxy.log" 2>&1 &
~~~

### Start, readiness and clean stop pattern

Use process groups/PIDs and always stop in reverse order. No private paths
belong in tracked scripts:

~~~sh
# Readiness: P and D APIs plus P bootstrap
curl -fsS "http://$PREFILL_HOST:$P_API_PORT/health"
curl -fsS "http://$DECODE_HOST:$D_API_PORT/health"
curl -fsS "http://$PREFILL_HOST:$P_BOOTSTRAP_PORT/query"
grep -F "All prefiller instances are ready." "$LOG_DIR/proxy.log"

# Clean shutdown order: proxy -> workers -> owners -> master
kill -TERM "$PROXY_PID" "$DECODE_PID" "$PREFILL_PID"
wait "$PROXY_PID" "$DECODE_PID" "$PREFILL_PID" || true
kill -TERM "$OWNER_A_PID" "$OWNER_B_PID"
wait "$OWNER_A_PID" "$OWNER_B_PID" || true
kill -TERM "$MASTER_PID"
wait "$MASTER_PID" || true
~~~

Workers exited `0` cleanly in 0.2–6.8 s in qualified runs; owners stopped on
SIGTERM (`-15`) in about 25–26 s and the master exited `0` in about 1 s. Allow
owner termination to finish before escalating; verify no process remains and
host `MemAvailable` returns toward baseline. Stop the proxy before workers and
do not restart workers onto a master/owner pool you are tearing down.

## Metrics, health checks and observability

### Health and readiness checks

| Check | How | Expected / fail-closed |
|---|---|---|
| P API | `curl -fsS http://$PREFILL_HOST:$P_API_PORT/health` | HTTP 200; process alive. |
| D API | `curl -fsS http://$DECODE_HOST:$D_API_PORT/health` | HTTP 200; process alive. |
| P bootstrap | `curl -fsS http://$PREFILL_HOST:$P_BOOTSTRAP_PORT/query` | JSON map containing P's `engine_id`; unreachable/empty fails proxy readiness. |
| Proxy | watch `$LOG_DIR/proxy.log` for `All prefiller instances are ready.`; POST request must not return 503 once ready | Before readiness returns HTTP 503 quickly; no proxy `/health` endpoint exists in pinned source. |
| Store master | `curl -fsS http://$MASTER_HOST:$MASTER_METRICS_PORT/metrics`; `/get_segments_detail` | Capacity matches configured shares; two `OK` `rdma` segments for two-node pool. |
| Worker metrics | `curl -fsS http://$NODE_IP:$API_PORT/metrics` | Scrape baseline before request and delta after; exclude `_created` timestamp gauges from delta arithmetic. |
| HBM/host memory | `/proc/meminfo` `MemAvailable`; process `/proc/<pid>/status` `VmRSS`/`VmHWM`; `/sys/class/drm/card*/device/mem_info_vram_used` | Bounded `MemAvailable`; HBM peak below the 97% guard used in qualification (not a permission to exceed budget). |

### vLLM connector and Store Prometheus names

Use `/metrics` on each worker. Direct `MooncakeConnector` metrics observed on
P/D include `vllm:mooncake_bytes_transferred_sum` (and bucket/count),
`vllm:mooncake_num_descriptors_sum`, `vllm:mooncake_xfer_time_seconds_*`,
`vllm:mooncake_num_failed_transfers_total`,
`vllm:mooncake_num_failed_recvs_total` and
`vllm:mooncake_num_kv_expired_reqs_total`. In the #177 main transfer, P showed
`vllm:mooncake_bytes_transferred_sum` delta 35,844,096, count 1, descriptor sum
5, failed transfers 0, expired requests 0; D showed failed recvs 0. Treat
transfer time as diagnostic only.

Store and project contract metrics use stock names
`vllm:mooncake_store_operation_time_seconds`,
`vllm:mooncake_store_operation_total`,
`vllm:mooncake_store_operation_keys_total`,
`vllm:mooncake_store_operation_bytes_total` and
`vllm:mooncake_store_operation_failed_keys_total`, with operation labels
`lookup_exists`, `lookup_lease`, `save_exists`, `save_put`, `load_get` plus
project `contract_lookup` (`hit`/`miss`/`pending`/`error`) and
`contract_validation` (`ok`/`error`). Reductions include `_count`, `_avg_ms`,
`_p90_ms`, `_total_keys`, `_total_bytes`, `_failed_keys` and `_error_count`.
`MultiConnector` groups child stats by connector class name.

Store master and owner accounting: scrape the master admin/metrics endpoint for
`master_total_capacity_bytes`, `master_allocated_bytes`,
`master_mount_segment_requests_total`, `master_mount_segment_failures_total`,
unmount/remount counters and allocator usage; query `/get_segments_detail` to
confirm each owner segment is `OK`, `protocol=rdma` and reports the expected
capacity and transport endpoint. Owner processes are observed through their
per-node RSS/`VmHWM` and owner logs (RDMA device, `memcpy disabled`, segment
registration); Milestone 7 qualification used master segment accounting and
owner process/log observability, not a separate owner Prometheus endpoint. Add
per-node owner RSS and segment allocator usage to the evidence record.

### Cache-hit sources and proving no local prefill

Observe both external and local evidence; a local HBM hit is not cross-node
transfer evidence. Key metrics are:

- `vllm:external_prefix_cache_hits_total` and
  `vllm:external_prefix_cache_queries_total`;
- `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`
  (local hits; Mini 4K profile has local prefix caching disabled by
  configuration, so local hits/queries are zero by design);
- `vllm:prompt_tokens_by_source_total` with labels
  `external_kv_transfer`, `local_compute` and `local_cache_hit`;
- `vllm:prompt_tokens_cached_by_source_total` (for example `p2p`,
  `host`, `device`, `disk`), `vllm:prompt_tokens_cached_total` and the
  response's `cached_tokens` (enable `--enable-prompt-tokens-details`);
- Store `load_get` bytes/keys and `external_prefix_cache_hits` for Store
  offload; direct `mooncake_bytes_transferred_sum`/descriptors for P->D.

For a fresh-process no-local-prefill check, scrape baseline metrics before
the request and confirm zero Store GET/transfer/external hits, then after a
fresh request verify the delta: Nano #177 reported `external_kv_transfer=1407`,
`local_compute=1`, `local_cache_hit=0`, `cached_tokens=1407`, external queries
1408 and local hits 0 for a 1,408-token prompt; the single local token is the
pinned Mamba N-1 truncation semantics, not prompt recomputation. Milestone 7
Store runs similarly reported only `local_compute=1` and zero local hits for
Nano (1,408 cached tokens) and Mini 4K (256 cached tokens). Combine metric
deltas with fresh-process identity, response token/stop/log-probability parity
and Store descriptor placement on the producer node's segment.

### Memory, HBM and logs

Sample host `MemAvailable`, process-tree RSS (`VmHWM`/`VmRSS` from
`/proc`), and HBM per GPU from sysfs during every stage; record peak values.
Do not use post-stop VRAM samples as eviction evidence because driver
accounting decays asynchronously. Keep logs in private evidence outside Git
(`$LOG_DIR` placeholder); sanitise hostnames, node IPs, ephemeral ports,
prompts, tokens, request IDs, checkpoint paths and any credentials before
linking evidence. Retain hashes, tested commits, job identities (sanitised)
and failure reasons. The proxy, P/D, master and owner logs record the
authoritative RDMA lines: `Using specified RDMA devices: mlx5_0`,
`Device mlx5_0 port 1 is available`, `installTransport, type=rdma`,
`memcpy disabled` and `Received RDMA ready ACK`.

## Failure handling, recovery and rollback

### Startup order and shutdown order

1. Start Mooncake master (combined/Store modes only), then per-node host-DRAM
   owners; verify segments/capacity/readiness.
2. Start P worker, wait for `/health` 200 and bootstrap `/query`; start D
   worker, wait for `/health` 200 (or start proxy earlier and accept 503 until
   P/D are ready).
3. Start proxy on loopback/restricted address; wait for the ready log line.
4. Shut down in reverse: proxy, workers, owners, master. Reclaim host DRAM by
   stopping owners and master; verify processes/ports are gone.

### Recovery matrix

| Event | Qualified / documented behavior | Operator action and status |
|---|---|---|
| P unavailable with `fail` | #177: stopped P cleanly; already-ready proxy request failed bounded in 0.011 s with transport `IncompleteRead` and no tokens; D stayed healthy and recorded 1 failed recv; no hang/corrupt output. | Use `fail` when corrupt/impossible data must not be served; restart P (and proxy to refresh engine ID if changed), verify fresh state, check failed-transfer/recv metrics. |
| P unavailable with `recompute` | #177 direct D control with upstream decode params and dead P: failed remote pull then recomputed locally with exact parity; sources `external_kv_transfer=0`, `local_compute=1408`, failed recvs 1. | Explicitly choose `recompute` if local recomputation is acceptable; monitor recompute spikes and failed load keys. |
| P restart | #177 stopped P1, failed D, then fresh P2/D3/proxy2 recovered with exact transfer 35,844,096 bytes and parity. | Restart P; restart proxy if P engine ID changes; wait for `/health`, bootstrap `/query` and proxy ready line; verify fresh baseline metrics before traffic. |
| D restart | D is a fresh consumer process; #177 fresh D loaded direct KV with no local prefill and exact parity. | Restart D, verify `/health`, check fresh metrics and cached-token source; proxy will route new requests to it. |
| Proxy restart | Proxy has no state; readiness is P `/health` + bootstrap `/query`; clients get 503 until ready. | Restart proxy, confirm ready line, check bootstrap URL includes `http://`; no worker restart required if P/D are healthy. |
| Master loss/restart | M7 #123: master SIGKILL left worker health 200, request `cached_tokens=0`, `lookup_exists_failed_keys=5`, lookup error 1, exact recompute; restart showed 0 keys (non-HA metadata lost). | Restart master with same RPC/metrics ports; start/re-register owners; expect cold pool and miss/repopulate; under `fail` do not expect old data to survive master loss. |
| Owner loss/restart | M7 #123: owner SIGKILL → master 0 segments; fail policy returned HTTP 500/5 failed load keys, recompute policy returned `cached_tokens=0` exact parity; restart/repopulate worked after master/owner restart. Two-node peer loss is process-level SIGSTOP/SIGKILL injection over RDMA, not physical link/partition. | Check master segments and logs; restart owner with configured share; allow recompute/repopulate or route with fail policy; verify no corrupt output and clean processes. |
| Direct RDMA peer loss | M7 two-node #123 process-level owner loss showed RDMA `Failed to open segment`/`Failed to get ...`; `fail` returned HTTP 500 with 5 failed load keys; `recompute` returned exact parity with 5 failed load keys; SIGSTOP probe hung at bounded 25 s limit. | Treat as infeasible/miss according to policy; do not claim physical link-down/network-partition resilience. Full #180 matrix pending. |
| Stale prefix/namespace | M7 #123: old namespace, old-build namespace and wrong-hash keys (15 stale keys) did not cross-hit; active namespace loaded exact 35,844,096 bytes; stale payloads unchanged. | Use a new namespace or a new build/pool; never edit `cache_prefix` to point at old keys; inspect effective namespace and fingerprint; full combined stale-prefix isolation pending #180. |
| Corrupted payload | M7 #123 with `verify_checksum=true`: recompute policy loaded 0 cached tokens, 1 failed key, exact parity, removed/zeroed corrupt payload and repopulated; fail policy returned HTTP 500 and 1 failed key, stayed healthy, served no corrupt tokens. | Enable `verify_checksum` if silent corruption is unacceptable; inspect `Integrity mismatch ... rejecting loaded payload`; clear/repopulate key by restarting/recomputing under chosen policy. Default remains off. |
| Full/evicted pool | M7 #123: partial PUT failures under capacity pressure (1 failed key; no capacity violation), full segment rejected 2/4 keys (`codes={-200}`) and request missed/recomputed exact; evicted/missing keys are misses and recompute exact. | Resize per node budget/procedure; monitor allocator capacity/used and partial failures; do not serve corrupt output. Combined capacity/eviction pending #178/#180. |
| Circuit breaker/timeout | Contract (#175 source review): Store lookup timeout `lookup_timeout_s` default 1.0 s; 3 consecutive failures, 30 s cooldown, probe window = lookup_timeout_s; timeout/error returns miss. Connect timeout 30 s, abort timeout 480 s. | Check master/Store reachability and error metrics; wait cooldown without overriding fixed thresholds; full device breaker/timeout matrix pending #180. |

### Rollback paths

| Rollback target | Steps | Qualification status |
|---|---|---|
| Non-disaggregated reference | Stop proxy, P/D workers, owners and master; unset `VLLM_CDNA2_MOONCAKE`; remove `MOONCAKE_CONFIG_PATH` and `kv_transfer_config`; run the unchanged reference profile (Nano `configs/nano-4k.yaml` with prefix caching off; Mini official profile with official DSpark). Re-run sealed/reference checks and confirm `cached_tokens=0` cold requests. | Nano direct P/D rollback exercised in #177 with exact parity and 5×8/5×64 checks; M7 #120–#123 rollback exercised; Mini Store rollback exercised #122. |
| P/D-only (from combined) | Stop combined workers; remove the Store child and `MOONCAKE_CONFIG_PATH`; keep direct `MooncakeConnector` P/D roles and same model/profile; no Store master/owners required; restart proxy with same P/D endpoints. | #177 direct Nano P/D qualified; combined-to-P/D-only rollback **pending #178/#179** (CPU contract only today). |
| Offload-only (from combined) | Stop proxy and P/D split; run `CDNA2MooncakeStoreConnector` Store-only mode on the desired worker(s) with same namespace and Store pool; keep `MOONCAKE_CONFIG_PATH`; no direct P/D connector/proxy. | M7 Store-only Nano/Mini #120–#122 qualified; combined-to-offload-only rollback **pending #178/#179**. |
| Previous image | Stop all processes and retag/replace the image with the previous #117 rollback image (`vllm-cdna2:0.2.0` or saved SIF/rebuild from recorded baseline); keep new image separately until rollback is complete. | Packaging rollback recorded in #117; stop Store/owners to reclaim host DRAM. |

Cleanup after any rollback: stop master/owners/workers/proxy in order, verify
no processes remain, remove node-local scratch/sandboxes and temporary images
after retaining hashes/logs, and confirm host `MemAvailable` returns toward
baseline. Docs-only rollback of this guide is a revert with no runtime impact.

## Operator checklist and troubleshooting

### Preflight checklist

- [ ] Two exclusive MI210 nodes allocated from the MI210 partition, one GPU
  per node, no other user's job; verify `/dev/kfd`, render nodes and `/dev/dri`
  inside the container; never use the login host for GPU tests.
- [ ] Image/base digest, project wheel, Mooncake lock/wheel and checkpoint
  revisions/hashes match the tested record below; run the in-image Mooncake
  smoke and project smoke.
- [ ] RDMA preflight passes on both nodes (`ibv_devices`, `ibstat mlx5_0`,
  `rdma link show`, `/dev/infiniband`, active InfiniBand link); `ulimit -l`
  is set appropriately; no TCP fallback is being counted.
- [ ] Memory entitlement recorded from `/proc/meminfo`/finite cgroup, Slurm
  `mem`/`RealMemory` mismatch recorded, reserves explicit, node shares
  aligned to 16 MiB, never 80% per rank; combined pool segments verified
  against configured shares.
- [ ] All opt-in flags/env explicit, valid namespace, `sha256_cbor`,
  `MOONCAKE_CONFIG_PATH` readable JSON (if Store), backend modules importable,
  P/D profile and Mini DSpark configuration match, roles/child order valid.
- [ ] Registry probe resolves project `CDNA2MooncakeConnector` and
  `CDNA2MultiConnector`; proxy uses `http://` bootstrap URL; P/D health and
  bootstrap `/query` pass; proxy ready line seen.
- [ ] Baseline worker metrics recorded; Store readiness probe passed; rollback
  target and reference profile ready; logs path outside Git and sanitised.

### Troubleshooting table

| Symptom | Exact checks / commands | Expected result and fail-closed action |
|---|---|---|
| Node/GPU queue or wrong device | `squeue -u "$USER"`, `scontrol show job "$SLURM_JOB_ID"`, `scontrol show node "$SLURMD_NODENAME"`; inside allocation check `/dev/kfd`, `/dev/dri`, `python -c 'import torch; from vllm_cdna2.plugin import capability; print(capability(torch))'`. | Only MI210 partition/nodes, one visible supported MI210 per worker; stop on missing/wrong partition, permissions, or render-node mismatch. Never clear scheduler masks. |
| RDMA/IB device or port missing/down | `ibv_devices`; `ibstat mlx5_0`; `rdma link show`; `cat /sys/class/infiniband/mlx5_0/ports/1/state`; `cat /sys/class/infiniband/mlx5_0/ports/1/link_layer`; `ls -l /dev/infiniband`; `dmesg`/logs; check `Using specified RDMA devices: mlx5_0`, `Device mlx5_0 port 1 is available`, `installTransport, type=rdma`, `memcpy disabled`, `Received RDMA ready ACK`. | `mlx5_0` port 1 ACTIVE/LinkUp, InfiniBand 200 Gb/s 4X HDR, `/dev/infiniband` uverbs/umad/rdma_cm/issm available; fail closed on device absence, nodev bind mount, TCP fallback or missing RDMA init. |
| Memory budget mismatch / OOM risk | Compare `MemTotal`, `/sys/fs/cgroup/memory.max` or v1 limit, Slurm `RealMemory`/`mem`; recompute formula; check master `/get_segments_detail` capacities and `/metrics` `master_total_capacity_bytes`, `master_allocated_bytes`; sample `MemAvailable`, process RSS and sysfs `mem_info_vram_used`. | Use observed entitlement minus explicit reserves; aligned shares equal master segments; pool + buffers + reserves within 80% budget; stop and resize on mismatch or falling `MemAvailable`; Slurm `mem=1M`/`RealMemory=1` are unusable. |
| Connector admission failure | Read worker log first `MooncakeContractError`/`RuntimeError`; check env flags, `MOONCAKE_CONFIG_PATH` JSON readability, `mooncake.store`/`mooncake.engine` imports, namespace format, `sha256_cbor`, role/child order, top-level/child keys, `kv_connector_module_path`, Mini profile/DSpark/same-drafter match, registry probe. | Admission succeeds before stock connector construction with project wrapper resolved; any mismatch fails closed with no fallback or silent recompute; fix config/profile or roll back flags. |
| Proxy bootstrap URL / readiness failure | Check proxy log for P `/health`, bootstrap `/query`, `All prefiller instances are ready.`; `curl -fsS http://$PREFILL_HOST:$P_BOOTSTRAP_PORT/query`; inspect D log `remote_bootstrap_addr`; verify `VLLM_MOONCAKE_BOOTSTRAP_PORT`/`bootstrap_server_address` and proxy `--prefill URL PORT`; check P/D `/health` and network reachability. | Bootstrap URL is `http://host:port` (IPv6 bracketed), MooncakeConnector appends `/query`; proxy returns 503 until all prefilling DPs are discovered; unreachable/malformed/scheme-less/HTTPS/auth URLs fail closed. |
| Proxy/worker timeout, 503 or 503 after ready | Check proxy ready state; `VLLM_MOONCAKE_CONNECTOR_TIMEOUT`, `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`, `kv_lease_duration`; worker/D logs `Failed to connect to bootstrap`, `IncompleteRead`, failed transfers/recvs; check P alive and bootstrap reachable; verify no client-side retry storm. | Pre-ready 503 is expected; after ready, fail policy gives bounded failure (HTTP 500/transport error), not hang/corrupt tokens; `recompute` gives exact local recompute; restart proxy if P engine ID changed; escalating repeated failures to #180 matrix is pending. |
| Circuit breaker open / Store lookup errors | Scrape `vllm:mooncake_store_operation_*` `_error_count`/failed keys, `contract_lookup{...="error"}`, worker logs, master `/metrics`, `/get_segments_detail`, Store readiness probe, `lookup_timeout_s`. | Fixed 3 consecutive failures / 30 s cooldown / probe window; timeout/error returns miss; do not try to override fixed breaker thresholds; restore master/owner/RDMA and wait cooldown; combined device breaker behavior pending #180. |
| Stale pool data / wrong prefix layout | Inspect effective namespace in logs: `cdna2.<family>.v1.<fingerprint[:32]>.<namespace>`; check model, build/site hash, TP, depth/profile, block/hash algo, Mini layout/DSpark; compare Store keys/descriptors and request hashes; check `verify_checksum` sidecars. | Old namespace/old-build/wrong-hash keys must not cross-hit; never force an override `cache_prefix`; use a fresh namespace or stop master/owners to clear the in-memory pool, then repopulate; admission/hash mismatch fails closed. |
| Corrupted payload or checksum failure | Check `verify_checksum` config, sidecar `cdna2.integrity.v1.sha256.<sha256(kv_key)>`, log `Integrity mismatch ... rejecting loaded payload`, failed load keys, response status/tokens. | With guard on: zero destination, remove corrupt key/sidecar, apply `fail` (HTTP 500/no corrupt tokens) or `recompute` (exact repopulation); default off gives stock raw-byte behavior. |
| Full/evicted pool or partial PUTs | Check master segment capacity/used, `save_put` bytes/keys/failed keys/partial failure, `cached_tokens`, `contract_lookup` misses, allocator bounds. | No corrupt output; partial failures/misses expected at capacity; recompute repopulates; resize using the node budget procedure, never exceed entitlement/reserves. |
| Process shutdown hangs or memory not reclaimed | Check `kill -TERM` exit codes, `ps`/`/proc` for workers/proxy/owners/master, `MemAvailable`, ports still listening, logs. | Proxy/workers exit cleanly quickly, owners may take ~25 s on SIGTERM, master exits 0; verify all gone and host memory recovered before restarting; remove private scratch/sandboxes after retaining hashes. |

## Sanitised evidence records

### Qualified evidence index

No private paths, hostnames, node IPs, ephemeral ports, prompts, tokens or
credentials are recorded here; keep raw logs and private identities outside
Git and link sanitised dated reports.

| Field | Qualified record |
|---|---|
| Hardware | Two exclusive MI210 nodes (one 64 GiB GPU each; 68,702,699,520 bytes VRAM per node); InfiniBand `mlx5_0` port 1, `4: ACTIVE`, `5: LinkUp`, `200 Gb/sec (4X HDR)`, SM fabric present, `/dev/infiniband` uverbs/umad/rdma_cm/issm. Node A `MemTotal` 540,612,485,120 bytes (503.48 GiB); Node B 269,898,194,944 bytes (251.36 GiB); Slurm `mem=1M`/`RealMemory=1` unusable, cgroup v1 limit unset. |
| Nodes / allocation | Two exclusive MI210 nodes, one GPU per node, one rank per node (TP1/PP1); #177 used two-node MI210 allocation with no `--mem`; private hostnames omitted. |
| Base image / runtime | `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`; vLLM `0.35.0+rocm101` at pinned upstream `4cc0dd4cb95e7cbe783e2532778520cfda95b914`; PyTorch `2.13.0+rocm10.1.0`; Python `3.14.10`; glibc `2.35`; ROCm `10.1`; HIP runtime `71626402`; `vllm-cdna2` `0.2.0`. |
| Built artifacts | #177: SIF SHA-256 `197153c9b16f85a7bcc862338ec4e3cf75d07d15375bf1de4bf372305ed86b52`; kit manifest `3e81628bbf7dbc9a1115ad919f03f3da401a3e3474b7c3510daa79beeb498f57`; kit wheel `bc8b155c92e88ea99deb6043167c5fc6766f324a47d501a0576656678cc86a57`; tested source `7052c9949b53e3695dfefe65a5f6108d302dde6e`; merge `2fee4134e9a518804e05c4445b3f74ed11b3394d` (PR #205). M7 #121/#122/#123 artifacts and checks are indexed in the [Milestone 7 audit](../research/2026-12-28-mooncake-milestone-7-audit.md). |
| Mooncake wheel / lock | `mooncake-transfer-engine-rocm` `0.3.14`; locked wheel SHA-256 `090eca35ae244000f45dcd064c1790c24cc67b95bbc21c25024be6199c6fd0fc`; lock SHA-256 `a817622e4d859abb70d60a1c71ae443ee72e97da08655c9eba630a61ed8acb59`; in-image Store/Transfer Engine/`mooncake_master`/HIP smoke passed (engine.so `26fd9781…`, Store extension `1c65b648…`, `mooncake_master` `00f47f40…`). |
| Checkpoints | Nano `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`, config SHA-256 `22a2a0baf3b99b9c8b0ef4f7f1e60e59a252b39f43e404a2883cc43eb745a3ba`. Mini `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, config SHA-256 `a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`, draft `mtp.safetensors` SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`. |
| Settings | Nano target-only depth 0, `configs/nano-4k.yaml`, BF16, TP1/PP1, eager, max model len 4,096, 512 batched tokens, 2 slots; Mooncake opt-in adds prefix caching + `sha256_cbor`; #177 proxy/RDMA `mlx5_0`, `num_workers=10`, explicit engine IDs, `fail` main and `recompute` control, no Store master/owners. M7 Store: standalone master + one host-DRAM owner per node, `protocol=rdma`, `metadata_server=P2PHANDSHAKE`, `enable_offload=false`, `verify_checksum=true` for #123 lifecycle, explicit namespaces. Mini #122: official 4K greedy DSpark (depth 7), BF16 target/draft KV, publisher NVFP4/MXFP8 precision preserved; 256K probabilistic out of scope. |
| Coverage and limits | Qualified: Nano direct P/D through proxy (#177) and Nano/Mini Store-only offload and Nano Store lifecycle (#120–#123). Pending: combined P/D+Store (#178 Nano, #179 Mini), full failure/capacity/recovery (#180), numerical acceptance (#181), performance comparison (#182), final audit (#184). No GPU-direct/EGM, SSD/NVMe, Flash, MI250 production, TCP qualification or performance claim. |
| Tested commits / merges | #175 `f84a158ba4fc0ce97f6cee2249bc79d0885b25e5` (PR #202); #176 `73d76374121261231e092bcbf7569d5b03010cf5` (PR #204); #177 tested `7052c9949b53e3695dfefe65a5f6108d302dde6e`, merged `2fee4134e9a518804e05c4445b3f74ed11b3394d` (PR #205). M7 merge/tested identities: [#117](../research/2026-12-28-mooncake-runtime-image.md), [#120](../research/2026-12-28-nano-mooncake-single-node-mi210.md), [#121](../research/2026-12-28-nano-mooncake-cross-node-mi210.md), [#122](../research/2026-12-28-mini-mooncake-mi210.md), [#123](../research/2026-12-28-nano-mooncake-lifecycle-mi210.md), [#124 audit](../research/2026-12-28-mooncake-milestone-7-audit.md). |
| Dated reports | [Mooncake runtime image](../research/2026-12-28-mooncake-runtime-image.md); [single-node Nano](../research/2026-12-28-nano-mooncake-single-node-mi210.md); [cross-node Nano pool](../research/2026-12-28-nano-mooncake-cross-node-mi210.md); [Mini qualification](../research/2026-12-28-mini-mooncake-mi210.md); [Nano lifecycle](../research/2026-12-28-nano-mooncake-lifecycle-mi210.md); [Milestone 7 audit](../research/2026-12-28-mooncake-milestone-7-audit.md); [Nano cross-node P/D #177](../research/2026-12-30-nano-mooncake-pd-mi210.md). Contract: [Mooncake offload contract](mooncake-offload-contract.md). |
| Pending records | Add a dated report and sanitised evidence record for #178 (Nano combined P/D+Store, both paths bytes/keys/descriptors, fresh/restarted D reuse, P/D-only and offload-only rollback), #179 (Mini combined with official DSpark, hybrid/draft state, long-prompt/null-block and teacher checks), #180 (full failure/capacity/recovery matrix and breaker/full-pool results), #181 (ADR 0002/#105 quality gate), #182 (protocol comparison), #184 (final audit). Mark them **Pending** until merged and independently reviewed. |

### Evidence record template for operators

Copy this template into private evidence notes or a sanitised dated report;
replace placeholders and remove all private/PII values before committing:

| Item | Record |
|---|---|
| Date / operator (GitHub handle only) | `<YYYY-MM-DD>` / `<handle>` |
| Tested commit / image digest / wheel and lock hashes | `<commit>`, `<image sha256>`, `<wheel/lock sha256>` |
| Hardware / nodes | `<mi210 count/VRAM>`, `<IB device/port/state/rate>`, `<node A/B MemTotal and cgroup/entitlement>` |
| Slurm allocation / job identity | `<sanitised job id/name, partition, nodes, GPUs, time>`; Slurm memory fields recorded and marked unusable if applicable |
| Checkpoint revision / hashes | `<model revision, config/weight hashes>` |
| Configuration | `<profile, precision/decoder, TP/PP, max len, namespace, hash algo, connector/mode, RDMA device/protocol, flags, failure policy, checksum/timeout/lease settings>` |
| Memory budget | `<entitlement, reserves, rank count, aligned per-rank share, node contribution, pool total, observed MemAvailable/HBM peak>` |
| Coverage / results | `<fresh vs restarted D, external vs local hits, cached tokens, bytes/keys/descriptors, parity/reference checks, failure/rollback results>` |
| Limits / pending items | `<unqualified profiles/transport/failure cases; pending issues>` |
| Evidence hashes / log reference | `<sanitised log hashes or tickets; no private paths, hostnames, IPs, prompts or credentials>` |

## Pending finalisation checklist

Update this guide and remove the corresponding **Pending** labels only after
the qualified evidence is merged:

- [ ] **#178:** Nano combined P/D+Store in one run with `MultiConnector`;
      both direct and Store byte/key/descriptor evidence, fresh/restarted
      decode reuse without local prefill, bounded memory, clean shutdown, and
      rollback to P/D-only, offload-only and non-disaggregated reference.
- [ ] **#179:** Mini combined P/D+Store with official DSpark, hybrid
      conv/attention and draft history; same-profile/DSpark handshake,
      long-prompt/null-block byte accounting, reference/teacher checks,
      unsupported Mini profile limits (including 256K probabilistic).
- [ ] **#180:** full failure/capacity/recovery matrix: Store outage, lost
      RDMA injection method, P/D restart-in-place, full/evicted pool, bounded
      timeouts and circuit-breaker behavior, `recompute`/`fail`, stale-prefix
      isolation, memory cleanup, failed non-results retained.
- [ ] **#181:** ADR 0002/#105 numerical acceptance for disaggregated and
      combined workloads; pin fixtures/limits and record pass/fail.
- [ ] **#182:** baseline protocol comparison (non-disaggregated+offload,
      disaggregated-without-offload, non-disaggregated reference); report
      TTFT/rates/bytes/memory/medians/spread only after quality gates.
- [ ] **#184:** final dated evidence/claim-boundary audit and links.
- [ ] Reconcile the combined-mode examples, recovery matrix and evidence
      index with the merged reports; update PR/issue text and move the PR out
      of draft only when all qualified evidence above is present.

## Related guides and reports

- [Mooncake KV offload contract](mooncake-offload-contract.md)
- [Deployment on gfx90a](deployment.md)
- [HPC quick start on one AMD Instinct MI210](hpc-quickstart.md)
- [Mistral 5 Nano model page](../models/mistral5-nano.md)
- [Inkling 2 Mini model page](../models/inkling2-mini.md)
- [Nano cross-node P/D MI210 report](../research/2026-12-30-nano-mooncake-pd-mi210.md)
- [Milestone 7 evidence audit](../research/2026-12-28-mooncake-milestone-7-audit.md)
