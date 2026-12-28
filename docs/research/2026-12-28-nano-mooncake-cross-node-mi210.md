# Nano cross-node Mooncake host-DRAM pool over InfiniBand on two MI210 nodes · 28 December 2026

**Qualified on two MI210 nodes.** Issue [#121](https://github.com/n1024829/vllm-mi250/issues/121) · Milestone 7. Two MI210 nodes each contributed a configured share of their observed host DRAM to one Mooncake Store pool over InfiniBand RDMA (`mlx5_0`, protocol `rdma`). A fresh worker on node B loaded a 1,408-token Nano KV prefix written by node A with no local prefill, and the reverse direction (B→A) worked the same way. In both directions the producer recorded **35,844,096 successful PUT bytes** across five contract keys with zero failed keys, an independent requester on the opposite node fetched all **35,844,096 bytes**, master replica descriptors placed every key on the producer node's segment, and the fresh consumer recorded **35,844,096 successful GET bytes**, **1,408 cached tokens**, **1,408 external prefix-cache hits** and **zero local prefix-cache hits** (`external_kv_transfer=1408`, `local_compute=1`, `local_cache_hit=0`). The aggregate pool capacity was **575,374,622,720 bytes (535.86 GiB)**: 395,975,852,032 bytes (368.78 GiB) from node A plus 179,398,770,688 bytes (167.08 GiB) from node B. Outputs matched exactly (0.0 nat maximum log-probability difference) against producer continuations and the flag-off cold rollback reference; all applicable 5×8 and 5×64 reference checks passed. All workers, owners and master shut down cleanly, host memory and HBM stayed bounded, and the flag-off rollback path passed.

Mooncake remains opt-in and off by default. Nano remains experimental. This qualifies the Nano two-node host-DRAM pool over InfiniBand only; there is no Mini, lifecycle/failure-matrix, GPU-direct, Flash, MI250 or performance claim.

## Baseline, source and artifacts

- Base and tested source commit: `origin/main` at `ee1afb52f975b4973bc1d15a147e428a8053dca9` (clean tree on `dev/mooncake-nano-cross-node`; this report is a documentation-only commit after the tested source). No runtime or connector code changes were required for cross-node operation; the existing opt-in connector worked with a shared standalone Mooncake Store master and per-node host-DRAM owner segments.
- Checkpoint: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`; sidecar `config.json` SHA-256 `22a2a0baf3b99b9c8b0ef4f7f1e60e59a252b39f43e404a2883cc43eb745a3ba`; sealed plan `3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d`. The qualification job verified the kit manifest, all kit files and all seven sealed plan files (63,329,284,335 bytes) before use.
- Fresh Apptainer SIF built from a clean export of the tested commit: `vllm-cdna2-0.2.0-m7-121-ee1afb5.sif`, SHA-256 `afb4663329c689ef7c517c2b9f806f7d12adceca7525f32bc0fe5c5c9a86218f`; build log SHA-256 `63272dbd86df623c22e88208bbd3ee10fbce3b78c220f3d69f54214bdfd0e11f` (recipe wheel SHA-256 `ce5f9c2bf136c9c8642f1a854900445e4354209dca6d155267e6867b1f278d70`). The SIF hash was verified on both nodes before every job and the image was removed after qualification; the build log is retained.
- Fresh kit: manifest SHA-256 `bdbbfa1772f8713167db59dffe46aecac1910388ac168324b7d670943a6b7bbd`; separately built wheel `vllm_cdna2-0.2.0-py3-none-any.whl` SHA-256 `5656026d0d41d43ca4da34ab41bc66c403e7b0667f64aeaa8ea6034e25a9feb9`; wheel-build log SHA-256 `2b42747484eb0780a99f483f72e4cf80e39009e2c173dbde9b3b7c59694b68ef`; kit-prepare log SHA-256 `55a0780774ae9e8e385f78286f14c28dca93d9309564a4484c4d2285c82329ba`. Wheel contents match all 266 source files of the tested commit.
- Runtime: base image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`; vLLM `0.35.0+rocm101`; PyTorch `2.13.0+rocm10.1.0`; Python `3.14.10`; glibc `2.35`; ROCm `10.1`; `vllm-cdna2` `0.2.0`; installed `site_hash` `695b8400bfcd39092669775cf213434ca5b884734c4d27da7c8f283cfe101015`.
- Mooncake: `mooncake-transfer-engine-rocm` `0.3.14`, locked wheel SHA-256 `090eca35ae244000f45dcd064c1790c24cc67b95bbc21c25024be6199c6fd0fc`; in-image Store/Transfer Engine/`mooncake_master`/HIP smoke and build-time checks passed (installed `engine.so` `26fd9781…`, Store extension `1c65b648…`, `mooncake_master` `00f47f40…` as in #117).
- Checks on the tested tree/SIF (`checks-ee1afb5/`): CPU `1328 passed`, draft CPU `643 passed`, runtime CPU `430 passed`; Ruff check/format, hygiene, whitespace, MI210 records verify, kit `run_4k check`, in-image Mooncake/project smoke, pinned vLLM 0.35 compatibility (`--registry --metadata`), wheel contents (266 source files), wheel/sdist `check_wheel.py`, and bare-venv `check_imports.py` + CLI help/doctor all passed. The CPU tier shadowed the installed Mooncake wheel as absent for its fail-closed backend test (`cpu-stub`), matching #120.

## Early RDMA/IB hardware and Store gate

Job `12579` (`m7-121-ibhost2`, two exclusive MI210 nodes, exit `0:0`) probed both hosts before any qualification. Job `12584` (`m7-121-probe3`, two nodes, exit `0:0`, 4m05s) then verified that `mooncake_master` and standalone Store owners actually use RDMA across the fabric.

| Property | Node A | Node B |
|---|---|---|
| RDMA device / port | `mlx5_0` port 1 | `mlx5_0` port 1 |
| Port state / physical | `4: ACTIVE` / `5: LinkUp` | `4: ACTIVE` / `5: LinkUp` |
| Link layer / rate | `InfiniBand` / `200 Gb/sec (4X HDR)` | `InfiniBand` / `200 Gb/sec (4X HDR)` |
| LID / SM LID | `39` / `2` | `38` / `2` |
| Firmware / GUID | `20.32.2004` / `b8599f0300f58a72` | `20.35.1012` / `b8cef60300638b5e` |
| `/dev/infiniband` | `uverbs0`, `umad0`, `rdma_cm`, `issm0` | `uverbs0`, `umad0`, `rdma_cm`, `issm0` |
| `ulimit -l` | unlimited | unlimited |

Raw per-node probe files are retained; `ibv_devices`, `ibstat` and `rdma link show` all report the same active InfiniBand fabric and subnet manager LID. `iblinkinfo` and `sminfo` could not open a UMAD port without a device selector; port state, LID/SM LID and GID are recorded from sysfs/`ibstat`/`rdma link show`, and successful cross-node RDMA Store transfers below confirm fabric connectivity. The acceptance gate was the actual two-node Store probe, not a TCP diagnostic.

In job `12584`, a `mooncake_master` ran on node A and two standalone `mooncake_client` owners (one per node, `-host=<node address>`, `protocol=rdma`, `device_names=mlx5_0`) registered two 512 MiB host-DRAM segments in one pool (aggregate 1,073,741,824 bytes). Each node's owner had a 128 MiB local buffer; requester probes used `global_segment_size=0`. Both directions passed with 1 MiB payloads and exact SHA-256 matches on independent requester processes:

- A→B: requester on A PUT 1,048,576 bytes into node A's segment; requester on B GET the same bytes (hash match, 1,048,576 bytes); `/query_key` reported the node A segment's transport endpoint.
- B→A: requester on B PUT 1,048,576 bytes into node B's segment; requester on A GET the same bytes (hash match, 1,048,576 bytes); `/query_key` reported the node B segment's transport endpoint.

Both owner logs show `Using specified RDMA devices: mlx5_0`, the RDMA device/LID (`39` on A, `38` on B), `MC_STORE_MEMCPY ... memcpy disabled`, and `Received RDMA ready ACK` from the peer; owners stopped without force-kill (SIGTERM `-15`, alive false) and the master exited `0`.

## Configuration, pool layout and memory budget

The master ran on node A (`mooncake_master`, admin/metrics port enabled, `default_kv_lease_ttl=3600000`, metric reporting disabled). Each node ran one standalone Store owner:

- `mooncake_client -host=<node address> -master_server_address=<node A master> -metadata_server=P2PHANDSHAKE -protocol=rdma -device_names=mlx5_0 -global_segment_size=<node share>B -local_buffer_size=1073741824B`
- Node A contributed **395,975,852,032 bytes** (368.78 GiB); node B contributed **179,398,770,688 bytes** (167.08 GiB).
- Both worker requester configs used `mode=standalone-store`, `metadata_server=P2PHANDSHAKE`, `protocol=rdma`, `device_name=mlx5_0`, `global_segment_size=0`, `local_buffer_size=2GB`, `enable_offload=false`, pointed at the node A master, and set `VLLM_HOST_IP` to the node's address so P2P RDMA handshakes use a reachable interface. Producer workers additionally set `MOONCAKE_PREFERRED_SEGMENT` to their own node's registered segment name so each prefix was stored on the producer node's DRAM; consumers used no preferred segment and read remotely.

Each node budget defaults to 80% of the actual observed runtime host-DRAM entitlement minus explicit reserves, divided by the number of ranks on that node (TP1 → one rank per node; 80% is **not** applied per rank):

`entitlement = min(/proc/meminfo MemTotal, finite cgroup limit)`; `node_budget = floor(0.80 × entitlement) − reserves`; `per_rank_share = floor(node_budget / ranks_per_node / 16 MiB) × 16 MiB`; `node_contribution = per_rank_share × ranks_per_node`.

Slurm reported the known broken `mem=1M`/`RealMemory=1` fields on these nodes; cgroup v1 `memory.limit_in_bytes` was unset (`9223372036854771712`), so `/proc/meminfo MemTotal` supplied the observed entitlement. Reserves were 16 GiB OS/kernel/agent + 12 GiB vLLM worker per rank + 1 GiB owner local buffer + 2 GiB requester local buffer per rank + 3 GiB allocator/overhead per rank = **34 GiB (36,507,222,016 bytes)** on each node.

| Budget item | Node A | Node B |
|---|---:|---:|
| Observed `MemTotal` entitlement (bytes) | 540,612,485,120 (503.49 GiB) | 269,898,194,944 (251.36 GiB) |
| 80% gross budget (bytes) | 432,489,988,096 (402.79 GiB) | 215,918,555,955 (201.09 GiB) |
| Reserves (bytes) | 36,507,222,016 (34.00 GiB) | 36,507,222,016 (34.00 GiB) |
| Node budget after reserves (bytes) | 395,982,766,080 (368.79 GiB) | 179,411,333,939 (167.09 GiB) |
| Ranks per node | 1 | 1 |
| Per-rank share aligned to 16 MiB (bytes) | 395,975,852,032 (368.781 GiB) | 179,398,770,688 (167.078 GiB) |
| Node contribution to pool (bytes) | 395,975,852,032 | 179,398,770,688 |
| **Aggregate pooled capacity (bytes)** | **575,374,622,720 (535.86 GiB)** | |

The master's `/get_segments_detail` reported exactly two `OK` segments with `protocol=rdma`: capacities 395,975,852,032 and 179,398,770,688 bytes, matching the configured shares byte-for-byte; allocator capacities also matched exactly. `/metrics` reported `master_total_capacity_bytes 575374622720`. At the end of both directions, each segment had `allocator_used_bytes=36892672` (35,844,096 KV bytes for its directional prefix plus the 1,048,576-byte cross-node probe key), aggregate used 73,785,344 bytes.

## Direction A→B and B→A qualification

The two directions used distinct 1,408-token prompts built from the public fixture tokens, so neither producer could hit the other direction's keys: P0 (`prompt_sha256 047373ac…`, block hash `394edaa1…`) for A→B and P1 (`prompt_sha256 fc1c77db…`, block hash `996f33f2…`) for B→A, under the same effective contract namespace `cdna2.nano.v1.841921c9a08437562f059fc0390bf0da.m7-121-ee1afb5-1`. All Nano Mooncake connector settings remained the opt-in profile from #120 (`enable-prefix-caching: true`, `prefix-caching-hash-algo: sha256_cbor`, `VLLM_CDNA2_MOONCAKE=1`, `CDNA2MooncakeStoreConnector`, `kv_role=kv_both`, `kv_load_failure_policy=fail`); the serving YAML profile itself was unchanged.

Each direction ran a producer worker, stopped it cleanly, ran an independent Store query requester on the opposite node, then started a fresh consumer worker process on that opposite node. Metrics were scraped before the consumer request and after.

| Check | A→B | B→A |
|---|---|---|
| Producer node / consumer node | A / B | B / A |
| Producer `cached_tokens` / generated tokens | 0 / 17 (finish `length`) | 0 / 17 (finish `length`) |
| Producer `save_put` (keys / bytes / failed) | 5 / 35,844,096 / 0 | 5 / 35,844,096 / 0 |
| Producer ref 5×8 checks | all pass (max gap 0.057492 nats) | all pass (max gap 0.057492 nats) |
| Independent Store query on consumer node | 5 keys, exact sizes, fetched 35,844,096 bytes | 5 keys, exact sizes, fetched 35,844,096 bytes |
| Master descriptors for all 5 keys | all on node A segment endpoint | all on node B segment endpoint |
| Fresh consumer metrics before request | GET 0, external hits 0, local hits 0 | GET 0, external hits 0, local hits 0 |
| Consumer `cached_tokens` / generated tokens | 1408 / 16 (finish `length`) | 1408 / 16 (finish `length`) |
| Consumer `load_get` (keys / bytes / failed) | 5 / 35,844,096 / 0 | 5 / 35,844,096 / 0 |
| Consumer external hits (before → after) | 0 → 1408 (queries 1409) | 0 → 1408 (queries 1409) |
| Consumer local prefix hits / queries after | 0 / 1409 | 0 / 1409 |
| Consumer prompt-token sources | external_kv_transfer 1408, local_compute 1, local_cache_hit 0 | external_kv_transfer 1408, local_compute 1, local_cache_hit 0 |
| Consumer reference checks 5×8 and 5×64 | all pass; max gaps 0.057492 / 0.000284 nats | all pass; max gaps 0.057492 / 0.000284 nats |
| Consumer output tokens vs producer continuation | exact (= producer `A[1:]`) | exact (= producer `B[1:]`) |
| Max abs log-prob delta vs producer / rollback R | 0.0 / 0.0 nats | 0.0 / 0.0 nats |

The local-HBM-only explanation is excluded explicitly: each consumer was a fresh process started after the producer exited, with zero Store GET bytes and zero local/external hits before its request; it reported only one locally computed token (`local_compute=1`) out of 1,409 prompt tokens, 1,408 externally transferred prompt tokens, zero local cache hits, and five Store GET keys totalling 35,844,096 bytes; all five keys' master replica descriptors resolved to the producer node's segment transport endpoint, and an independent requester on the consumer node fetched the same 35,844,096 bytes from that segment before the consumer worker started. The consumer therefore did not load the prefix from local HBM or local prefill. No TCP diagnostic was run or counted in qualification; every Store/worker config used `protocol=rdma`, `device_name=mlx5_0`, and the owner/worker logs record RDMA device initialization, `memcpy disabled` and RDMA ready ACKs on both nodes. (Mooncake's `/query_key` descriptor JSON reports a default `protocol_` field of `tcp`; the authoritative segment records report `protocol=rdma`, and the actual transfers used RDMA as recorded in the owner/worker logs and RDMA ready ACK events.)

## Memory accounting and bounds

The final job (`qual-ee1afb5-6`, `12591`) moved the Apptainer sandbox and scratch space to node-local `/tmp` (ext4) rather than tmpfs; this avoided holding ~29–30 GiB of temporary runtime data in host RAM. Observed host memory remained bounded on both nodes throughout all stages:

| Memory quantity | Node A | Node B |
|---|---:|---:|
| Baseline `MemAvailable` / `MemTotal` (GiB) | 492.67 / 503.49 | 244.04 / 251.36 |
| After Store start `MemAvailable` (GiB) | 120.60 | 73.25 |
| Minimum `MemAvailable` in run (bytes / GiB) | 123,415,715,840 / 114.94 | 74,355,412,992 / 69.25 |
| Peak process-tree RSS (bytes / GiB) | 397,348,917,248 / 370.06 | 180,774,481,920 / 168.36 |
| After Store stop `MemAvailable` (GiB) | 490.64 | 243.39 |
| After rollback worker stop `MemAvailable` (GiB) | 491.73 | 243.33 |
| HBM peak used / total (GiB) | 60.55 / 63.98 (94.63%) | 60.55 / 63.98 (94.63%) |

The configured pool alone fits the post-reserve node budgets (A 395,975,852,032 B ≤ 395,982,766,080 B; B 179,398,770,688 B ≤ 179,411,333,939 B). Adding owner/requester local buffers (A 399,197,077,504 B; B 182,619,996,160 B) exceeds the post-reserve budget because the 3 GiB Mooncake local buffers are part of the 34 GiB reserves; pool + buffers + the remaining 31 GiB reserves are A 432,483,074,048 B and B 215,905,992,704 B, within the 80% gross budgets of A 432,489,988,096 B and B 215,918,555,955 B. Host `MemAvailable` stayed above 69 GiB on node B and 114 GiB on node A; HBM peak stayed below 97% of the 68,702,699,520-byte VRAM on both nodes with no memory failure. Baseline `MemAvailable` recovered to within ~2 GiB of pre-run values after Store shutdown and ~1 GiB after rollback worker shutdown on both nodes.

## Clean shutdown, rollback and cleanup

- Every vLLM worker exited `0` without force-kill: producer A (A→B) 3.4 s, consumer B (A→B) 5.0 s, producer B (B→A) 3.8 s, consumer A (B→A) 4.0 s, rollback R 2.0 s; all `alive=false`, `killed=false`.
- Both owners stopped on SIGTERM (`-15`) without force-kill (A 25.1 s, B 25.8 s), and `mooncake_master` exited `0` (1.0 s). Both nodes' store processes were gone after cleanup; per-node `MemAvailable` returned to baseline.
- Rollback: after stopping the Store, a fresh reference worker R ran on node A with `VLLM_CDNA2_MOONCAKE` absent, no `MOONCAKE_CONFIG_PATH`, no `kv_transfer_config` and the unchanged reference YAML (prefix caching off). R passed its 5×8 reference checks and served both cold consumer prompts with `cached_tokens=0`, matching both consumer outputs exactly (0.0 nat max difference). Deployment rollback is disabling the opt-in flag/connector and returning to the previous #117 image (`vllm-cdna2:0.2.0` or its saved SIF); no serving default changed.
- The qualification harness removed node-local Apptainer sandbox/scratch directories on exit; the temporary SIF is removed after recording its hash, with build/check logs and hashes retained in private evidence.

## Diagnostic transfer observations — not a performance claim

Single-run Store RPC metrics (diagnostic only; includes RPC/runtime overhead, no repeats, launch-order comparison or ADR 0002 / #105 quality evaluation):

- A→B producer `save_put`: 2 RPCs, 5 keys, 35,844,096 bytes, 0.1048 s total (~52.4 ms mean, ~342 MB/s aggregate).
- A→B consumer `load_get`: 1 RPC, 5 keys, 35,844,096 bytes, 0.1085 s (~330 MB/s).
- B→A producer `save_put`: 2 RPCs, 5 keys, 35,844,096 bytes, 0.2145 s total (~107 ms mean, ~167 MB/s).
- B→A consumer `load_get`: 1 RPC, 5 keys, 35,844,096 bytes, 0.0797 s (~450 MB/s).

These are not throughput or serving-performance claims. No latency, throughput or ADR 0002 performance qualification is made.

## Preserved non-results

All failed attempts are retained privately and excluded from qualification: `12568` host probe failed because the shared queue helper passed `--ntasks=1` and Slurm reduced a two-node request to one node (helper corrected to `--ntasks={nodes} --ntasks-per-node=1`; original/diff retained; dependent `12570`/`12571` cancelled); `12580` probe harness failed on a missing `NodeState.free_port` helper (dependent `12581` cancelled); `12585` failed before Store start on JSON serialization of the block-hash bytes; `12586` failed at producer A startup timeout while a tmpfs Apptainer sandbox and huge owner segments left too little RAM and cold NFS model loading exceeded 600 s; `12588` failed immediately on an unbound local-variable in the harness entry script; `12589` completed producer A PUT and independent Store query but failed on `/query_key` URL encoding of contract keys (master admin query parsing does not URL-decode; keys use query-safe characters). The final `12591` run used the same artifacts from `ee1afb5` and the fixed harness in fresh directories. None of the failed attempts is used as qualification evidence.

## Limits and non-claims

- Two MI210 nodes, one GPU per node, TP1/PP1, Nano target-only (depth 0), one namespace and one shared standalone Mooncake Store pool; host-DRAM segments are owner processes on each node, not GPU-direct memory.
- No Mini device qualification (#122), lifecycle/failure/capacity/eviction/concurrency stress, master or owner loss, RDMA failure, restart recovery, stale-prefix drill (#123), SSD/NVMe tier, Flash, MI250 or production-serving change.
- Mooncake remains opt-in and off by default; Nano remains experimental and the reference path remains runnable; no performance claim.
- Only the pinned SIF/wheel/kit/checkpoint combination above is qualified. Slurm's `mem=1M`/`RealMemory=1` fields are unusable and cgroup v1 limit was unset; the pool budget comes from observed runtime `/proc/meminfo`. Model loading time varied with cold NFS page cache and is not a performance result.
- Private raw evidence: `runs/milestone7/evidence/121/qual-ee1afb5-6/` (primary `result.json` SHA-256 `a666e4b7cd72f8af36d57f74f08a12a31a0a1f03e7a1a3bda5bb0247cee20e23`, logs, requests, Store probes, preflights), `probe-ee1afb5-2/result.json` (`b9090951…`), `probe-host-12579/`, `checks-ee1afb5/`, `summary.json`, and preserved `non-results/`. Local paths, endpoints and hostnames are sanitized here and available only in the private evidence.
