# Nano host-DRAM KV offload on one MI210 · 28 December 2026

**Qualified on one MI210 node.** Issue [#120](https://github.com/n1024829/vllm-mi250/issues/120) · Milestone 7. Nano offloaded a 1,408-token KV prefix to a Mooncake Store host-DRAM owner over RDMA on `mlx5_0`, survived shutdown of the producing worker, and a fresh worker loaded the cached prefix from the Store without local prefill. The Store held five contracted keys totalling **35,844,096 bytes**; the producer recorded **35,844,096 successful PUT bytes** and the fresh worker **35,844,096 successful GET bytes**, both with zero failed keys. The fresh worker reported **1,408 cached tokens** and **zero local prefix-cache hits**, and its tokens and stops matched the producer continuation and the Mooncake-disabled cold reference exactly, with a **0.0 nat** log-probability difference. All 8- and 64-decision Nano reference checks passed. Host memory and HBM stayed within configured bounds, all workers and Store processes shut down cleanly, and the flag-off rollback path passed.

Mooncake remains opt-in and off by default. Nano remains experimental. This is a single-node qualification only; there is no cross-node, Mini, failure-matrix, GPU-direct or performance claim.

## Baseline, source and artifacts

- Base: `origin/main` at `d630468` (after #117, #118/#119 and #130 merged).
- Tested source commit: `3a31fd98b601431d7fec8f75fc3d23a5eb9e27bf` on `dev/mooncake-nano-single-node`, clean tree. The commit fixes one admission-order bug found before the device run: vLLM aligns the Nano hybrid packed block size and sets `mamba_block_size` after model construction, so model construction now defers those resolved-layout checks to connector admission, where the full contract is still enforced. Unit tests in `tests/cpu/test_mooncake_contract.py` and `tests/draft_cpu/test_nano_mooncake.py` cover both the pre-alignment model path and the strict connector check. A documentation-only commit follows this tested source commit.
- Checkpoint: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`; sidecar `config.json` SHA-256 `22a2a0baf3b99b9c8b0ef4f7f1e60e59a252b39f43e404a2883cc43eb745a3ba`; kit plan `3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d`. The job verified all seven checkpoint files in the sealed plan (63,329,284,335 bytes) and the kit manifest before use.
- Fresh Apptainer SIF: `vllm-cdna2-0.2.0-m7-120-3a31fd9.sif`, SHA-256 `cebddf5db23407f0e29b6628ef25f0f8d708e3462acc2c379adb5edfda453ce2`, built from that clean commit with `deploy/apptainer/apptainer.def` and `--build-arg VERSION=0.2.0` under four logical CPUs at nice +15. Build log `apptainer-build-3a31fd9.log` SHA-256 `6080bc69144465e60884d3a7f27c79c37af8cf7abc12929b1320b566d9fd2f74`. The build installed the locked project wheel (recipe wheel SHA-256 `40c80b0cdef83099136692db5a708d070adefc611adb7fab0c331cb98d06bf49`) and the locked Mooncake wheel.
- Qualification kit: manifest SHA-256 `5d7b0f8043753b9f799698c35b37e654e332de51bfbdae6f3ab51d4324e5d3f5`; separately built wheel `vllm_cdna2-0.2.0-py3-none-any.whl` SHA-256 `202965e0c50830190b47af8252959e4407e12762bd8071fa8978a8065203e91a`; kit prepare log SHA-256 `2b2d77ee9bf1c2f85d43375a0b12864cc8ed88a237239d33629d2e3714172438`; wheel build log SHA-256 `5bb6398a1120b17d2bce3245d9bbe4d1bca9851af8547eaf5d7f58df0c046f86`.
- Runtime: base image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`; vLLM `0.35.0+rocm101`; PyTorch `2.13.0+rocm10.1.0`; Python `3.14.10`; glibc `2.35`; ROCm `10.1`; `vllm-cdna2` `0.2.0`; installed `site_hash` `c3490467e59f744f093b4035120e0a8eacafcb081fc782c5af2138a220449320`.
- Mooncake: `mooncake-transfer-engine-rocm` `0.3.14`, locked wheel SHA-256 `090eca35ae244000f45dcd064c1790c24cc67b95bbc21c25024be6199c6fd0fc`. Build-time and post-build in-image smoke checks passed: Store and Transfer Engine construct, `mooncake_master --help` returns the expected gflags status, HIP runtime `71626402`, and `engine.so`/Store extension/`mooncake_master` hashes match #117 (`26fd9781…`, `1c65b648…`, `00f47f40…`).
- CPU/draft/runtime checks for the SIF: `1297` CPU, `637` draft CPU and `430` runtime CPU tests passed; Ruff check/format, hygiene, whitespace, pinned vLLM 0.35 source compatibility and wheel/sdist `check_wheel.py` passed. The CPU tier shadowed the installed Mooncake wheel as absent for the fail-closed stand-in test.
- Slurm job: `12553`, `m7-120-qual4`, one MI210 node, exclusive whole node, one GPU, completed `0:0` in 8m55s. The job verified the SIF hash, clean tested checkout, kit manifest hash and node preflight before running inside the fresh SIF.

Earlier attempts on the same code are preserved as non-results: job `12546` timed out converting a SIF on shared storage; job `12548` was cancelled after the harness put its Apptainer sandbox on shared storage; job `12550` failed because an explicit `/dev/infiniband` bind mounted device nodes with `nodev`; job `12552` proved the producer PUT and fresh-worker startup but stopped on a harness metric parser counting Prometheus `_created` timestamps as cache hits. None is used as qualification evidence.

## Configuration

The run kept the pinned Nano target-only 4K profile in `configs/nano-4k.yaml` (BF16, TP1, PP1, eager, chunked prefill, 4,096 token limit, 512 scheduled tokens, two request slots, `gpu_memory_utilization: 0.94`) and enabled only the opt-in prefix-cache/offload settings:

- `VLLM_CDNA2_ENABLE=1`, `VLLM_CDNA2_NANO=1`, `VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_INDEX=scalar`, `VLLM_CDNA2_MOONCAKE=1`, `ATEN_CPU_CAPABILITY=avx2`, `HF_HUB_OFFLINE=1`;
- `enable-prefix-caching: true`, `prefix-caching-hash-algo: sha256_cbor`;
- `kv_transfer_config`: `kv_connector=CDNA2MooncakeStoreConnector`, `kv_role=kv_both`, `kv_load_failure_policy=fail`, `kv_connector_extra_config.namespace=m7-120-3a31fd9-4`.

The real Store was a `mooncake_master` plus a standalone `mooncake_client` owner holding an **8 GiB host-DRAM segment** with a 1 GiB owner local buffer, `protocol=rdma`, `device_names=mlx5_0`, `default_kv_lease_ttl=3600000`. The vLLM requester config used `mode=standalone-store`, `metadata_server=P2PHANDSHAKE`, loopback master address, `global_segment_size=0`, `local_buffer_size=2GB`, `protocol=rdma`, `device_name=mlx5_0`, `enable_offload=false`. A separate readiness requester completed an 18-byte put/get with matching bytes before any vLLM worker started. RDMA transport initialized on `mlx5_0` port 1 with `memcpy disabled`; the Store owner held the KV bytes in its host-DRAM segment, not GPU memory. This is a single-node local RDMA path; no remote InfiniBand peer is claimed.

## Evidence

The private raw run is `runs/milestone7/evidence/120/qual-3a31fd9-4/` (`result.json` SHA-256 `f4d61af3de479c9afa4ec551fb0438ade683eef9349591a9e3ce17db735e7da6`), alongside server, master and client logs, request records, Store persistence probe and the job preflight.

### Offload, eviction and fresh-worker load

The long prefix was `P0`, 1,408 tokens built from the public fixture token IDs (`[1] + (english + code + french fixture tokens) * 200` truncated to 1,408; prompt-token SHA-256 `047373accb604d0ea15e51bb82c0bab37a61c478b9ca6790711466fb9b2a03fd`). A longer prompt cannot share a full block without a second complete block, so the fresh worker used `P0 + [first A token]` (1,409 tokens), sharing the complete first 1,408-token block.

1. **Worker A (producer), fresh process.** Started with Mooncake enabled and an empty local prefix cache. It passed the five-case 8-decision reference checks, then served `P0` with 17 greedy output tokens (`cached_tokens=0`, finish `length`). Its connector reported **`save_put` 5 keys, 35,844,096 bytes, zero failed keys**, plus successful `lookup_exists` and `save_exists`. After A shut down, an independent Store requester confirmed all five contract keys persisted with exact sizes: four Mamba groups at 7,102,464 bytes each and the attention group at 7,434,240 bytes (35,844,096 total), under effective namespace `cdna2.nano.v1.10cc4a77901a3a23fdb23efdb8101c01.m7-120-3a31fd9-4` with block hash `394edaa1957e413d68b2590a05da8f86dd3cdcd9b41bc9e38205ba1eae9c360a`.
2. **Forced HBM eviction / fresh worker.** A exited with return code 0 in 1.0 s (not killed). Worker B was then started as a separate fresh process with a fresh KV cache allocation (log: 6.71 GiB available KV cache, 360,820 tokens, 969 blocks). Before B's request, its metrics showed zero prefix-cache queries, hits, external hits and Store get bytes.
3. **Worker B (consumer), fresh process no local prefill.** On its first request (`P0 + [A token 0]`), B reported **`cached_tokens=1408`** out of 1,409 prompt tokens (leaving one locally computed prompt token) and generated 16 tokens. Its connector reported **`load_get` 5 keys, 35,844,096 bytes, zero failed keys**; `external_prefix_cache_hits` rose from 0 to 1,408 while local `prefix_cache_hits` stayed 0 (1,409 local queries).
4. **Exact output parity.** A generated 17 tokens:

   `[1291, 1440, 10188, 1739, 2599, 9056, 1398, 10188, 1460, 2884, 2867, 6644, 1044, 1308, 4441, 3969, 49938]`

   B generated exactly `A[1:]` (16 tokens, finish `length`). The maximum absolute log-probability difference between A's continuation scores and B's scores was **0.0 nats**. The rollback reference worker R, with Mooncake disabled and prefix caching off, generated the same 16 tokens on the same prompt with `cached_tokens=0`, finish `length`, and maximum score difference **0.0 nats** against B.

The applicable Nano reference checks passed on every worker:

| Check | Worker(s) | Cases × decisions | Tokens and stops | Largest abs log-prob gap |
|---|---|---|---:|---:|
| Sealed original | A, B, R | 5 × 8 | exact, all `length` | `0.057492` nats (JSON) |
| Extended | B | 5 × 64 | exact, all `length` | `0.000284` nats (maths) |

All gaps are below the existing `0.10` nat Nano limit. The original JSON/maths gaps (`0.057492`/`0.044253`) match the preserved reference behavior; the extended pass reproduces the reference to `≤0.000285` nats on all five cases.

### Memory bounds

- **Host DRAM.** Observed `/proc/meminfo` `MemTotal` was 269,898,194,944 bytes (251.3 GiB); the 80% budget computed from the observed entitlement is 215,918,555,955 bytes. The configured Store pool plus owner/requester local buffers was 11,811,160,064 bytes (11 GiB: 8 GiB owner segment + 1 GiB owner buffer + 2 GiB requester buffer), well below that budget. `MemAvailable` never fell below 215,457,624,064 bytes (200.7 GiB). The Store owner RSS peaked at 9,891,946,496 bytes, the master at 31,457,280 bytes, and the worker process tree at 7,666,601,984 bytes. Slurm's node memory fields report the known broken `mem=1M`/`RealMemory=1`, and the cgroup v1 limit is unset; the budget therefore came from the observed `/proc/meminfo` entitlement as required.
- **HBM.** The MI210 reported 68,702,699,520 bytes (63.98 GiB) total VRAM. vLLM reported 63.62 GiB free at startup and `6.71 GiB` KV cache (360,820 tokens; 53.32 GiB weights/non-torch plus 0.12 GiB peak activation). The largest sysfs `mem_info_vram_used` sample during serving was 65,948,172,288 bytes (61.42 GiB, 96.0% of total; configured `gpu_memory_utilization` 0.94); no request failed for memory. Post-stop sysfs samples are not used as eviction evidence because the driver's VRAM accounting decays asynchronously; the fresh-worker proof is the separate process, fresh KV allocation and zero pre-request cache metrics recorded above.

### Clean shutdown and rollback

- Worker A exited `0` in 1.0 s, B `0` in 1.4 s and R `0` in 1.2 s; all reported `alive=false` and were not force-killed. `mooncake_master` exited `0`; `mooncake_client` terminated on SIGTERM (`-15`) without force-kill. The job completed `0:0`, and scratch sandboxes/caches were removed after hashes and logs were retained.
- Rollback was exercised by stopping the Store, then running worker R with `VLLM_CDNA2_MOONCAKE` absent, no `MOONCAKE_CONFIG_PATH`, no `kv_transfer_config` and the unchanged `nano-4k.yaml` profile (prefix caching off). R passed its 8-decision reference checks and the exact cold-prompt parity check above. For deployment rollback, disable the opt-in flag and return to the previous #117 image (`vllm-cdna2:0.2.0` or its saved SIF); no default-on serving setting changed.

### Diagnostic transfer metrics — not a performance claim

These single-run Store RPC observations are diagnostic only and are not a throughput or serving-performance claim:

- Producer `save_put`: 2 RPCs, 5 keys, 35,844,096 bytes, total observed operation time 0.0545 s (27.2 ms mean per RPC); aggregate diagnostic rate about 658 MB/s.
- Consumer `load_get`: 1 RPC, 5 keys, 35,844,096 bytes, 0.0620 s (62.0 ms); aggregate diagnostic rate about 579 MB/s.

Single samples include RPC and runtime overhead; no repeats, launch-order comparison or ADR 0002 / #105 quality evaluation was run, and no transfer or serving performance gain is claimed.

## Limits and non-claims

- Single MI210 node, one GPU, one local host-DRAM Store owner; no two-node InfiniBand pool, remote peer or RDMA cross-node persistence (#121).
- Nano target only (depth 0); no MTP/speculative offload device run. MTP admission remains CPU contract coverage from #118.
- No Mini qualification (#122), no lifecycle/failure matrix (#123), capacity/eviction or concurrent-writer stress, master/client loss, RDMA failure, restart recovery, stale-prefix drill or rollback under load.
- No GPU-direct/EGM, SSD/NVMe tier, Flash, MI250 or production-serving change; Nano remains experimental and Mooncake remains off by default.
- No performance claim. #105 / ADR 0002 performance arithmetic evaluation is not completed; the diagnostic Store timings above are recorded separately.
- Only the pinned SIF/wheel/checkpoint combination above is qualified. The node's Slurm memory fields are unusable (`mem=1M`); limits use the observed runtime entitlement.

Private raw evidence: `runs/milestone7/evidence/120/qual-3a31fd9-4/` (primary `result.json`, request records, server/master/client logs, Store persistence probe). Temporary SIFs, sandboxes and caches removed after recording hashes.
