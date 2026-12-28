# Mooncake Milestone 7 evidence and claim-boundary audit

**28 December 2026 · Issue [#124](https://github.com/n1024829/vllm-mi250/issues/124) · Milestone [#7](https://github.com/n1024829/vllm-mi250/milestone/7) · Tracking [#116](https://github.com/n1024829/vllm-mi250/issues/116)**

This audit consolidates the merged evidence for issues [#117](https://github.com/n1024829/vllm-mi250/issues/117),
[#118](https://github.com/n1024829/vllm-mi250/issues/118), [#119](https://github.com/n1024829/vllm-mi250/issues/119),
[#120](https://github.com/n1024829/vllm-mi250/issues/120), [#121](https://github.com/n1024829/vllm-mi250/issues/121),
[#122](https://github.com/n1024829/vllm-mi250/issues/122) and [#123](https://github.com/n1024829/vllm-mi250/issues/123)
at `origin/main` `e2c713dc7ebebffd938e3cdf55277f19eadaf6af`, and audits the milestone
claim boundaries in the committed guides and model pages. It is a documentation-only
deliverable: no runtime, configuration or serving default changed, and no new GPU or
Slurm job was submitted for #124.

**Audit result.** All seven child outcomes are merged and their recorded exit criteria
are evidenced for the scopes and combinations stated below. The evidence does **not**
establish a literal Docker Engine/rootful build, Mini 256K or probabilistic offload,
Mini lifecycle/failure behavior, physical RDMA link-down/partition resilience or any
performance/throughput/latency claim. Those limits are recorded explicitly in the
matrix, limitations and non-claims sections rather than inferred from passing runs.
Mooncake remains opt-in and off by default; Nano and Mini remain experimental; #116
and milestone #7 are not closed by this audit PR.

## Audit method and verification

- Read the milestone #7 description, #116 tracking issue, #124 issue, child issues,
  merged PRs, merged code/docs at `origin/main` `e2c713d`, and the retained private
  summaries/logs/result JSON under `runs/milestone7/evidence/{117..123}/`.
- Recomputed SHA-256 for the retained Mooncake wheel and evidence artifacts;
  where a large image/archive/SIF was removed after qualification, checked its
  recorded `.sha256` file together with the build/smoke logs and retained hashes.
- Checked each qualification `result.json` for `status=pass`, `stage=complete`,
  `errors=[]`, tested commit/SIF/kit hashes, job ID, hardware/transport fields and
  the reported key counts, bytes, cached tokens, hits, parity, memory, cleanup and
  failure behavior. Checked Slurm `scontrol`/job-identity records for the named jobs.
- Checked merged PR metadata and commit linkage: each child PR is merged, each merge
  commit is on `origin/main`, and the tested source commits/docs heads match the
  retained summaries. #117's Docker and #120–#123's SIF artifacts were removed after
  hashing and are rebuildable from the recorded commits.
- Inspected Mooncake-related text in `README.md`, `ROADMAP.md`, `docs/guides/`,
  `docs/models/`, `docs/research/2026-12-28-*mooncake*` and `NOTICE`/`THIRD_PARTY.md`
  for accidental performance claims, overclaims or missing claim boundaries.

## Shared tested combination

- Base image: `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`.
- Runtime lock: vLLM `0.35.0` at `4cc0dd4cb95e7cbe783e2532778520cfda95b914`,
  ROCm `10.1`, Python `3.14.10`, glibc `2.35`, PyTorch `2.13.0+rocm10.1.0`, HIP
  `7.16.26385`/runtime `71626402`; installed vLLM `0.35.0+rocm101`, project wheel
  `vllm-cdna2` `0.2.0`.
- Locked Mooncake wheel: `mooncake-transfer-engine-rocm` `0.3.14`,
  `mooncake_transfer_engine_rocm-0.3.14-cp314-cp314-manylinux_2_35_x86_64.whl`,
  38,801,058 bytes, SHA-256
  `090eca35ae244000f45dcd064c1790c24cc67b95bbc21c25024be6199c6fd0fc`.
  The lock file SHA-256 is
  `a817622e4d859abb70d60a1c71ae443ee72e97da08655c9eba630a61ed8acb59`.
  Wheel-critical file hashes (identical in both #117 image smokes):
  `mooncake/engine.so`
  `26fd9781718cabb12aa26af24cd300e82ff867e52d03952cd71ec2807bd6a9ee`,
  `mooncake/_store.cpython-314-x86_64-linux-gnu.so`
  `1c65b64810077e6bb28378836d0c6c0590522c2dad97e79a67dd161482c928a0`,
  `mooncake/mooncake_master`
  `00f47f40050f31c8c748bf52d4cfcf834a4c5c2c1796903ab9e8c5249d1bdb10`.
- Only this pinned combination is qualified. Other wheel, Python, glibc, ROCm,
  base-image or vLLM combinations were not tested.

## Exit-criteria matrix

| # | Milestone 7 / #116 exit criterion | Audit status and evidenced result | Recorded boundaries and limits |
|---|---|---|---|
| 1 | Pinned ROCm Mooncake build reproducible in Docker and Apptainer; Store, Transfer Engine, `mooncake_master`, HIP linkage; hashes, notices, locks, hygiene and smoke; previous image rollback | **Evidenced in recorded packaging scope** (#117, PR #129, merge `02cff45`). Apptainer SIF `6e90a4d3…` built from the recipe; Docker-format image ID `5244df0c…` / digest `bc0bf2ea…`; both smokes report Store/Transfer Engine `ok`, `mooncake_master --help` rc 1, HIP `71626402`, resolved HIP/HSA libraries and matching file hashes; lock/wheel/`NOTICE`/`THIRD_PARTY.md`/hygiene/test records retained; prior tag/recipe (`137faf0`, `vllm-cdna2:0.2.0`) remains rollback. | Docker Engine was unavailable; Dockerfile was built as a Docker-format image with rootless Podman 6.2.1 / Buildah 1.46, local base-tag substitution in a private verification Dockerfile (only two `FROM` lines changed) and single-UID overlay mapping. Literal Docker Engine build/run and rootful ownership layout remain untested. SIF/archive were removed after hashing. |
| 2 | CPU contracts for `MooncakeStoreConnector` + project plugin: Nano KV/MTP layouts (#118), Mini hybrid conv/attention + DSpark draft state (#119), reproducible block hashes, namespace isolation, metrics, fail-closed, opt-in off-by-default admission | **Evidenced (CPU contract only)** (#118 PR #126 merge `8035a2c`, tested `871f95b`; #119 PR #130 merge `d630468`, tested `71a8a18`). Full CPU tiers `1271`/`1302` passed; available draft CPU `630`/`636` passed; lint/hygiene/compat/wheel/contract tests passed. Tests cover deterministic hashes, layout/state/manager validation, namespace/prefix isolation, metrics, opt-in/default-off rollback and failure paths. | CPU stand-ins only for these issues; no device transfer or performance claim. Two pre-existing Ergo draft test files could not collect on the login host (host Python/dependency environment, unrelated to the Mooncake change); #118/#119 have no separate dated research note—evidence is retained privately and summarized in issue/PR comments and the [contract guide](../guides/mooncake-offload-contract.md). |
| 3 | Nano on one MI210 node offloads KV to host DRAM, survives forced HBM eviction, fresh worker serves without local prefill; Store PUT/GET bytes, cached tokens, exact parity, bounded memory, clean shutdown, rollback; diagnostic latency separate | **Evidenced for single-node Nano target-only** (#120, PR #131, merge `ee1afb5`, tested `37b475a`, job `12559`). Real host-DRAM Store owner over RDMA `mlx5_0`: 5 keys / `35,844,096` PUT and GET bytes, 0 failed; fresh worker B `cached_tokens=1408`, external hits `0→1408`, local hits 0; exact tokens/finish and `0.0` nat parity vs producer and flag-off rollback; 5×8 and 5×64 reference checks passed; memory bounded; clean shutdown; rollback R passed. Diagnostic Store RPC timings recorded separately. | Eviction proof is clean producer exit plus a fresh worker process with a fresh KV allocation and zero pre-request metrics; this is not in-process HBM eviction. Single node/local loopback RDMA path only; Nano target-only depth 0, no MTP device run; no cross-node/Mini/lifecycle/performance claim. |
| 4 | Two MI210 nodes contribute configured host-DRAM shares to one pool over InfiniBand RDMA; fresh worker loads remote prefix without local prefill in both directions; actual RDMA device/transport, entitlement, aggregate capacity, accounting, cleanup; local-HBM-only hits rejected; TCP diagnostic only | **Evidenced for two-node Nano target-only** (#121, PR #132, merge `e317681`, tested `ee1afb5`; host probe job `12579`, Store RDMA probe `12584`, qualification job `12591`). Both nodes `mlx5_0` port 1 InfiniBand 200 Gb/s (4X HDR), ACTIVE/LinkUp, protocol `rdma`; per-node 80% budget minus 34 GiB reserves gives shares `395,975,852,032` + `179,398,770,688` = **`575,374,622,720` B (535.86 GiB)** matching master segments/metrics. Both directions: 5 keys/`35,844,096` PUT and GET bytes, independent opposite-node requester fetch, descriptors on producer segment, fresh consumer `cached_tokens=1408`, external `0→1408`, local 0, `0.0` nat parity, 5×8/5×64 refs, bounded memory, clean shutdown and rollback. | No TCP was run or counted; RDMA logs show `memcpy disabled` and RDMA ready ACKs. `/query_key` descriptor JSON's default `protocol_` field says `tcp`, while authoritative segment records and logs are `rdma`. No local-HBM-only hit was counted: fresh consumer processes had zero pre-request GET/hits and only one locally computed prompt token. |
| 5 | Mini single-node offload and two-node RDMA pool qualified after Nano with official DSpark configuration and publisher precision; model-specific limits/blockers explicit | **Evidenced for official Mini 4K greedy DSpark profile** (#122, PR #153, merge `406af9b`, tested `db30d5f`; single-node job `12620`, cross-node job `12621`). Official `mini-4k.yaml` + official greedy DSpark (`depth=7`), BF16 target/draft KV and publisher NVFP4/MXFP8 precision preserved; only opt-in `sha256_cbor` hash setting added for Mooncake workers. Single node: 68 keys / `66,060,288` PUT bytes, fresh consumer 62 keys / `59,768,832` GET bytes, `cached_tokens=256`, external `0→256`, local 0; cross-node same 68/62 key and byte counts in both directions over `mlx5_0` RDMA pool `575,374,622,720` B; independent requester fetches, producer-segment descriptors, exact parity and 16/64 teacher refs (`4.05312e-06` nats max gap), bounded memory, clean shutdown and rollback. | **4K greedy DSpark only.** 256K probabilistic DSpark profiles (`mini-256k.yaml`, `mini-shared-256k.yaml`) are contract-admitted but **not device-qualified**; target-only 4K is not device-qualified here. Official 4K profile disables local prefix caching, so local hits/queries are zero by configuration; offload is shown via external hits, `cached_tokens`, prompt-token sources and Store bytes. No TCP or performance claim. |
| 6 | Pool lifecycle/failure evidence: capacity/eviction, concurrent writers/readers, master/store loss, RDMA failure, restarts, recompute/fail policy, stale-prefix isolation, rollback | **Evidenced for Nano path on MI210** (#123, PR #164, merge `e2c713d`, tested `ea24005`; single-node job `12648`, two-node job `12665`). Enabled opt-in `verify_checksum=true` on all workers. Single node: bounded 128 MiB capacity/eviction and full-segment exhaustion fail partial PUTs without corrupt output; concurrent w1/w2 writers and cross-readers exact; stale namespace/old-build/wrong-hash entries isolated; corrupted/truncated payloads rejected under `recompute` (repopulated) and `fail` (HTTP 500, no corrupt tokens); owner `SIGKILL` and master `SIGKILL` handled with miss/recompute, restart repopulation and reload; flag-off rollback exact. Two nodes: 512 MiB-per-node RDMA pool, cross-node probes both directions; owner A loss -> fail-policy B returns HTTP 500 with 5 failed load keys; owner B loss -> recompute-policy A returns `cached_tokens=0` exact parity with 5 failed load keys; cleanup and rollback passed. | **Nano path only; Mini lifecycle/failure coverage remains deferred.** RDMA failure injection is process-level peer owner loss over RDMA (`SIGSTOP` probe hung with timeout; owner then `SIGKILL`ed; consumer logs show actual RDMA segment-open/transfer failures), **not physical RDMA link-down, network partition or machine power loss**. `verify_checksum` is opt-in and default `false`; no performance cost/benefit claim. Concurrency limited to two writers/two readers; test leases/segments are not production defaults; no soak/multi-tenant/4K-boundary/MTP device claim. |
| 7 | No GPU-direct, Flash, MI250 or performance claim prematurely | **Held.** Mooncake docs/reports explicitly mark GPU-direct/EGM, SSD/NVMe tier, Flash, MI250 and production defaults out of scope; Flash remains serving-disabled; MI250 scaling remains unmeasured; Mooncake stays opt-in off by default. Repository docs audit found no unsupported Mooncake serving/throughput/latency claim; minor wording/claim-link corrections made in this PR (§ Claim-boundary audit). | No GPU-direct RDMA from VRAM, no Flash qualification, no MI250 result, no SSD/NVMe tier, no production-serving change. |
| 8 | Any performance arithmetic claim preceded by required #105 / ADR 0002 quality evaluation; RDMA required for cross-node and TCP diagnostic only | **Held (no performance claim).** All #120–#123 transfer timings are labelled single-run diagnostic Store RPC observations; no repeats, launch-order comparison, medians/spread or quality evaluation were run. Cross-node qualification used InfiniBand RDMA; no TCP fallback was run or counted. | #105 / [ADR 0002](../decisions/0002-numerical-qualification.md) performance-arithmetic quality evaluation remains incomplete, so **no performance/throughput/latency/bandwidth-gain claim** is made. |
| 9 | Final docs PR: dated evidence, hashes, settings, limits, rollback, cleanup, failed attempts as non-results, blockers/limits explicit, no unsupported claims, tracking updated | **Delivered by this audit report and docs-only PR for #124.** Aggregates dated evidence and explicit non-results from #117–#123; updates #124/#116 with links; leaves #116 and milestone #7 open for independent review/close. | Docs-only; revert the PR commit to roll back without runtime impact. No new GPU/Slurm jobs or runtime code changes. |

## Evidence index

All child PRs are merged on `origin/main`; merge commits and job IDs were checked
against GitHub metadata and retained evidence. “Result” is the qualification
`result.json`; artifact hashes are the main SIF/kit/result values recorded in the
child reports and private summaries.

| Issue | PR / merge commit | Tested source (docs head) | Jobs and hardware | Key retained artifacts / hashes | Dated evidence |
|---|---|---|---|---|---|
| #117 runtime packaging | PR [#129](https://github.com/n1024829/vllm-mi250/pull/129) / `02cff4532445b87c3705a00b75fda2c98a613941` | `3f7961e28236811eef4b23249bf88682b607aeb4` | No GPU/Slurm job; CPU login-host packaging/smoke evidence | Apptainer SIF `6e90a4d312a90d9017ca6a1d97b665a8e58617ffaecba6dce40eef1e43323fdc`; Docker image ID `5244df0c16106c7bc6eece4c8b475fa204530a2e28e006fff85a3ae7ab88e048`, digest `sha256:bc0bf2ea9697139f97519b0b5191e3adc6833fae16d04f71cb15416821d34ae3`, archive `126c79e00bb108dedec95ae41e02c20d10a59452b7fee59f47f58b519f8c603b`; Mooncake wheel `090eca35…`; CPU `1297 passed`; focused `45`, connector `26` | [Runtime image report](2026-12-28-mooncake-runtime-image.md); [#117 comment](https://github.com/n1024829/vllm-mi250/issues/117#issuecomment-8134059302); private `runs/milestone7/evidence/117/` |
| #118 Nano contract | PR [#126](https://github.com/n1024829/vllm-mi250/pull/126) / `8035a2c83aa5e6a7f4b0a55b8ea45e0d4af7c377` | `871f95b6e1c3b3b99af79ef192b913f296ab0277` | No GPU/Slurm job; CPU contract only | Private summary SHA-256 `e7bb6a1cb9e797949e2f3e4387c7148af6fce22da1959fa4e2f458cd2fc10a61`; CPU `1271 passed`; available draft `630 passed`; wheel/check_wheel, ruff, hygiene, compat passed | [#118 issue](https://github.com/n1024829/vllm-mi250/issues/118); [#118 review comment](https://github.com/n1024829/vllm-mi250/issues/118#issuecomment-8133576665); [contract guide](../guides/mooncake-offload-contract.md); private `runs/milestone7/evidence/118/` |
| #119 Mini contract | PR [#130](https://github.com/n1024829/vllm-mi250/pull/130) / `d6304687dec8a060c4651ddd6673809fc4f7f5f0` | `71a8a189750bd4a9aa6b08eb183275a8be20eeb8` | No GPU/Slurm job; CPU contract only | Private summary SHA-256 `38ec5bb5aaa0270bd40f3623e5c916c748234df678848cbe2151da9db06ffcce`; CPU `1302 passed`; available draft `636 passed`; ruff/hygiene/compat passed | [#119 issue](https://github.com/n1024829/vllm-mi250/issues/119); [#119 review comment](https://github.com/n1024829/vllm-mi250/issues/119#issuecomment-8134451273); [contract guide](../guides/mooncake-offload-contract.md); private `runs/milestone7/evidence/119/` |
| #120 Nano single-node | PR [#131](https://github.com/n1024829/vllm-mi250/pull/131) / `ee1afb52f975b4973bc1d15a147e428a8053dca9` | `37b475ac6c4e13840b8eee6f706e4ee27b22aa45` (`5bc4d8c` docs-only) | Job `12559` (`m7-120-qual5`), 1 exclusive MI210 node, 1 GPU, `0:0`, 11m18s | SIF `e3997a3f1253947487d640953d9aa32ad9d660dbc99ffc194522c07fd2a8521f`; kit manifest `f25a6eb2e85fbd7036e757beae184b879757350a4b80776a33cb4249775bdd95`; kit wheel `dddb26652c569a75bf492006527a02f027b4e0233a564cc62b68d1ccb67663b3`; result `8f1bba0bca6387b475fc5988a593737d2b01611aca39a1bb29d93ac28bd0111e`; build log `f4a48480…`; site hash `695b8400…`; CPU/draft/runtime `1328/643/430` | [Single-node Nano report](2026-12-28-nano-mooncake-single-node-mi210.md); [#120 comment](https://github.com/n1024829/vllm-mi250/issues/120#issuecomment-8137791839); private `runs/milestone7/evidence/120/` |
| #121 Nano cross-node | PR [#132](https://github.com/n1024829/vllm-mi250/pull/132) / `e3176816c483d1a595eae8e92cea88d6c186ace7` | `ee1afb52f975b4973bc1d15a147e428a8053dca9` (`ecd9b40` docs-only) | Host probe `12579`; Store RDMA probe `12584` (`0:0`, 4m05s); qualification `12591` (`m7-121-qual7`), 2 exclusive MI210 nodes, 1 GPU each, `0:0`, 51m38s | SIF `afb4663329c689ef7c517c2b9f806f7d12adceca7525f32bc0fe5c5c9a86218f`; kit manifest `bdbbfa1772f8713167db59dffe46aecac1910388ac168324b7d670943a6b7bbd`; kit wheel `5656026d0d41d43ca4da34ab41bc66c403e7b0667f64aeaa8ea6034e25a9feb9`; result `a666e4b7cd72f8af36d57f74f08a12a31a0a1f03e7a1a3bda5bb0247cee20e23`; probe result `b9090951523b4535b074b5b73a94901b7956118c04673326e9737aacb1c30dab`; CPU/draft/runtime `1328/643/430` | [Cross-node Nano report](2026-12-28-nano-mooncake-cross-node-mi210.md); [#121 comment](https://github.com/n1024829/vllm-mi250/issues/121#issuecomment-8141763335); private `runs/milestone7/evidence/121/` |
| #122 Mini single/cross-node | PR [#153](https://github.com/n1024829/vllm-mi250/pull/153) / `406af9bd37ed3a776caa869c2a44e79b09f7ad75` | `db30d5fa7516bceee3def579ea8cf6f4c1893d20` (`384b021` docs-only) | Single `12620` (`m7-122-single4`, 1 MI210 node, `0:0`, 6m27s); cross `12621` (`m7-122-cross3`, 2 MI210 nodes, `0:0`, 28m58s) | SIF `93dda46722ac59ae1acc58720f1faaab3ca9840db791f48645b56d484a78867d`; kit manifest `646bc9a11dd5aa1fe6e662f14b87961f99775650d7a9cc2d002b6769b8253ecc`; kit wheel `fbb8f6ac8b4740c71bb31492f7688562021b06c38d50e03e5390cfeb3b6a57d2`; single result `7afd9e25815306cc5faa82509ab630475973f5224339ddfc256ef73cc2fc3659`; cross result `f53ef024698f505134a0b5e17e52046ab0519451905bfddbafa5efb337f052b6`; site hash `e5fb80b1…`; CPU/draft/runtime `1330/643/430` | [Mini qualification report](2026-12-28-mini-mooncake-mi210.md); [#122 comment](https://github.com/n1024829/vllm-mi250/issues/122#issuecomment-8145730270); private `runs/milestone7/evidence/122/` |
| #123 lifecycle/failure | PR [#164](https://github.com/n1024829/vllm-mi250/pull/164) / `e2c713dc7ebebffd938e3cdf55277f19eadaf6af` | `ea24005a80e56d958c82dd61276d6740b7cc4524` (`0cfedf7` docs-only) | Single `12648` (`m7-123-lifecycle6`, 1 MI210 node, 2 GPUs allocated, `0:0`, 31m44s); two-node `12665` (`m7-123-twondoe4`, 2 MI210 nodes, 1 GPU each, `0:0`, 14m46s) | SIF `bbe094ff59a4aca3c80623c02bd2da43804f8362ef30dfb1b3c3f7bed43497fb`; kit manifest `45a1ebcabe921f62422adc53dd9461192c544c4edce053ba83e133a1973e82e1`; kit wheel `8283817efddb2a566cfba22cfbe524e778677ef1d2563168e124f831eef517ac`; single result `d89e31a5f3c388bbd96c9c95fd51f8a6835ee9359115def3706a8368e40f5cee`; two-node result `08797775e4cf85082b6bd62b623b78cfcb1c188106bfac5b0d5093935fe0f444`; site hash `fed4d51e…`; CPU/draft/runtime `1331/646/430` | [Nano lifecycle report](2026-12-28-nano-mooncake-lifecycle-mi210.md); [#123 comment](https://github.com/n1024829/vllm-mi250/issues/123#issuecomment-8151429834); private `runs/milestone7/evidence/123/` |

Additional retained evidence: #117 `apptainer-smoke.json`/`docker-smoke.json` SHA-256
`60b63ccd286b46010a105c8bdaacd9dcbe67321e806f813dcc0f7b054a78bdf3` (identical
outputs), lock SHA-256 `a817622e…`, and Docker `Dockerfile.local.diff` shows only
the two `FROM` lines replaced for the local rootless base tag. #121 probe summary
records two 512 MiB RDMA segments and 1 MiB GET/PUT SHA-256 matches in both
directions (`fbbab289…`); #123 `cleanup.txt` records removal of both the fresh and
prior SIFs after hash retention. #120–#123 build logs, kit manifests, wheel hashes
and site hashes match their retained summary/result records.

## Model, transport and context limits

| Dimension | Qualified scope | Not qualified / boundary |
|---|---|---|
| Model/profile | Mistral 5 Nano target-only depth 0 (`configs/nano-4k.yaml`, BF16, TP1/PP1, eager, 4,096-token model context, two request slots) for #120/#121/#123; Inkling 2 Mini official 4K greedy DSpark (`configs/mini-4k.yaml`, depth 7, BF16 target/draft KV, publisher NVFP4/MXFP8 preserved) for #122 | Nano MTP depth 1/2 is CPU contract only (#118), not device-qualified; Nano/Mini production serving defaults remain unchanged; Mini target-only 4K is not device-qualified; Mini 256K probabilistic profiles (`mini-256k.yaml`, `mini-shared-256k.yaml`) are contract-admitted only, not device-qualified; no 256K/probabilistic or alternative profile offload claim |
| Offload payload | Nano: five contract keys / 35,844,096 bytes per 1,408-token prefix (#120/#121/#123). Mini: 68 keys / 66,060,288 bytes stored and 62 keys / 59,768,832 bytes loaded for a 256-token prefix (#122) | Single prefix sizes tested; no 4K-boundary long-context offload, MTP offload, multi-profile matrix or soak. Mini 4K profile disables local prefix caching, so local hits/queries are zero by configuration, not a measured cache hit |
| Transport / topology | Single-node: local host-DRAM Store owner over RDMA `mlx5_0` (#120/#122). Cross-node: two exclusive MI210 nodes, one GPU per node, InfiniBand `mlx5_0` port 1, 200 Gb/s (4X HDR), ACTIVE/LinkUp, protocol `rdma`, P2P handshake, host-DRAM owner segments on each node (#121/#122/#123) | No TCP qualification or counted diagnostic; no GPU-direct/VRAM RDMA/EGM; no SSD/NVMe tier; no physical RDMA link-down, network partition or machine-loss test; no MI250 hardware result/scaling claim; Flash serving remains disabled |
| Capacity / memory | #120: 8 GiB single owner + 11 GiB total buffers within 80% observed entitlement. #121/#122: 80% of observed `MemTotal`/finite cgroup entitlement minus 34 GiB reserves, divided by 1 rank/node and 16 MiB aligned; 575,374,622,720 B pool matches master segments/metrics; bounded `MemAvailable` and HBM peaks recorded. #123: 128 MiB–1 GiB test segments, 512 MiB/node for two-node | Slurm `mem=1M`/`RealMemory=1` fields are unusable on these nodes; cgroup v1 limit was unset; budgets came from observed `/proc/meminfo`. Test leases/segments are not production defaults; no multi-tenant capacity policy or fairness claim |
| Integrity / failure | `verify_checksum` opt-in (`kv_connector_extra_config.verify_checksum`, default `false`); #123 enabled it on all qualification workers and exercised corruption, fail/recompute, owner/master loss, restart and stale-prefix isolation on Nano | Default remains off and was not given a performance cost/benefit claim; stale-prefix/restart/lifecycle qualification is Nano-only; Mini lifecycle/failure coverage is deferred; owner `SIGSTOP`/`SIGKILL` peer loss is process-level injection over RDMA, not physical link-down/network partition |

## Rollback and cleanup

- **Runtime/reference rollback:** Mooncake is opt-in and off by default. Rollback is
  disabling `VLLM_CDNA2_MOONCAKE`/the connector/prefix-cache flags and returning to
  the unchanged reference path; for deployments, keep the previous #117 image
  (`vllm-cdna2:0.2.0` or its saved SIF/rebuild from baseline `137faf0`) and stop
  `mooncake_master`/owners to reclaim host DRAM. No default-on serving setting changed.
- **Rollback exercised on device:** #120 worker R (flag off, prefix caching off) passed
  reference checks and exact cold parity; #121 worker R passed 5×8 checks and both
  cold prompts; #122 single/cross R passed 16/64 teacher checks and cold prompts;
  #123 single-node and two-node R passed 8-decision checks and cold continuations
  (two-node also 64-decision refs per report). CPU tests cover default-off and
  rollback admission for #118/#119.
- **Cleanup:** temporary SIFs/archives/sandboxes/scratch/caches were removed after
  recording hashes/logs; `#117` removed large image/cache artifacts, `#120`–`#123`
  removed SIFs and node-local scratch/sandboxes. Stores/owners/masters were stopped
  after each run; #123 cleanup removed the fresh `ea24005` SIF and prior `23cac6e` SIF.
  Private evidence retains `summary.json`/`result.json`, logs, hashes, non-results and
  cleanup records (`runs/milestone7/evidence/{117..123}/`).
- **Docs-only rollback:** this audit package is documentation-only; reverting its
  commit has no runtime impact.

## Preserved non-results and excluded attempts

Failed, superseded or harness-only attempts remain retained and are excluded from
qualification claims:

- **#117:** `apptainer-build-first.log` (superseded skip) and pre-rebase build log
  retained; only the final rebased/verified build/smoke artifacts are claimed. No
  Docker Engine/rootful attempt is represented as completed.
- **#118/#119:** two pre-existing Ergo draft_cpu test files could not be collected on
  the login-host environments (`_bz2` missing in Python 3.11 in #118; `urllib3`/
  `accelerate` missing in available Python 3.14 CPU site in #119); unrelated to
  Mooncake and not counted as passing draft coverage.
- **#120:** jobs `12546` (SIF conversion timeout on shared storage), `12548`
  (cancelled; Apptainer sandbox on shared storage), `12550` (`/dev/infiniband`
  bind mounted `nodev`), `12552` (harness parsed Prometheus `_created` gauges as
  hits), and prior revision `3a31fd9`/job `12553` (superseded after #130 integration)
  are preserved under `runs/milestone7/evidence/120/` and not qualification evidence.
- **#121:** `12568` host probe failed on helper `--ntasks=1`; `12570`/`12571`
  cancelled; `12580` probe failed on missing `NodeState.free_port`; `12581`
  cancelled; `12585` block-hash JSON serialization failure; `12586` producer startup
  timeout with tmpfs sandbox/cold NFS; `12588` unbound `LOCAL_KIND`; `12589`
  `/query_key` URL encoding failure. All preserved under `runs/milestone7/evidence/121/`
  and excluded.
- **#122:** `12596` base admission failure (`block_size=32` after vLLM hybrid
  resolution); prior `2102741`/job `12598` superseded after formatting-only
  `db30d5f`; `12603` dirty-tree guard; `12615` cancelled pending cross job. All
  preserved under `runs/milestone7/evidence/122/` and excluded.
- **#123:** `12597` checksum wrapper recursion bug; `12599` capacity summary harness
  type bug; `12601` corruption lease removal no-op; `12618` restart namespace
  mismatch; `12649` driver `NameError: sha`; `12656` recompute `ok` flag bug;
  prior `23cac6e`/job `12629` and pre-fix build/kit/checks superseded after #122
  integration; `12602`/`12632` cancelled pending; `12595` exploratory Store probe
  only. All preserved under `runs/milestone7/evidence/123/` and excluded.

## Limitations, deferred work and unmet/future gates

1. **#117 packaging:** reproducible Apptainer build and Docker-format build via
   rootless Podman 6.2.1 / Buildah 1.46 were verified; literal Docker Engine CLI/
   daemon and rootful ownership layout were not available/tested. The verification
   Dockerfile changed only the two `FROM` lines to a local base tag; rootless overlay
   used `fuse-overlayfs` with single-UID mapping. Only the locked wheel/runtime
   combination is qualified.
2. **#122 Mini:** qualification is limited to the official 4K greedy DSpark profile
   with publisher precision preserved. 256K probabilistic profiles are
   contract-admitted but not device-qualified; target-only 4K and other profiles are
   not device-qualified. Local prefix-cache hits are zero by the 4K profile's
   configuration; offload is evidenced by external hits, `cached_tokens`, token
   sources and Store bytes.
3. **#123 lifecycle/failure:** Nano path only; Mini-specific lifecycle/failure
   coverage is deferred. RDMA failure evidence is process-level owner loss over RDMA
   (SIGSTOP probe timeout then owner SIGKILL; consumer RDMA segment-open/transfer
   failures), not physical link-down, network partition or machine power loss.
   `verify_checksum` is opt-in and defaults to off; no production lease/segment
   sizing, soak, multi-tenant, fairness or MTP/concurrency-stress claim is made.
4. **#124/#105 performance gate:** no performance claim is made. #105 / ADR 0002
   quality evaluation is incomplete; diagnostic Store RPC timings from #120–#123
   are single-run observations without repeats, launch-order comparison, medians,
   spread or quality evaluation.
5. **Device/scope limits:** MI210 only; no MI250 claim, no Flash serving
   qualification, no GPU-direct/VRAM RDMA/EGM, no SSD/NVMe tier, no production
   serving default change. Nano MTP device offload remains unqualified (CPU contract
   only). Only the pinned base image, vLLM/ROCm/Python/glibc combination and locked
   Mooncake wheel are covered.

## Claim-boundary audit of repository docs

Checked `README.md`, `ROADMAP.md`, `docs/guides/` (`mooncake-offload-contract.md`,
`deployment.md`, `architecture.md`, `testing.md`, `workflow.md`),
`docs/models/` (`mistral5-nano.md`, `inkling2-mini.md`, `mistral5-flash.md`), the
dated Mooncake research reports, and `NOTICE`/`THIRD_PARTY.md`.

- No Mooncake section was found to make a GPU-direct, Flash, MI250, SSD/NVMe or
  Mooncake serving-performance/throughput/latency claim. Diagnostic timings in the
  child reports are explicitly separated from qualification and performance claims.
- Claim-boundary links/clarity were tightened without changing prior evidence:
  `README.md` now describes the tested cross-node reuse as single qualification
  runs over a configured 535.86 GiB host-DRAM pool and links this audit; the
  contract guide and both model pages link this audit and state the Nano-only
  lifecycle/process-level peer-loss and deferred Mini-lifecycle boundaries. Prior
  reports and evidence files are preserved unchanged.

## Explicit non-claims

This milestone evidence makes **no** claim for:

- GPU-direct/VRAM RDMA, EGM, SSD/NVMe tiers, or any transport other than tested
  InfiniBand RDMA (`mlx5_0`) for cross-node qualification; TCP was neither run nor
  counted.
- Mistral 5 Flash qualification or serving, MI250 production/scaling, or any
  hardware other than the tested MI210 nodes.
- Mini 256K/probabilistic offload, Mini target-only device qualification,
  Mini lifecycle/failure recovery, Nano MTP device offload, 4K-boundary
  long-context offload, sustained soak, multi-tenant fairness or production lease/
  segment defaults.
- Physical RDMA link-down, network partition, machine loss or arbitrary
  infrastructure-failure resilience (only process-level owner/master loss, restart
  and corruption/recompute policies were injected).
- Any performance, throughput, latency, bandwidth-gain or serving-cost claim;
  #105/ADR 0002 quality evaluation is incomplete and #120–#123 timings are
  diagnostic single-run observations.
- Default-on Mooncake, changed serving defaults, production readiness of Nano/Mini
  or unverified wheel/runtime/base-image combinations.

## Tracker status

This audit is delivered as the docs-only PR for #124 against `main`, closing #124
only. #116 and milestone #7 remain open; the tracking issue receives the linked
summary and this report, and an independent reviewer decides merge/close.
