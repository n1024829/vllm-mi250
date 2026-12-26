# Roadmap

**Inference policy.** Use stock vLLM with the CDNA2 plugin. For all models and benchmarks, use only the official speculative decoder supplied or explicitly endorsed by the model publisher for the exact checkpoint. Record the decoder source and revision. If there is no verified match, run target-only.

For Nano, use the checkpoint’s native MTP head. For Inkling, use only the matching publisher DSpark. Optimisations may change execution cost or supported draft depth while preserving the official proposal computation and target verification. Exclude third-party draft models, custom heads and heuristic token proposals.

**MI210 results.** [Integrated jobs 12395 and 12396](docs/research/2026-12-26-nano-review.md) passed both launch orders. Native depth one improved held-out TP1 graph decode by 8.53–8.75% and batched TP2 decode by 11.26–20.00%. TP2 first-token latency rose 27.33–64.62%. Keep speculation opt-in. [Adaptive fallback](docs/research/2026-12-26-nano-adaptive-depth.md) was retired after losing nine of ten elapsed comparisons. [Batched validation reads](docs/research/2026-12-25-nano-timings.md#transfer-and-admission-follow-up) improved decode by less than 0.4%. Defaults remain unchanged.

## Mini and Mistral 5 ownership

Use [one PR per outcome](CONTRIBUTING.md#one-pr-per-outcome). Each PR groups its experiments, fixes, tests and evidence. Assign the PR to the owner below. Allow up to six development PRs including drafts (three per contributor) and two additional PRs awaiting independent review across the repository. The maximum is eight open PRs. Keep the next outcomes in assigned issues until a slot opens. Use MI210 only for AMD Slurm jobs. Defer MI250-specific repeats without blocking MI210.

| Contributor | Integration and debugging | Optimisation |
|---|---|---|
| n1024829 | Nano model startup, checkpoint loading, TP2 generation, end-to-end parity | Speculative decoding, MTP acceptance, draft depth and rollback |
| Mobocop | Mini serving, profiling and regression checks, Nano collective correctness | Expert kernels, packing, fusion, precision and memory traffic |

Each contributor owns their tests, fixes and results and reviews the other's work. Share runtime maintenance by failure location. The person who reproduces a shared failure owns the minimal fix unless handed over. Alternate unrelated maintenance. Keep one writer per branch. A separate operator can run a published commit without editing it. Confirm the operator and check Slurm before submitting. Independent CPU preparation may overlap. Keep the current two-GPU tests separate.

### Active outcomes

**Mobocop will take [#87](https://github.com/n1024829/vllm-mi250/issues/87) next (P0, M2.47).** Use the next available development slot to fix Nano profiling and publish the prefill and decode bottleneck rankings before starting other queued outcomes.

Use live GitHub status to count slots. The following development assignments group the experiments and evidence for each outcome.

| Owner | Outcome and branch | Completion evidence |
|---|---|---|
| n1024829 | [#55](https://github.com/n1024829/vllm-mi250/pull/55) Implement official Nano speculative decoding and verify TP2 generation · `feat/m2.42-nano-tp2-eager` | M2.42, M2.2, M2.43–M2.46, M2.54–M2.56. [Integrated parity, rollback and both launch orders](docs/research/2026-12-26-nano-review.md) passed. Scheduler metadata reuse is deferred under M2.65. |
| n1024829 | [#67](https://github.com/n1024829/vllm-mi250/pull/67) Upgrade the CDNA2 plugin to vLLM 0.36 · `dev/vllm-036` | R1.24 · [#59](https://github.com/n1024829/vllm-mi250/issues/59). Reuse the [source comparison](https://github.com/n1024829/vllm-mi250/blob/74bfdd8565aa86accffcc83ee1d2cc979408726f/docs/research/2026-12-25-vllm-036-upgrade.md). Qualify Nano and Mini on MI210 and demonstrate rollback before changing the lock. |
| n1024829 | [#69](https://github.com/n1024829/vllm-mi250/pull/69) Serve four independent requests at 4K · `dev/nano-concurrency` | [#60](https://github.com/n1024829/vllm-mi250/issues/60) · M2.53 admission, M2.19, M2.29, M2.33 and M2.4. Check the [#55 handoff](https://github.com/n1024829/vllm-mi250/pull/55#issuecomment-8066900462) first. Verify cancellation, refill, graph transitions and rollback to two slots. Share verified controls with Mobocop. |
| Mobocop | [#82](https://github.com/n1024829/vllm-mi250/pull/82) Optimise Nano vocabulary projection · `dev/nano-vocab-head` | [#77](https://github.com/n1024829/vllm-mi250/issues/77) · M2.62. Use [#87](https://github.com/n1024829/vllm-mi250/issues/87) to quantify the head cost. Compare cached FP32 and tiled BF16 projections against the ordered control. Check parity, memory and rollback. |
| Mobocop | [#83](https://github.com/n1024829/vllm-mi250/pull/83) Qualify Nano single-request kernel finalists · `dev/nano-finalists-full` | [#80](https://github.com/n1024829/vllm-mi250/issues/80) · M2.26. Test the C1 finalists in the ordered full model with graph replay and speculation off. Keep C4 separate until [#69](https://github.com/n1024829/vllm-mi250/pull/69) verifies isolation. |
| Mobocop | [#85](https://github.com/n1024829/vllm-mi250/pull/85) Qualify Mini DSpark on one MI250 node · `dev/mini-dspark-mi250` | [#84](https://github.com/n1024829/vllm-mi250/issues/84) · M1.7. Prepare the 256K, 512K and 1M checks offline. Defer MI250 runs while the MI210-only policy applies. |

### Assigned backlog

Open each outcome when its owner has capacity. Link the assigned issue from the PR and carry forward the relevant tested revisions. Keep short single-request latency visible alongside four-user throughput and long-context capacity.

| Priority | Owner | Queued outcome | Scope and handoff |
|---|---|---|---|
| P0 | Mobocop | [#87](https://github.com/n1024829/vllm-mi250/issues/87) Fix Nano profiling and rank bottlenecks | **Next for Mobocop.** M2.47 · `dev/nano-profiling`. Publish C1 results first, then C4 after [#69](https://github.com/n1024829/vllm-mi250/pull/69) isolation checks. Share the breakdown with [#73](https://github.com/n1024829/vllm-mi250/issues/73) and the kernel owners. |
| P0 | n1024829 | [#62](https://github.com/n1024829/vllm-mi250/issues/62) Extend context through 256K | M2.53 capacity and M2.32. Measure allocation and independent long histories. Check one request first and require #69 evidence for four. |
| P0 | n1024829 | [#73](https://github.com/n1024829/vllm-mi250/issues/73) Reduce single-request runtime overhead | Reuse M2.43 and M2.47. Isolate host scheduling, synchronisation and graph replay with fixed kernels. Measure short-prompt latency and decode separately. |
| P0 | Mobocop | [#78](https://github.com/n1024829/vllm-mi250/issues/78) Fuse Nano residual read, normalization and write chains | M2.63. Extend M2.58 beyond the writer to the residual read plus ordered RMS and the write followed by the next normalization. |
| P0 | Mobocop | [#79](https://github.com/n1024829/vllm-mi250/issues/79) Promote and compose the qualified Nano decode fusions | [M2.64](#nano-fusion-testing). Add one change to the best configuration per workload. Recheck earlier candidates selectively and qualify only finalists across workloads. |
| P1 | Mobocop | [#63](https://github.com/n1024829/vllm-mi250/issues/63) Optimise multi-GPU execution | M2.61. Compare collective waits and residual fusion against the verified two-rank controls from #51 and #55. |
| P1 | Mobocop | [#71](https://github.com/n1024829/vllm-mi250/issues/71) Speed up recurrent updates and sparse attention during decode | M2.9 and M2.10. Check readout, full state and masked rows with #64's retained switches fixed. |
| P1 | n1024829 | [#74](https://github.com/n1024829/vllm-mi250/issues/74) Reuse prefixes safely in multi-turn conversations | Compare cached turns with full recomputation. Verify checkpoint resume, divergent suffixes, isolation and eviction using #67 and #69 fixtures. |
| P1 | Mobocop | [#72](https://github.com/n1024829/vllm-mi250/issues/72) Reduce KV cache and recurrent state memory | Reconcile M2.32 with actual allocations. Preserve precision, state and isolation. Supply per-slot savings and limits to #62. |
| P2 | n1024829 | [#70](https://github.com/n1024829/vllm-mi250/issues/70) Simplify the plugin and retire redundant adapters | R1.5 and R1.6. After #67, verify equivalent upstream behaviour on gfx90a and retest the installed wheel before removing adapters. |

Mini serving and regression checks remain with Mobocop, including follow-up to [#37](https://github.com/n1024829/vllm-mi250/pull/37).

### Expert kernel handoff

Agree on shapes, types, routing order, scale layout, scratch and flags before changing a shared interface. Preserve [publisher weights](docs/decisions/0001-preserve-publisher-precision.md). Hand over the tested revision, wheel and image identities, fixture IDs, parity, rollback and job ID. Hold the kernel fixed when comparing speculative strategies and disable speculation when comparing kernels. Both tracks can prototype before profiling. Check correctness before any speed claim.

### Consolidation record — 24 December 2026

The links below preserve original PR discussions, commits, evidence and procedures. #51 includes #17 and #50 by ancestry. #37 includes #22. Other parked work remains available for selective reuse. Closing a PR does not qualify its changes or imply inclusion in main. Recheck evidence after integration. Keep work on the active branch even if an older document names another PR or requires a separate routine pre-run review. Respect technical checks, resource limits and stop conditions.

<details>
<summary>Original branches and commits by destination (39 PRs)</summary>

| Destination | Source | Original branch | Original head | Disposition |
|---|---|---|---|---|
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#51](https://github.com/n1024829/vllm-mi250/pull/51) | `fix/r1.21-tp2-spawn-order` | [`7759b2af1049`](https://github.com/n1024829/vllm-mi250/commit/7759b2af1049d22ae76e1d8d60b852d2040b1d2c) | Retained |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#17](https://github.com/n1024829/vllm-mi250/pull/17) | `feat/r1.10-slurm-controller` | [`8dd02622ef91`](https://github.com/n1024829/vllm-mi250/commit/8dd02622ef914511689da21fc0f0085a5929c01e) | Included by ancestry |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#28](https://github.com/n1024829/vllm-mi250/pull/28) | `feat/r1.11-diagnostics` | [`3e659fb3e2bc`](https://github.com/n1024829/vllm-mi250/commit/3e659fb3e2bca6501f3e779b3f3b78290c98ac05) | Parked |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#31](https://github.com/n1024829/vllm-mi250/pull/31) | `fix/r1.12-nano-receipts` | [`14ab08c1c208`](https://github.com/n1024829/vllm-mi250/commit/14ab08c1c2083b04eb626b0d646df86830d12724) | Parked |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#32](https://github.com/n1024829/vllm-mi250/pull/32) | `feat/r1.13-offline-campaign` | [`b650fbc3ed25`](https://github.com/n1024829/vllm-mi250/commit/b650fbc3ed250d0cfc2960995e044b2c3a91bc68) | Parked |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#43](https://github.com/n1024829/vllm-mi250/pull/43) | `fix/r1.6-installed-tools` | [`87610925ac35`](https://github.com/n1024829/vllm-mi250/commit/87610925ac35e9a26f849fdd4fbe65faac740e86) | Parked |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#48](https://github.com/n1024829/vllm-mi250/pull/48) | `feat/r1.18-mi210-registry` | [`5abde132cd77`](https://github.com/n1024829/vllm-mi250/commit/5abde132cd77a59a6af94049763873d7121ebe72) | Parked |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#49](https://github.com/n1024829/vllm-mi250/pull/49) | `feat/r1.19-slurm-accounting` | [`360f7e6bc6a9`](https://github.com/n1024829/vllm-mi250/commit/360f7e6bc6a96950ab77b8e4396a96ba83c4a6d0) | Parked |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#50](https://github.com/n1024829/vllm-mi250/pull/50) | `fix/r1.20-mi210-registry-import-order` | [`7584d37ff300`](https://github.com/n1024829/vllm-mi250/commit/7584d37ff300870457467c3cb8aa01466484b611) | Included by ancestry |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#52](https://github.com/n1024829/vllm-mi250/pull/52) | `feat/r1.22-comgr-traces` | [`8fcb687062b4`](https://github.com/n1024829/vllm-mi250/commit/8fcb687062b49255933ee739daa3c092fbd9f2d8) | Parked |
| [#51](https://github.com/n1024829/vllm-mi250/pull/51) | [#53](https://github.com/n1024829/vllm-mi250/pull/53) | `feat/r1.23-runtime-wheel-check` | [`36ff547a8d1c`](https://github.com/n1024829/vllm-mi250/commit/36ff547a8d1cb28fceda755992813a9debc19139) | Parked |
| [#54](https://github.com/n1024829/vllm-mi250/pull/54) | [#54](https://github.com/n1024829/vllm-mi250/pull/54) | `feat/m2.41-nano-tp2-parity` | [`fd0d234fc84a`](https://github.com/n1024829/vllm-mi250/commit/fd0d234fc84aa16a9f2b7220eaffcf4aa3957003) | Retained |
| [#54](https://github.com/n1024829/vllm-mi250/pull/54) | [#2](https://github.com/n1024829/vllm-mi250/pull/2) | `feat/m2.16-nano-model-comparison` | [`8b616b54c5ea`](https://github.com/n1024829/vllm-mi250/commit/8b616b54c5eacdcebf2d50814c02743f7d8aea6f) | Parked |
| [#54](https://github.com/n1024829/vllm-mi250/pull/54) | [#3](https://github.com/n1024829/vllm-mi250/pull/3) | `feat/m2.18-nano-offline-search` | [`dce1f3129eed`](https://github.com/n1024829/vllm-mi250/commit/dce1f3129eed249350ae11f99b37c4c86d4f470a) | Parked |
| [#54](https://github.com/n1024829/vllm-mi250/pull/54) | [#10](https://github.com/n1024829/vllm-mi250/pull/10) | `perf/m2.27-nano-mxfp4-int8` | [`016853ecf43c`](https://github.com/n1024829/vllm-mi250/commit/016853ecf43ce228d3c8f69adbd850e05f89a4ca) | Parked |
| [#54](https://github.com/n1024829/vllm-mi250/pull/54) | [#20](https://github.com/n1024829/vllm-mi250/pull/20) | `feat/m2.26-nano-finalists` | [`0b5f4ee884bb`](https://github.com/n1024829/vllm-mi250/commit/0b5f4ee884bb2c2ff0f1b7005e290265cb1804b3) | Parked |
| [#54](https://github.com/n1024829/vllm-mi250/pull/54) | [#38](https://github.com/n1024829/vllm-mi250/pull/38) | `perf/m2.40-kv-scratch` | [`0c22b00fc030`](https://github.com/n1024829/vllm-mi250/commit/0c22b00fc030781c13aa2356429a46ba7db77679) | Parked |
| [#54](https://github.com/n1024829/vllm-mi250/pull/54) | [#46](https://github.com/n1024829/vllm-mi250/pull/46) | `feat/r1.15-nano-roofline` | [`a04e2b709065`](https://github.com/n1024829/vllm-mi250/commit/a04e2b709065de42a22f97451e67e96f4f5febca) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#55](https://github.com/n1024829/vllm-mi250/pull/55) | `feat/m2.42-nano-tp2-eager` | [`852e31c69344`](https://github.com/n1024829/vllm-mi250/commit/852e31c6934475e3e81a3da5fbf557a70c06d7f2) | Retained |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#14](https://github.com/n1024829/vllm-mi250/pull/14) | `feat/m2.2-long-mtp` | [`300f5225b50b`](https://github.com/n1024829/vllm-mi250/commit/300f5225b50b402c0179f07f8d91093819a6149a) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#16](https://github.com/n1024829/vllm-mi250/pull/16) | `feat/m2.29-nano-c4-graph` | [`857a5f782137`](https://github.com/n1024829/vllm-mi250/commit/857a5f78213788918b837170f646a0ae9bd7de6e) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#19](https://github.com/n1024829/vllm-mi250/pull/19) | `feat/m2.19-c4-reference` | [`4b87bdfd4573`](https://github.com/n1024829/vllm-mi250/commit/4b87bdfd4573ce739a1a53386a0afa0bef31d35e) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#21](https://github.com/n1024829/vllm-mi250/pull/21) | `feat/m2.30-graph-writer` | [`b155267da3bc`](https://github.com/n1024829/vllm-mi250/commit/b155267da3bc130c5be45118a3b835f331f1f62d) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#27](https://github.com/n1024829/vllm-mi250/pull/27) | `fix/m2.6-runner-evidence` | [`1b8fc25c3984`](https://github.com/n1024829/vllm-mi250/commit/1b8fc25c39840cbccb84f8438d4639e73a786558) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#29](https://github.com/n1024829/vllm-mi250/pull/29) | `feat/m2.33-scheduling` | [`ab8c2e4e6208`](https://github.com/n1024829/vllm-mi250/commit/ab8c2e4e620804d4b582a7d1484c6cf852403d42) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#30](https://github.com/n1024829/vllm-mi250/pull/30) | `feat/m3.2-flash-replay` | [`a6c038e43f5d`](https://github.com/n1024829/vllm-mi250/commit/a6c038e43f5d68336554bcc1fbccfbc23650465f) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#33](https://github.com/n1024829/vllm-mi250/pull/33) | `feat/m2.32-cache-budget` | [`d10183525a38`](https://github.com/n1024829/vllm-mi250/commit/d10183525a386c05b23a24395d1f9269b5913dfd) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#34](https://github.com/n1024829/vllm-mi250/pull/34) | `feat/m2.34-capture-buckets` | [`f4cf4a08e54d`](https://github.com/n1024829/vllm-mi250/commit/f4cf4a08e54db15e5433ac46bef27bbaf018f1ac) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#35](https://github.com/n1024829/vllm-mi250/pull/35) | `feat/m2.35-prefix-snapshots` | [`b89e91c3663c`](https://github.com/n1024829/vllm-mi250/commit/b89e91c3663c72b05a40ce49ae846343d3677924) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#36](https://github.com/n1024829/vllm-mi250/pull/36) | `feat/m2.36-nano-depth` | [`160122314bf3`](https://github.com/n1024829/vllm-mi250/commit/160122314bf3663130353f2d11f8add0030c50ae) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#39](https://github.com/n1024829/vllm-mi250/pull/39) | `fix/m2.29-packed-accounting` | [`023234d1a0ca`](https://github.com/n1024829/vllm-mi250/commit/023234d1a0ca08d2470addafe34bb64b64359853) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#40](https://github.com/n1024829/vllm-mi250/pull/40) | `feat/r1.17-nano-properties` | [`30e0dc836007`](https://github.com/n1024829/vllm-mi250/commit/30e0dc836007a5cb11f09a9ca525fe7dcb4ed61d) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#41](https://github.com/n1024829/vllm-mi250/pull/41) | `feat/m2.38-combinations` | [`2cea66e6ee35`](https://github.com/n1024829/vllm-mi250/commit/2cea66e6ee357e42514c5b05bb8586733691e395) | Parked |
| [#55](https://github.com/n1024829/vllm-mi250/pull/55) | [#42](https://github.com/n1024829/vllm-mi250/pull/42) | `feat/m2.1-independent-history` | [`cd1400d8c509`](https://github.com/n1024829/vllm-mi250/commit/cd1400d8c509ec3e9578d72f77d4b31dcff29ac4) | Parked |
| [#37](https://github.com/n1024829/vllm-mi250/pull/37) | [#37](https://github.com/n1024829/vllm-mi250/pull/37) | `feat/r1.14-paired-regressions` | [`613b601326aa`](https://github.com/n1024829/vllm-mi250/commit/613b601326aa0737585ddc0561f7559b94739be3) | Retained |
| [#37](https://github.com/n1024829/vllm-mi250/pull/37) | [#22](https://github.com/n1024829/vllm-mi250/pull/22) | `perf/m1.3-mini-profiling` | [`67afc435ba52`](https://github.com/n1024829/vllm-mi250/commit/67afc435ba526d72625407674eb1b3d2fa497d8e) | Included by ancestry |
| [#37](https://github.com/n1024829/vllm-mi250/pull/37) | [#44](https://github.com/n1024829/vllm-mi250/pull/44) | `feat/r1.5-common-numerics` | [`444fd91ff3c7`](https://github.com/n1024829/vllm-mi250/commit/444fd91ff3c7b6b5e1f3833589adb84cd166ea5e) | Parked |
| [#37](https://github.com/n1024829/vllm-mi250/pull/37) | [#45](https://github.com/n1024829/vllm-mi250/pull/45) | `feat/m1.8-mini-evidence` | [`8a83ec9e2202`](https://github.com/n1024829/vllm-mi250/commit/8a83ec9e2202af9d56f9c98c6e4f43a208d2c9ec) | Parked |
| [#47](https://github.com/n1024829/vllm-mi250/pull/47) | [#47](https://github.com/n1024829/vllm-mi250/pull/47) | `docs/p1.7-active-qualification` | [`ebdbbf44570c`](https://github.com/n1024829/vllm-mi250/commit/ebdbbf44570c1ec424e26b51e03c0e3e096e88a5) | Retained |

</details>

The sections below retain the detailed backlog and historical results. The active outcomes and assigned backlog above control Nano ownership. Historical PR links are evidence, not instructions to reopen work.

## D1 · Container deployment

- [x] D1.1 Select the CPU for local runtime checks and [verify Docker, Apptainer and Charliecloud](docs/research/2026-12-20-container-validation.md). GPU qualification remains separate.
- [x] D1.2 [Validate the R1.7 Docker source build and CPU tiers](docs/research/2026-12-22-docker-source.md).

## M1 · Finalise Inkling 2 Mini DSpark

- [x] M1.1 [Resolved Mini drift and verified rollback](docs/research/2026-12-22-mini-untuned-resolution.md) on MI210. Keep MI250 follow-up under M1.7 and preserve the strict 0.02 nat teacher bound.
- [ ] M1.2 Test sustained multi-turn 256K histories, long answers and independent references. Separate shared-prefix traffic. Synthetic 256K chats and shared-prefix qualification [passed on one MI210 die](docs/research/2026-12-23-mini-histories.md#mi210-qualification--24-december-2026) in jobs `12025`/`12026`; MI250 repetition remains in M1.7. Longer natural answers, natural stopping, independent full-logit agreement and answer-quality grading remain open.
- [x] M1.3 [Profile prefill and decode](https://github.com/n1024829/vllm-mi250/pull/22) at the 512 and 768 boundaries in both budget orders. [MI210 job `12189`](docs/research/2026-12-23-mini-profiling.md#mi210-qualification--25-december-2026) completed paired 512/1,024-budget profiles at 511–513 and 767–769 in both launch orders on [#37](https://github.com/n1024829/vllm-mi250/pull/37) and retained the 512-token default. No serving-default change; keep mixed INT8 KV on hold and the MI250 repeat under M1.7.
- [x] M1.4 [Retire the Mini tiled reader experiment](docs/research/2026-12-22-pr-crosswalk.md). All 112 comparisons matched, but width 16 ran at 0.50–0.75× control speed. Leave the loader and DSpark unchanged.
- [x] M1.5 [Compare greedy and probabilistic Mini DSpark](docs/research/2026-12-23-mini-sampler.md#mi210-results--24-december-2026) with frozen-prefix replay, rejection recovery and matched C1/C4 inputs. MI210 job `12019` passed sampling and recovery and both orders wrote complete reports. Order 0 failed the first-token gate. Keep greedy as in [#23](https://github.com/n1024829/vllm-mi250/pull/23). MI250 repeat remains in M1.7.
- [x] M1.6 [Qualify Mini DSpark fusion A under normal scheduling](docs/research/2026-12-23-mini-fusion.md#mi210-qualification--24-december-2026) on `perf/m1.6-mini-fusion`. MI210 job `12027` passed both orders (C1 decode +4.8%, no first-token or C2/C4 regression); fusion remains opt-in/default off and MI250 repetition remains in M1.7.
- [ ] M1.7 Repeat the Mini M1.1, M1.2, M1.5 and M1.6 device qualification on one MI250 die when the MI250 partition returns. MI210 qualification was accepted for merge; record MI250 performance and partition-specific behavior before claiming them.


## M2 · Mistral 5 Nano

- [x] M2.13 [Plan the staged MI210 qualification queue and bounded repair handoffs](docs/research/2026-12-20-mi210-qualification-queue.md).
- [x] M2.15 Rehearse independent MI210 jobs and bounded Nano-first recovery. [Paired 4K results](docs/research/2026-12-21-mi210-qualification-results.md), [follow-up plan](docs/research/2026-12-21-mi210-followup.md) and [follow-up results](docs/research/2026-12-21-mi210-followup-results.md). Both Nano repairs passed. Untuned Mini parity remains open.
- [x] M2.22 [Qualify lossless Nano W1 and W2 tiles on CPU, compile for gfx90a and one MI250 die](docs/research/2026-12-21-nano-petit-layout.md). Fixed 32/32 improved full-block and 4K prefill in both orders; single-row size remains opt-in for M2.24.
- [ ] M2.3 Prepare the opt-in TP1 4K candidate and bounded qualification run. Includes the local M2.1 reference extension and M2.2 rollback fixtures.
- [ ] M2.1 Extend independent traces past eight decisions per prompt. Isolate decay and routing differences.
- [x] M2.2 **n1024829.** [TP2 job 12211](https://github.com/n1024829/vllm-mi250/blob/51c950f6256143c2a1c8b6b3eb662632960756ab/docs/research/2026-12-25-nano-tp2.md#matched-tp2-qualification) passed the short checks and four clean shutdowns on #55. Serial depth one lost all eight matched timings. [Job 12219 with batched verification](https://github.com/n1024829/vllm-mi250/pull/55#issuecomment-8066416234) improved scored 64-output decode by 5.6–15.7% against target-only on those short workloads. [TP1 job 12217](https://github.com/n1024829/vllm-mi250/blob/51c950f6256143c2a1c8b6b3eb662632960756ab/docs/research/2026-12-25-nano-timings.md#depth-one-at-the-context-limit) improved decode on the repeating 3,968 + 128 case, with mixed elapsed times. [Natural text and code](docs/research/2026-12-25-nano-timings.md) showed prompt-dependent gains. [Integrated TP2 and rollback](docs/research/2026-12-26-nano-tp2-integrated.md) passed both orders. Keep depth one opt-in given higher TTFT.
- [x] M2.41 **Two-rank Nano expert reduction.** [MI210 job `12181`](docs/research/2026-12-24-nano-tp2-parity.md#mi210-qualification--24-december-2026) passed the standalone packed W2 parity check on two ranks for both dispatches and exact local and reduced FP32 values; merged in [#54](https://github.com/n1024829/vllm-mi250/pull/54). Standalone synthetic check only: no full-model, engine, routing, serving-default, 4K-replay or MI250 claim; evidence handed to [#55](https://github.com/n1024829/vllm-mi250/pull/55).

### Strata experiments for Nano

Use the [Strata guide](https://github.com/Niko1221/Strata/blob/main/docs/NEMOCHONK.md) to choose experiments. [Section 7B](https://github.com/Niko1221/Strata/blob/main/docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md) reports 72.32 decode tokens/s without speculation and 110.73 at MTP depth two on two RTX 3090s with CPU assistance, official BF16 + MXFP4 weights and 4,096 prompt tokens. Its [benchmark](https://github.com/Niko1221/Strata/blob/a31f10fdb4f18bf74977df2742d2ed0789386249/engine/src/nemochonk/nc_main.cpp) repeats a short passage. Treat these as external observations. Judge each change against a matched MI210 control.

Start with one MI210, one request and the ordered graph. Test single-GPU speedups before tuning TP2 throughput. Keep TP2 correctness work running independently. Use the existing [handoff](#expert-kernel-handoff) between owners. Share the exact commit, fixtures, flags and sanitised results through GitHub. Adapt kernels to gfx90a wave64. Keep each experiment opt-in and preserve [publisher precision](docs/decisions/0001-preserve-publisher-precision.md).

#### n1024829 owns runtime and speculative decoding

- [x] M2.43 **P0 · Establish comparable timings.** [MI210 job 12212](docs/research/2026-12-25-nano-timings.md) passed both orders. Extend M2.6 with short English and code, a repeated passage and independent natural prompts. Retain 4,088 + 8 for boundary checks and use 3,968 + 128 for sustained decode within 4K. Report prompt and output lengths, cache state, device prefill separately from host-inclusive TTFT, post-first-token rate and peak memory. Disable prefix reuse. A 4,096 + 128 comparison needs a larger validated context.
- [x] M2.44 **P0 · Reduce verification and rollback cost.** [TP2 job 12219](docs/research/2026-12-25-nano-tp2.md#batched-depth-one-verification) passed. [TP1 histories](docs/research/2026-12-25-nano-depth.md) passed through depth two. Keep the faster existing slot path. Extend M2.2 on #55. Reuse the existing depth-one GDP and convolution snapshots. Test a bounded on-device history for deeper batched verification. Measure snapshot copies, synchronisation and memory against the existing path. Commit only the accepted prefix. Check KV lengths, sparse index and next-token state against serial execution after rejection at each draft position, EOS, truncation and slot reuse. Prove depth one before advancing.
- [x] M2.45 **P1 · Choose draft depth from measured cost.** [Measured costs and fixed depths](docs/research/2026-12-25-nano-depth.md) support one for code and library, zero for weather. Compare fallback under M2.55. Review the [parked M2.36 work](https://github.com/n1024829/vllm-mi250/pull/36) and compare fixed depths zero, one and two with identical target kernels. Record nonterminal acceptance, committed tokens per step, draft, verify and rollback time, and net output tokens/s per workload. Use only supported depths of the official MTP head. Report any regression against target-only. Use the best fixed depth as the M2.55 control.
- [x] M2.46 **Limit host transfers.** [Both orders and head placement](docs/research/2026-12-25-nano-timings.md#transfer-and-admission-follow-up) confirmed fewer reads with less than 0.4% decode improvement. Keep the replicated head, stock sampling and default path.

#### Mobocop owns profiling, kernels and memory traffic

- [ ] M2.47 **P0 · [#87](https://github.com/n1024829/vllm-mi250/issues/87) Account for full-step latency.** [Decode job 12306](https://github.com/n1024829/vllm-mi250/pull/64#issuecomment-8080015871) returned `Missing profiled output` in every arm. The [prefill comparison](docs/research/2026-12-25-nano-prefill-comparison.md) produced no full-step profile. Reproduce the failure, add regression tests and require usable GPU traces for this outcome.
  - With speculation off, profile M2.43 prefill and decode separately for C1 and, after M2.53 isolation checks, C4. Compare ordered graph and the [merged GDP fusion](docs/research/2026-12-25-nano-decode-throughput.md) at supported settings. Report time, launches and memory traffic by projection, GDP, attention, experts and vocabulary, plus host gaps. Rank candidates by time spent per step and confirm gains in uninstrumented reruns.
  - Publish a dated report with separate prefill and steady-state decode rankings. Show milliseconds, share of step time, overlap and unattributed time. Distinguish measured traffic from estimates. Keep this item open until both phases have usable results.
  - **Choose a kernel implementation from the profile.** For the largest measured GPU cost, compare the existing path with a targeted Triton change, custom HIP or FlyDSL where supported on gfx90a. Rank options by potential end-to-end savings, implementation effort and maintenance cost. Benchmark the most promising option under its existing kernel task. If host gaps dominate, prioritise [#73](https://github.com/n1024829/vllm-mi250/issues/73).
- [ ] M2.48 **P0 · Reduce projection launches.** Test six stacked GDP inputs and five sparse-attention inputs separately. Then isolate a single-row BF16 GEMV with parallel FP32 reductions against ordered accumulation. Check intermediate outputs, recurrent state and routes. Measure end-to-end decode with each switch alone before combining winners.
- [ ] M2.49 **P0 · Stream packed experts.** Extend M2.12 and M2.24 with vectorised MXFP4 loads and in-register unpack for single-token W1 and W2. Separately test grouped BF16 matrix-core prefill with FP32 accumulation. Verify lossless codes and scales, routing, tails and skewed or disjoint expert sets. Report scratch and time for both phases.
- [ ] M2.50 **P0 · Parallelise GDP prefill.** Use the [#87](https://github.com/n1024829/vllm-mi250/issues/87) prefill breakdown to check how much time the recurrence costs relative to projections, sparse attention and host gaps. If recurrence is a leading cost, compare chunked FP32 WY Householder updates with M2.5. Check output and final recurrent state at chunk boundaries and after the first decode step. Sweep chunk size and measure TTFT, scratch and prompt rate.
- [ ] M2.51 **P1 · Reuse shared keys and values.** Extend M2.10 with tiled multi-query attention and a separate parallel top-2,048 index selection trial. Test ties, masks, mixed lengths and 2,048/2,049 positions. Verify selected indices and outputs before comparing decode latency and KV traffic.

**Acceptance for both owners.** Verify dispatch and two clean passes with exact greedy IDs and stops, chosen-token log-probability error at most 0.10 nat and the existing state and route checks. Report medians and ranges in both launch orders and verify rollback with switches cleared. Keep numerical failures diagnostic. Component gains alone cannot qualify an integrated speedup.

### Nano plugin experiments

**Use stock vLLM as the sole inference engine for deployment.** Keep scheduling, cache ownership, request lifecycle and serving in vLLM. Use the CDNA2 plugin’s model, attention and speculative decoding interfaces. External projects supply ideas and comparison data only. Do not add another backend, engine fork or request router. Keep their binaries, model conversions and dependencies out of the wheel, image, runtime and fallback paths.

The following tasks belong to the outcomes above. Keep [the same acceptance checks](#strata-experiments-for-nano) on all plugin candidates. Use the same kernel revision for speculation trials and turn speculation off for kernel comparisons. Compare against the local MI210 control. External throughput figures are hardware- and checkpoint-specific.

#### n1024829 runtime experiments

- [ ] M2.53 **P0 · Prove admission and isolation.** Reuse parked [M2.29](https://github.com/n1024829/vllm-mi250/pull/16), [M2.32](https://github.com/n1024829/vllm-mi250/blob/d10183525a386c05b23a24395d1f9269b5913dfd/docs/research/2026-12-23-nano-cache-budget.md) and [M2.33](https://github.com/n1024829/vllm-mi250/pull/29). Establish M2.19 at 4K first. Verify serial agreement, cancellation, slot reuse and mixed lengths before graph replay. At each longer length, measure the per-rank pool, recurrent state, graph and scratch costs before admitting more users. Test 262,016 + 128 per slot at 256K. Test larger limits only in isolated opt-in profiles. Preserve the existing serving defaults. If TP1 cannot fit, measure TP2 with replicated cache accounted for.
- [x] M2.54 **P0 · Cut verification bookkeeping.** Adapt upstream [GDP window grouping](https://github.com/vllm-project/vllm/pull/76066) to M2.44. Build slot offsets once per step, reuse them across compatible recurrent layers and write verification output in consumer order. Preserve per-request FP32 recurrent state. Test ragged windows, rejected drafts and reused slots against serial traces. Compare total time including copies. [Capture-stream sharing](docs/research/2026-12-25-nano-depth.md#capture-stream-slot-expansion) showed no repeatable gain. Retired.
- [x] M2.55 **P1 · Measure when to disable official MTP.** Compare the best fixed depth from M2.45 with switching to target-only when verification costs outweigh accepted tokens. Reset timing history on slot reuse. Keep the official MTP head and proposal logic unchanged. Report held-out prose, code and edits separately from repeated passages. [Adaptive fallback](docs/research/2026-12-26-nano-adaptive-depth.md) lost nine of ten elapsed comparisons. Keep fixed admission.
- [x] M2.56 **P1 · Reuse MTP metadata without changing proposals.** After depth-two rollback passes, cache only invariant page offsets within the official MTP window. Recompute query-dependent scores and sparse selections at every draft and target step. Invalidate metadata on page changes, rejection, verification or slot reuse. Require identical draft IDs, acceptance decisions and committed state against the unoptimised official path before timing. [Page offsets](docs/research/2026-12-26-nano-page-offsets.md) increased elapsed time in every pair. Retired.
- [ ] M2.65 **DEFERRED PENDING PROFILING · Eager GDN scheduler metadata.** Repeated device-to-host reads of scheduler rows across GDN layers may cause avoidable synchronisation. Introduced in `1c344ec`, the per-forward cache passed CPU validation in job 12178. GPU reuse, parity, rollback and performance were never qualified. Removed from #55 as unmeasured, with no evidence of regression. Reconsider only if [#87](https://github.com/n1024829/vllm-mi250/issues/87) (M2.47) finds material synchronisation or transfer cost on this path. Compare with the best then-qualified baseline, verify real reuse, proposals, token and score parity and rollback after rejection and slot reuse, then measure end-to-end time in both orders including all overheads.

#### Mobocop kernel experiments

- [ ] M2.57 **P0 · Overlap independent work.** Following [GCNStrata D5](https://github.com/0FL01/GCNStrata/blob/cbac5570dea893a40d602695cfc99c858a68347e/docs/goals/2026-12-18-nemo-d5-decode-gfx906.md) and [upstream proposal #77274](https://github.com/vllm-project/vllm/pull/77274), test a second HIP stream for routed experts after the shortcut read in [Nano block execution](src/vllm_cdna2/models/mistral5_nano/model.py). Overlap with GDP or attention and join before the shared and routed outputs are added. Prove scratch isolation and graph-safe dependencies. Compare serial and overlapped C1 and C4 without profiling overhead.
- [ ] M2.58 **P0 · Reduce router and residual traffic.** Test [vLLM-AMD gate projection](https://github.com/charlie12345/vLLM-AMD/blob/c52cbadc2d8bf88135db43ff71bece4f4117df37/vllm_strix/nemochonk.py) with publisher operands and FP32 accumulation. Separately test fused top-k selection from GCNStrata and a wide-residual write followed by the next normalisation; M2.63 extends the residual work to the read and normalization chains. Preserve router bias, tie order, gains and rounding. Measure each change against M2.47 before combining.
- [ ] M2.59 **P0 · Reuse expert loads across rows.** Extend M2.49 with [vLLM-AMD repeated-expert kernels](https://github.com/charlie12345/vLLM-AMD/blob/c52cbadc2d8bf88135db43ff71bece4f4117df37/csrc/kernels/mxfp4.hip) and [upstream proposal #75880](https://github.com/vllm-project/vllm/pull/75880). Load and unpack a repeated expert tile once, retaining distinct inputs and outputs. Sweep one to four rows and verification widths on recorded and disjoint routes. Measure the crossover between single-row GEMV and grouped matrix multiplication on gfx90a. Keep the old path when grouping costs more.
- [ ] M2.60 **P1 · Bound sparse prefill memory.** For M2.51, adapt [tiled sparse MQA prefill](https://github.com/charlie12345/vLLM-AMD/blob/c52cbadc2d8bf88135db43ff71bece4f4117df37/csrc/kernels/sparse_mla.hip) to wave64 with bounded index tiles. Measure scratch, spills and mask correctness at 2,048/2,049 keys and at the validated lengths in M2.53. Compare time and peak memory against the existing tiled path.
- [ ] M2.61 **P1 · Reduce TP2 overhead.** Use [upstream residual fusion](https://github.com/vllm-project/vllm/pull/76861) and its [fabric guard](https://github.com/vllm-project/vllm/pull/76948) to test combining post-collective work where the local layout allows. Keep the stock collective and reduction order. Verify both ranks and trace waits before claiming a gain.
- [ ] M2.62 **P0 · Optimise vocabulary head projection.** Under [#77](https://github.com/n1024829/vllm-mi250/issues/77), measure the vocabulary contribution in the M2.47 full-step profile. Test a cached FP32 head prepared once at load and a tiled BF16-load/FP32-accumulate projection against the current per-row tile conversion. Preserve exact greedy IDs and stops, the 0.10 nat bound, MTP verification parity, memory limits and rollback on TP1 and TP2.
- [ ] M2.63 **P0 · Fuse residual read, normalization and write chains.** Under [#78](https://github.com/n1024829/vllm-mi250/issues/78), account for the small cast, gain, stream-sum and ordered-RMS kernels in `Tables.read`, `Tables.write` and `ordered_device.rms`. Test fused residual read plus normalization, and write followed by the next normalization, separately from the M2.58 writer and router kernels. Preserve three-stream order, rounding boundaries, routes, recurrent state and slot isolation.
- [ ] M2.64 **P0 · Promote and compose the qualified decode fusions.** Follow the [staged tests](#nano-fusion-testing) in [#79](https://github.com/n1024829/vllm-mi250/issues/79). Measure the incremental and total gains, then document the supported configuration and rollback for each workload.

### AMD kernel experiments for Nano

[Review of AMD’s 13 proposals](docs/research/2026-12-26-nano-amd-cdna2.md) · Mobocop owns these experiments. Use [#87](https://github.com/n1024829/vllm-mi250/issues/87) and [#91](https://github.com/n1024829/vllm-mi250/pull/91) to prioritise the experiment addressing the largest measured cost in each phase. Follow the [plugin and parity rules](#nano-plugin-experiments). Start with one MI210, one request and speculation off.

- [ ] M2.66 **P1 · Skip W2 loads for exact zeros during decode.** Extend M2.49. Count positive BF16 zeros in the prepared expert input and estimate which packed loads can actually be avoided. If worthwhile, test a wave64 mask with no duplicate W2 bank. Preserve the four FP32 partial sums in order and fall back for unsafe scales. Compare separately with the ordered control and [#68 streaming](docs/research/2026-12-25-nano-mxfp4.md), including mask cost, peak memory and full-model tokens/s.
- [ ] M2.67 **P1 · Reuse unscaled BF16 weights across prefill rows.** Extend M2.48 beyond single-row decode. Tile the costliest eligible `ordered_mv` projection over prompt tokens with the same eight FP32 sums per output. Check 16/17 rows, full chunks and tails against the ordered path. Measure prompt time, time to first token, scratch and subsequent decode with all other kernels fixed.

Two variants fit existing tasks. Under **M2.50**, isolate fused convolution and SiLU over prefill rows while keeping the sequential GDP scan. Under **M2.63** ([#78](https://github.com/n1024829/vllm-mi250/issues/78)), test both the shortcut and attention reads from the same three residual streams in one pass. Check the two normalised outputs independently before timing prefill and decode separately.

### Nano fusion testing

Keep the original unfused ordered graph as the reference and one best verified configuration per workload. Use [#87](https://github.com/n1024829/vllm-mi250/issues/87) to rank the next changes by time spent in the full model. Reuse [job 12306](docs/research/2026-12-25-nano-decode-fusion-round-1.md) for the individual effects while the relevant code and conditions still match. Avoid testing every combination.

1. **Screen one change.** On one MI210, start with short English and code prompts, one request and speculation off. Compare convolution/SiLU plus gated RMS with the same pair plus the fused router. Resolve the relevant flag conflicts from #64 and #68 and verify actual dispatch. Keep unsupported combinations disabled.
2. **Confirm the gain.** Check parity before timing. Repeat promising pairs without profiling in both launch orders on the same build. Record medians and ranges for decode, time to first token, elapsed time and peak memory. Keep the current configuration if the improvement falls within run variation or a regression outweighs it. Add the next qualified vocabulary, residual or expert change individually.
3. **Recheck selectively.** After the first combined result, reprofile the best configuration. If expert execution now accounts for more of the step, try [MXFP4 streaming](docs/research/2026-12-25-nano-mxfp4.md) first. Revisit a marginal or slower candidate only if the bottleneck, workload or implementation changed enough to explain a different result. Run one matched comparison with and without that change. Stop if the earlier result holds. If a combination regresses, remove one suspect fusion at a time. Keep memory and correctness failures excluded until their causes are addressed.
4. **Qualify finalists.** Compare directly with the unfused reference at milestones and before promotion. Test short and 4K prompts, longer supported contexts, TP1, TP2, official MTP verification and four requests after #69 passes. Use matched controls for each mode. Require two clean passes, exact greedy IDs and stops, chosen-token log-probability error at most 0.10 nat, route and state checks, and rollback with flags cleared. Preserve publisher precision and proposal logic. Keep experiments opt-in and serving defaults unchanged until qualification.

### Next Nano GPU checks

Use M2.43 and M2.47 to compare M2.26 single-request candidates on MI210 while M2.19 establishes the four-request control.

- [x] M2.25 **Isolate the layout gain.** [Paired qualification](docs/research/2026-12-22-nano-layout-qualification.md) passed on one MI250 die, job 11900. [Fixed 32/32 tiles](docs/research/2026-12-21-nano-petit-layout.md) helped prefill but slowed single rows. [Adaptive 32/8](docs/research/2026-12-22-nano-adaptive.md) recovered single-row execution while retaining prefill and passed both orders and rollback. Compare row-major, fixed 32/32 and adaptive 32/8 on one MI250 die with identical graph and prefill settings.
  - Check full blocks and the [sealed 4K workload](docs/research/2026-12-22-qualification-inputs.md). Verify routes, slot isolation, dispatch, IDs, stops, HTTP and the 0.10 nat bound on two clean passes before timing. Report both orders, medians and ranges for first-token latency, decode and peak memory.
  - Unset the single-row option, then clear both tile settings, reloading weights and graphs at each step. Verify restored outputs and dispatch. Keep M2.22 and M2.24 opt-in. [M2.22](https://github.com/n1024829/vllm-mi250/pull/4) and [M2.24](https://github.com/n1024829/vllm-mi250/pull/6) have merged. Recheck affected integration changes.
- [ ] M2.26 **Test the [component finalists](docs/research/2026-12-21-nano-finalists.md) in the full model.** Track [#80](https://github.com/n1024829/vllm-mi250/issues/80) in [#83](https://github.com/n1024829/vllm-mi250/pull/83) for C1. Compare the shared C1 winner and both leading C4 configurations against the ordered baseline. Regenerate the offline report and review the new source hashes if the kernels change. Preserve the original report and checks. Prove four-slot capacity and an unfused reference before C4 timing. Measure single-user latency, four-user throughput and per-user tails separately.
- [ ] M2.16 **Run the [remaining kernel comparisons](https://github.com/n1024829/vllm-mi250/pull/2).** R1.9 supplies the missing inputs. Reuse the [separate convolution/SiLU and gated RMS results](docs/research/2026-12-25-nano-decode-fusion-round-1.md). Test ordered softmax and wave64 separately. Combine only passing convolution, RMS and wave64 on the same build. Check counters and rollback per switch. The [256/257 peer isolation probe](https://github.com/n1024829/vllm-mi250/pull/7#issuecomment-7982568831) passed all 16 checks in job 11902 at its tested head. Repeat after relevant integration changes.
- [ ] M2.19 **Establish [writer controls](https://github.com/n1024829/vllm-mi250/pull/19).** Check cache and scratch headroom, cancellations, mixed lengths, drain and refill with fusion off. Then proceed to M2.18 and check exact BF16 updates, route and state equality, measured dispatch, synchronisation cost and rollback to two slots. Keep graph replay and speculation off for this comparison.

### Nano 4K optimisation

- [x] M2.17 [Map Petit GEMM shapes and arithmetic to Nano TP1](docs/research/2026-12-21-nano-petit-gemm.md). Follow the lossless path in [M2.22](https://github.com/n1024829/vllm-mi250/pull/4).

- [x] M2.28 [Evaluate opt-in FP16 arithmetic for Nano MXFP4 experts](docs/research/2026-12-22-nano-mxfp4-fp16.md). Two clean component passes (job `11998`) matched the synthetic fixture exactly and the real layer-5 bank within the documented BF16-scale envelope; low-batch component timing remains slower, with a separate single-order multi-token diagnostic. Opt-in flag unchanged. Keep [publisher weights](docs/decisions/0001-preserve-publisher-precision.md) intact.

- [ ] M2.4 [Decode graphs](docs/research/2026-12-20-nano-decode-graphs.md) passed the integrated 4K run. Exercise additional length transitions, slot permutations, eviction and sustained memory use.
- [x] M2.5 [Ordered prefill](docs/research/2026-12-20-nano-prefill-4k.md) passed the integrated 4K run. [256/257 peer isolation, masks, cache and routes](docs/research/2026-12-22-nano-prefill-boundary.md) passed on one MI250 gfx90a die in job `11902` (16/16, commit `47d0dfd`), merged in [#7](https://github.com/n1024829/vllm-mi250/pull/7). Weight-free synthetic check only; no timing, full-model or combined-prefill claim. Repeat after relevant integration changes under M2.16 and [#65](https://github.com/n1024829/vllm-mi250/pull/65).
- [ ] M2.6 [Bounded performance runner](docs/research/2026-12-20-nano-performance-runner.md) ran both launch orders. Standalone fault handling remains open.
- [x] M2.7 [Screen Nano optimisations in both orders](docs/research/2026-12-20-nano-screen-mi210.md).
- [x] M2.8 [Qualify combined graph decode and prefill](docs/research/2026-12-20-nano-4k-combined.md) on the synthetic 4K boundary.
- [x] M2.14 [Compare refreshed prefill and graph replay on MI210](docs/models/mistral5-nano.md). Keep both opt-in. Long-context quality and deployment rollback remain open.

### Nano CPU workstreams

- [x] M2.20 [Screen GDP, sparse attention and packed expert projections offline](docs/research/2026-12-21-nano-kernel-search.md). The C1 and C4 shortlists supplied 24 distinct plans for M2.23.

The [CPU plan](docs/research/2026-12-20-nano-cpu-workstreams.md) covers M2.2 speculative replay and the four independent experiments below. Use separate commits on the relevant outcome branch. Keep the M2.8 qualification bundle unchanged.

- [x] M2.23 [Screen all 24 Nano finalists on MI210 and one MI250 die](docs/research/2026-12-21-nano-finalists.md). Both devices advanced 24 C1 and 20 C4 plans in component tests. Serving qualification remains open.

- [ ] M2.9 Reuse the wave64 prefill recurrence for single-token GDP decode. Compare readout, full recurrent state and slot reuse against the ordered path.
- [ ] M2.10 Fuse masked softmax for sparse attention. Preserve the ordered exponential, short-row sums and eight-lane reduction.
- [ ] M2.11 [Job 12200](docs/research/2026-12-25-nano-decode-throughput.md) qualified combined convolution/SiLU and gated RMS on short MI210 graph decode. Both flags remain off by default. [Job 12306](docs/research/2026-12-25-nano-decode-fusion-round-1.md) isolated their effects. Measure longer prompts under M2.47. Keep the intermediate rounding points.
- [x] M2.12 Test wave64 MXFP4 expert projection tiles and reuse packed weights across prefill rows routed to the same expert. Preserve route order and four-way accumulation.
  - MI210 job `12028` passed the tiled/subnormal, parity, rollback and changed-route checks; timing improved for decode8 and repeat512 in both orders but regressed for decode32, repeat17, skew32, disjoint17 and tail504, so tile16 and reuse-off defaults remain. Repeat the component qualification on one MI250 die when the MI250 partition returns; the pre-rebase `aa19d09` screen retained tile-16 ([results](docs/research/2026-12-21-mi210-followup-results.md), [current results](docs/research/2026-12-20-nano-expert-reuse.md#mi210-qualification--24-december-2026)).
- [x] M2.24 [Separate Nano W1/W2 execution widths from 32-column storage](docs/research/2026-12-22-nano-adaptive.md) after M2.22. Adaptive 32/8 passed paired 4K qualification and rollback in both orders while retaining the fixed-layout prefill gain; opt-in unchanged.

## M3 · Mistral 5 Flash

- [ ] M3.1 Validate real target histories against the CPU oracle and locked vocabulary.
  - [#12](https://github.com/n1024829/vllm-mi250/pull/12) adds [bounded target histories](docs/research/2026-12-22-flash-history.md), independent CPU checks and resumable fixtures. One four-position trace passed all 224 layer comparisons and reproduced its full manifest and BF16 hidden rows offline. M3.2 can use this private fixture. Review the limited coverage before closing M3.1. Keep serving disabled.
- [ ] M3.2 Establish memory fit, device parity and MTP acceptance before serving.

## M4 · Inkling 2 Small

- [ ] M4.1 Check TP8 placement, full expert geometry, DSpark cache and rollback.
- [ ] M4.2 Compare 256K concurrent users and validate fused reductions against the reference.

## M5 · Amazon Ergo

- [ ] M5.1 Verify exact arithmetic and route order on device against Tiny Ergo and complete layer fixtures.
- [ ] M5.2 Validate model integration before serving. Test speculation only if the publisher provides or endorses a compatible decoder.

## R1 · Migration follow-ups

- [x] R1.1 [Resolve linear settings and attention selection against the active profile](https://github.com/n1024829/vllm-mi250/pull/1). [Stock parity investigation](docs/research/2026-12-21-mini-stock-parity.md).
- [x] R1.2 Support weight-free GPU smoke checks and Python diagnostics in the container wrapper. Both modes passed the [MI210 follow-up](https://github.com/n1024829/vllm-mi250/blob/0474ed97671b15cfbc289010c85b7ca9be37a9af/docs/research/2026-12-21-mi210-followup-results.md).
- [x] R1.3 Select the exact project wheel for Docker builds even when older versions remain in dist.
- [x] R1.4 Remove obsolete blame exclusions and document how to record mechanical squash commits.
- [ ] R1.5 After M1.1 passes, remove the shared Inkling backend's dependency on Mini fusion code and consolidate equivalent FP8 and FP4 helpers in kernels/common. Preserve rounding semantics and repeat numerical and GPU parity checks before merge.
- [ ] R1.6 As M1 through M5 complete, audit probe and study imports, CLI entry points and qualification jobs against the installed wheel. Move test-only helpers to tests/helpers, retire superseded studies and group controller helpers where useful. Preserve active probes and verify the affected workflows.
- [x] R1.7 Build the Docker and Apptainer images from source inside the container, keep both recipes in parity, and document local checkpoint storage.
- [x] R1.8 [Recover per-arm ranges and medians for both launch orders](docs/research/2026-12-22-expert-screen.md) from jobs 11857 and 11858. Keep raw logs outside Git and preserve the pinned model checkouts for reproduction.
- [x] R1.9 [Make Nano qualification inputs reproducible](docs/research/2026-12-22-qualification-inputs.md) from a clean checkout. The [M2.24 run](https://github.com/n1024829/vllm-mi250/pull/6) used the sealed fixtures.
- [x] R1.20–R1.21 [Verify registry and two-rank startup on MI210](https://github.com/n1024829/vllm-mi250/pull/51). [Job 12309](docs/research/2026-12-24-tp2-spawn.md) verified rank and device mapping, communication and eight dummy tokens on two MI210s. Real-checkpoint generation remains with #55.

### vLLM release compatibility

- [ ] R1.24 **P0 · n1024829 · Compare the pinned plugin with vLLM 0.36.0 and upstream.** Run the [upgrade checks](docs/guides/vllm-upgrades.md) with `--drift` in separate checkouts. Retain the [0.35.0 lock](src/vllm_cdna2/data/runtime.lock.json) and rollback image. Check plugin registration, official MTP head identity, target-only fallback, attention metadata, packed page sizes, graph replay and Mini regressions with Mobocop. Record which local adapters can be removed after equivalent CPU, runtime and MI210 checks.
  - **Released on 25 December 2026.** [v0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) updates ROCm 10.1 images to PyTorch 2.14. Check [FP32 replay state](https://github.com/vllm-project/vllm/pull/71166) as a precision safeguard for M2.44. GDN and Nano GDP require separate state tests. Consider [ROCm HiSparse](https://github.com/vllm-project/vllm/pull/60358) for host KV staging only if M2.53 measures a capacity shortfall and vLLM exposes a compatible interface.
  - **Upstream snapshot.** The [release registry](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/registry.py) lacks the Mistral 5 target and MTP entries present in [upstream `4a12e106`](https://github.com/vllm-project/vllm/blob/4a12e106525fecb72fe8b2bf366873b105bf5caf/vllm/model_executor/models/registry.py). Compare [native Mistral 5 registration](https://github.com/vllm-project/vllm/pull/75326) and fallback dispatch with the plugin. Check for duplicate registrations with the plugin on and off. Treat [gfx942 enablement](https://github.com/vllm-project/vllm/pull/75856) and [Nano HiSparse](https://github.com/vllm-project/vllm/pull/75369) as proposals. Require gfx90a evidence. Exclude foreign runtime patches, hardware-specific launch constants and extra W8/W4 weight conversions.

## P1 · Contribution guidance

- [x] P1.1 Document [when agents must require GPU qualification before merge](AGENTS.md#gpu-qualification-before-merge).
- [x] P1.2 Document [GPU access](CONTRIBUTING.md#gpu-access) without per-run approval for project jobs on the AMD Slurm cluster.
- [x] P1.3 Document [privacy and anti-doxxing rules](AGENTS.md#privacy-and-anti-doxxing-rules).
- [x] P1.4 Reconcile the GPU results with the open workload checks and record the order of follow-up work.
- [x] P1.5 Record [Mini and Mistral 5 ownership](#mini-and-mistral-5-ownership) and the handoff from expert kernels to full-model qualification.
- [x] P1.6 Review the [historical PR crosswalk](docs/research/2026-12-22-pr-crosswalk.md) and repaired reproduction links.
- [x] P1.7 Refresh live study links after PR number reuse. Keep dated evidence and the [historical crosswalk](docs/research/2026-12-22-pr-crosswalk.md) intact. Track [controller results](https://github.com/n1024829/vllm-mi250/pull/17) separately from device qualification.
