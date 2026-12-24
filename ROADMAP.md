# Roadmap

Claim a task by ID in a PR. Project GPU jobs on the AMD Slurm cluster need no per-run approval ([scope](CONTRIBUTING.md#gpu-access)); other GPU runs require separate approval. The [contribution guide](CONTRIBUTING.md) describes the ready-gpu and review requirements.

## Mini and Mistral 5 ownership

| Owner | Work | Where to start |
|---|---|---|
| [Mobocop](https://github.com/n1024829/vllm-mi250/pulls?q=is%3Apr+is%3Aopen+assignee%3AMobocop) | Mini DSpark (M1.1–M1.3) | [M1.1](https://github.com/n1024829/vllm-mi250/pull/8) merged. Keep the MI210 results separate from the remaining MI250 repeats. |
| Mobocop | Nano MXFP4 arithmetic and expert tests | Keep [INT8 M2.27](https://github.com/n1024829/vllm-mi250/pull/10) and [FP16 M2.28](https://github.com/n1024829/vllm-mi250/pull/9) on separate branches. Compare both with the same ordered reference. |
| Mobocop | Expert layouts, reuse and projection benchmarks | Compare [fixed M2.22](https://github.com/n1024829/vllm-mi250/pull/4) and [adaptive M2.24](https://github.com/n1024829/vllm-mi250/pull/6) via [M2.25](https://github.com/n1024829/vllm-mi250/pull/11). Own [R1.8](https://github.com/n1024829/vllm-mi250/pull/5) and M2.12. |
| [n1024829](https://github.com/n1024829/vllm-mi250/pulls?q=is%3Apr+is%3Aopen+assignee%3An1024829) | Nano graph replay, scheduling and concurrency | Start with M2.29 on `feat/m2.29-nano-c4-graph`. Check four live requests, cancellation, refill and rollback to two slots before four-user timing. |
| n1024829 | Nano recurrence, attention and prefill | Use [M2.16](https://github.com/n1024829/vllm-mi250/pull/2) for wave64 GDP, sparse softmax, convolution/SiLU and gated RMS (M2.9–M2.11). Verify [prefill isolation](https://github.com/n1024829/vllm-mi250/pull/7). |
| n1024829 | Nano writer fusion and full-model integration | Establish M2.19 controls before [M2.18](https://github.com/n1024829/vllm-mi250/pull/3). Use M2.26 to compare passing candidates at one and four users. |
| n1024829 | Mistral 5 Flash and speculative decoding | Validate [Flash target histories](https://github.com/n1024829/vllm-mi250/pull/12) before Flash MTP. Prove [Nano rollback](https://github.com/n1024829/vllm-mi250/pull/14) before depth-one timing. |

### Expert kernel handoff

- Mobocop owns the W1/W2 kernels, packing, scales and component tests. Keep [publisher weights](docs/decisions/0001-preserve-publisher-precision.md) intact. Use the same inputs, routes, layout and shapes for both compute paths. Test layout changes separately.
- n1024829 owns model dispatch, graph capture and end-to-end qualification. Keep the expert path fixed while measuring other optimisations.
- Agree on tensor shapes, dtypes, routing order, scratch space and flags in the affected PRs before changing a shared interface. Share the candidate commit, fixture IDs, parity results, timings and rollback instructions before integration. Keep experimental paths opt-in.

## D1 · Container deployment

- [x] D1.1 Select the CPU for local runtime checks and [verify Docker, Apptainer and Charliecloud](docs/research/2026-12-20-container-validation.md). GPU qualification remains separate.
- [x] D1.2 [Validate the R1.7 Docker source build and CPU tiers](docs/research/2026-12-22-docker-source.md).

## M1 · Finalise Inkling 2 Mini DSpark

- [x] M1.1 [Resolved Mini drift and verified rollback](docs/research/2026-12-22-mini-untuned-resolution.md) on MI210. Keep MI250 follow-up under M1.7 and preserve the strict 0.02 nat teacher bound.
- [ ] M1.2 Test sustained multi-turn 256K histories, long answers and independent references. Separate shared-prefix traffic. Synthetic 256K chats and shared-prefix qualification [passed on one MI210 die](docs/research/2026-12-23-mini-histories.md#mi210-qualification--24-december-2026) in jobs `12025`/`12026`; MI250 repetition remains in M1.7. Longer natural answers, natural stopping, independent full-logit agreement and answer-quality grading remain open.
- [ ] M1.3 [Profile prefill and decode](https://github.com/n1024829/vllm-mi250/pull/22) at the 512 and 768 boundaries in both budget orders. [Run with the M1.1 fix and replay paired evidence](https://github.com/n1024829/vllm-mi250/pull/37). Keep mixed INT8 KV on hold.
- [x] M1.4 [Retire the Mini tiled reader experiment](docs/research/2026-12-22-pr-crosswalk.md). All 112 comparisons matched, but width 16 ran at 0.50–0.75× control speed. Leave the loader and DSpark unchanged.
- [x] M1.5 [Compare greedy and probabilistic Mini DSpark](docs/research/2026-12-23-mini-sampler.md#mi210-results--24-december-2026) with frozen-prefix replay, rejection recovery and matched C1/C4 inputs. MI210 job `12019` passed sampling and recovery and both orders wrote complete reports. Order 0 failed the first-token gate. Keep greedy as in [#23](https://github.com/n1024829/vllm-mi250/pull/23). MI250 repeat remains in M1.7.
- [x] M1.6 [Qualify Mini DSpark fusion A under normal scheduling](docs/research/2026-12-23-mini-fusion.md#mi210-qualification--24-december-2026) on `perf/m1.6-mini-fusion`. MI210 job `12027` passed both orders (C1 decode +4.8%, no first-token or C2/C4 regression); fusion remains opt-in/default off and MI250 repetition remains in M1.7.
- [ ] M1.7 Repeat the Mini M1.1, M1.2, M1.5 and M1.6 device qualification on one MI250 die when the MI250 partition returns. MI210 qualification was accepted for merge; record MI250 performance and partition-specific behavior before claiming them.
- [x] M1.8 [Audit Mini paired cohorts, memory samples and history continuations offline](docs/research/2026-12-23-mini-evidence.md). Keep serving decisions and device qualification with the originating studies.


## M2 · Mistral 5 Nano

- [x] M2.13 [Plan the staged MI210 qualification queue and bounded repair handoffs](docs/research/2026-12-20-mi210-qualification-queue.md).
- [x] M2.15 Rehearse independent MI210 jobs and bounded Nano-first recovery. [Paired 4K results](docs/research/2026-12-21-mi210-qualification-results.md), [follow-up plan](docs/research/2026-12-21-mi210-followup.md) and [follow-up results](docs/research/2026-12-21-mi210-followup-results.md). Both Nano repairs passed. Untuned Mini parity remains open.
- [x] M2.22 [Qualify lossless Nano W1 and W2 tiles on CPU, compile for gfx90a and one MI250 die](docs/research/2026-12-21-nano-petit-layout.md). Fixed 32/32 improved full-block and 4K prefill in both orders; single-row size remains opt-in for M2.24.
- [ ] M2.3 Prepare the opt-in TP1 4K candidate and bounded qualification run (claimed on models/nano/4k-qualification). Includes the local M2.1 reference extension and M2.2 rollback fixtures.
- [x] M2.32 [Budget packed Nano pages, recurrent slots and long-context cache growth](docs/research/2026-12-23-nano-cache-budget.md) offline. Verify the actual allocation on each candidate wheel before timing.
- [ ] M2.1 Extend independent traces past eight decisions per prompt. Isolate decay and routing differences.
  - n1024829 · [Audit the 64-decision histories](docs/research/2026-12-23-nano-history-audit.md) with independent FP64 scoring and compare first layer changes across two private serial traces.
- [ ] M2.2 [CPU replay is complete](docs/research/2026-12-20-nano-mtp-replay.md). Prove native rollback before depth-one MTP timing. Gate depths two and three on acceptance and speed. Verify TP2 reduction order.
- [ ] M2.36 n1024829 · [Simulate adaptive MTP depth](docs/research/2026-12-23-nano-mtp-depth.md) with sealed histories and batch costs. Preserve M2.2 depth-one and graph restrictions on hardware.

### Next Nano GPU checks

Prioritise M2.25. M2.26 can start at C1. Hold all C4 performance testing until M2.29 passes correctness and isolation on device.

- [ ] M2.29 **Qualify [four-slot graph decode](docs/research/2026-12-22-nano-c4-graph.md).** Claimed on feat/m2.29-nano-c4-graph. Prove body and vocabulary replay with four live requests, mixed lengths, cancellation, drain, refill and rollback. Require graph replay in both arms of subsequent C4 decode comparisons. The [extended campaign](docs/research/2026-12-22-nano-c4-campaign.md) also exercises M2.4. Both await MI250 evidence.
  - [Packed cache accounting](docs/research/2026-12-23-nano-c4-accounting.md) distinguishes logical views from shared storage. Confirm the actual backing allocation on a fresh campaign before relying on memory headroom.

- [x] M2.25 **Isolate the layout gain.** [Paired qualification](docs/research/2026-12-22-nano-layout-qualification.md) passed on one MI250 die, job 11900. [Fixed 32/32 tiles](docs/research/2026-12-21-nano-petit-layout.md) helped prefill but slowed single rows. [Adaptive 32/8](docs/research/2026-12-22-nano-adaptive.md) recovered single-row execution while retaining prefill and passed both orders and rollback. Compare row-major, fixed 32/32 and adaptive 32/8 on one MI250 die with identical graph and prefill settings.
  - Check full blocks and the [sealed 4K workload](docs/research/2026-12-22-qualification-inputs.md). Verify routes, slot isolation, dispatch, IDs, stops, HTTP and the 0.10 nat bound on two clean passes before timing. Report both orders, medians and ranges for first-token latency, decode and peak memory.
  - Unset the single-row option, then clear both tile settings, reloading weights and graphs at each step. Verify restored outputs and dispatch. Keep M2.22 and M2.24 opt-in. [M2.22](https://github.com/n1024829/vllm-mi250/pull/4) and [M2.24](https://github.com/n1024829/vllm-mi250/pull/6) have merged. Recheck affected integration changes.
- [ ] M2.26 **Test the [component finalists](docs/research/2026-12-21-nano-finalists.md) in the full model.** Compare the shared C1 winner and both leading C4 configurations against the ordered baseline. Regenerate the offline report and review the new source hashes if the kernels change. Preserve the original report and checks. Prove four-slot capacity and an unfused reference before C4 timing. Measure single-user latency, four-user throughput and per-user tails separately.
- [ ] M2.16 **Run the [remaining kernel comparisons](https://github.com/n1024829/vllm-mi250/pull/2).** R1.9 supplies the missing inputs. Test convolution/SiLU, gated RMS, ordered softmax and wave64 separately. Combine only passing convolution, RMS and wave64 on the same build. Check counters and rollback per switch. The [256/257 peer isolation probe](https://github.com/n1024829/vllm-mi250/pull/7#issuecomment-7982568831) passed all 16 checks in job 11902 at its tested head. Repeat after relevant integration changes.
- [ ] M2.19 **Establish [writer controls](https://github.com/n1024829/vllm-mi250/pull/19).** Check cache and scratch headroom, cancellations, mixed lengths, drain and refill with fusion off. Keep speculation off. Before timing M2.18 at C4, integrate writer selection with M2.29 graph capture and check exact BF16 updates, route and state equality, measured dispatch and rollback to two slots.

### Nano 4K optimisation

- [x] M2.17 [Map Petit GEMM shapes and arithmetic to Nano TP1](docs/research/2026-12-21-nano-petit-gemm.md). Follow the lossless path in [M2.22](https://github.com/n1024829/vllm-mi250/pull/4).

- [x] M2.28 [Evaluate opt-in FP16 arithmetic for Nano MXFP4 experts](docs/research/2026-12-22-nano-mxfp4-fp16.md). Two clean component passes (job `11998`) matched the synthetic fixture exactly and the real layer-5 bank within the documented BF16-scale envelope; low-batch component timing remains slower, with a separate single-order multi-token diagnostic. Opt-in flag unchanged. Keep [publisher weights](docs/decisions/0001-preserve-publisher-precision.md) intact.

- [ ] M2.4 [Decode graphs](docs/research/2026-12-20-nano-decode-graphs.md) passed the integrated 4K run. Exercise additional length transitions, slot permutations, eviction and sustained memory use.
- [ ] M2.38 Use [matched plans](docs/research/2026-12-23-nano-combinations.md) to isolate layout, kernel, writer, graph and MTP switches on sealed builds. Require new device evidence before combining results.
- [ ] M2.5 [Ordered prefill](docs/research/2026-12-20-nano-prefill-4k.md) passed the integrated 4K run. Check the 256/257 boundary, masks, cache and routes on device.
- [ ] M2.6 [Bounded performance runner](docs/research/2026-12-20-nano-performance-runner.md) ran both launch orders. Recheck post-rejection HTTP recovery and strict result validation on a fresh build before relying on new qualification reports.
- [x] M2.7 [Screen Nano optimisations in both orders](docs/research/2026-12-20-nano-screen-mi210.md).
- [x] M2.8 [Qualify combined graph decode and prefill](docs/research/2026-12-20-nano-4k-combined.md) on the synthetic 4K boundary.
- [x] M2.14 [Compare refreshed prefill and graph replay on MI210](docs/models/mistral5-nano.md). Keep both opt-in. Long-context quality and deployment rollback remain open.
- [x] M2.33 [Simulate Nano continuous batching and prefill chunk policies](docs/research/2026-12-23-nano-schedule.md) across cancellation, refill and slot permutations. Keep device validation with M2.29 and M2.19.

### Nano CPU workstreams

- [x] M2.20 [Screen GDP, sparse attention and packed expert projections offline](docs/research/2026-12-21-nano-kernel-search.md). The C1 and C4 shortlists supplied 24 distinct plans for M2.23.
- [x] M2.35 [Verify synthetic Nano prefix snapshots and isolated continuation](docs/research/2026-12-23-nano-prefix.md) on CPU. Keep runtime prefix caching disabled.

The [CPU plan](docs/research/2026-12-20-nano-cpu-workstreams.md) covers M2.2 speculative replay and the four independent experiments below. Claim each implementation separately. Keep the M2.8 qualification bundle unchanged.

- [x] M2.23 [Screen all 24 Nano finalists on MI210 and one MI250 die](docs/research/2026-12-21-nano-finalists.md). Both devices advanced 24 C1 and 20 C4 plans in component tests. Serving qualification remains open.
- [x] M2.34 [Screen Nano decode graph widths offline](docs/research/2026-12-23-nano-capture-plan.md). Keep the current residency policy pending device evidence.

- [ ] M2.9 Reuse the wave64 prefill recurrence for single-token GDP decode. Compare readout, full recurrent state and slot reuse against the ordered path.
- [ ] M2.10 Fuse masked softmax for sparse attention. Preserve the ordered exponential, short-row sums and eight-lane reduction.
- [ ] M2.40 [Screen reusable Nano KV expansion scratch](docs/research/2026-12-23-nano-kv-scratch.md) on gfx90a before considering ordered attention integration. CPU parity and synthetic component timings only.
- [ ] M2.11 Fuse four-tap convolution and SiLU. Evaluate gated RMS normalisation separately, retaining the intermediate rounding points.
- [ ] R1.17 n1024829 · Check [seeded Nano numerical properties](tests/draft_cpu/test_nano_properties.py) against independent scalar rounding, dense GDP transforms and masked sparse controls. Keep the device gates for M2.16 and M2.18.
- [x] M2.12 Test wave64 MXFP4 expert projection tiles and reuse packed weights across prefill rows routed to the same expert. Preserve route order and four-way accumulation. (claimed on perf/m2.12-nano-expert-reuse)
  - MI210 job `12028` passed the tiled/subnormal, parity, rollback and changed-route checks; timing improved for decode8 and repeat512 in both orders but regressed for decode32, repeat17, skew32, disjoint17 and tail504, so tile16 and reuse-off defaults remain. Repeat the component qualification on one MI250 die when the MI250 partition returns; the pre-rebase `aa19d09` screen retained tile-16 ([results](docs/research/2026-12-21-mi210-followup-results.md), [current results](docs/research/2026-12-20-nano-expert-reuse.md#mi210-qualification--24-december-2026)).
- [x] M2.24 [Separate Nano W1/W2 execution widths from 32-column storage](docs/research/2026-12-22-nano-adaptive.md) after M2.22. Adaptive 32/8 passed paired 4K qualification and rollback in both orders while retaining the fixed-layout prefill gain; opt-in unchanged.

## M3 · Mistral 5 Flash

- [ ] M3.1 Review [Flash target history evidence](https://github.com/n1024829/vllm-mi250/pull/12) against the CPU oracle and locked vocabulary. This does not qualify serving.
- [ ] M3.2 Establish memory fit, device parity and MTP acceptance before serving.
  - n1024829 · [Offline draft replay](docs/research/2026-12-23-flash-replay.md) checks the M3.1 handoff against two CPU draft paths and budgets TP8 memory for private requests. Keep Flash disabled pending real replay and device checks.

## M4 · Inkling 2 Small

- [ ] M4.1 Check TP8 placement, full expert geometry, DSpark cache and rollback.
- [ ] M4.2 Compare 256K concurrent users and validate fused reductions against the reference.

## M5 · Amazon Ergo

- [ ] M5.1 Verify exact arithmetic and route order on device against Tiny Ergo and complete layer fixtures.
- [ ] M5.2 Validate model integration and speculative decoding before serving.

## R1 · Migration follow-ups

- [ ] R1.13 [Rehearse Nano dependencies, partition limits and interrupted launches offline](docs/guides/pr-night.md#simulate-the-campaign-offline) on `feat/r1.13-offline-campaign`. Derive the dependency graph from the same pinned plan as submission. Never use a simulation as qualification evidence.

- [ ] R1.12 [Bind cross-PR qualification to the producing kit and verified parent results](docs/guides/pr-night.md#verify-the-evidence-chain) on `fix/r1.12-nano-receipts`, stacked on R1.10. Check the controller offline and leave submitted revisions intact.

- [ ] R1.10 Run [draft PR checks](docs/guides/pr-night.md) with OpenCode and Slurm (claimed on feat/r1.10-slurm-controller). [CPU checks](docs/research/2026-12-22-pr-night-controller.md) cover assignment changes, execution evidence and cancellation. [CDNA 2 results](docs/research/2026-12-23-pr-night-scheduling.md) cover single-GPU routing. Verify repair publication and two-rank execution before relying on them.
- [x] R1.1 [Resolve linear settings and attention selection against the active profile](https://github.com/n1024829/vllm-mi250/pull/1). [Stock parity investigation](docs/research/2026-12-21-mini-stock-parity.md).
- [x] R1.2 Support weight-free GPU smoke checks and Python diagnostics in the container wrapper. Both modes passed the [MI210 follow-up](https://github.com/n1024829/vllm-mi250/blob/0474ed97671b15cfbc289010c85b7ca9be37a9af/docs/research/2026-12-21-mi210-followup-results.md).
- [ ] R1.11 [Classify Slurm failures offline](docs/research/2026-12-23-nano-failures.md) on `feat/r1.11-diagnostics`. Check private evidence for jobs 11988 and 11989 before any retry. Keep diagnostics separate from qualification.
- [x] R1.3 Select the exact project wheel for Docker builds even when older versions remain in dist.
- [ ] R1.14 Run both M1.3 budget orders on the parity build. Rebuild the [Mini profiling](docs/research/2026-12-23-mini-profiling.md) evidence and flag paired regressions before considering a scheduler budget change.
- [x] R1.4 Remove obsolete blame exclusions and document how to record mechanical squash commits.
- [ ] R1.5 With M1.1 merged, remove the shared Inkling backend's dependency on Mini fusion code and consolidate equivalent FP8 and FP4 helpers in kernels/common. Preserve rounding semantics and repeat numerical and GPU parity checks before merge. [Draft extraction and pending device checks](docs/research/2026-12-23-inkling-common.md) on `feat/r1.5-common-numerics`.
- [ ] R1.6 As M1 through M5 complete, audit probe and study imports, CLI entry points and qualification jobs against the installed wheel. Move test-only helpers to tests/helpers, retire superseded studies and group controller helpers where useful. Preserve active probes and verify the affected workflows.
  - [Bare wheel checks](.github/check_imports.py) cover the console entry point, top-level controllers and Nano qualification imports.
- [x] R1.7 Build the Docker and Apptainer images from source inside the container, keep both recipes in parity, and document local checkpoint storage.
- [ ] R1.15 Check [Nano decode and TP2 estimates](docs/research/2026-12-23-nano-roofline.md) against held-out device widths before using predictions for M2.37.
- [x] R1.8 [Recover per-arm ranges and medians for both launch orders](docs/research/2026-12-22-expert-screen.md) from jobs 11857 and 11858. Keep raw logs outside Git and preserve the pinned model checkouts for reproduction.
- [x] R1.9 [Make Nano qualification inputs reproducible](docs/research/2026-12-22-qualification-inputs.md) from a clean checkout. The [M2.24 run](https://github.com/n1024829/vllm-mi250/pull/6) used the sealed fixtures.


## P1 · Contribution guidance

- [x] P1.1 Document [when agents must require GPU qualification before merge](AGENTS.md#gpu-qualification-before-merge).
- [x] P1.2 Document [GPU access](CONTRIBUTING.md#gpu-access) without per-run approval for project jobs on the AMD Slurm cluster.
- [x] P1.3 Document [privacy and anti-doxxing rules](AGENTS.md#privacy-and-anti-doxxing-rules).
- [x] P1.4 Reconcile the GPU results with the open workload checks and record the order of follow-up work.
- [x] P1.5 Record [Mini and Mistral 5 ownership](#mini-and-mistral-5-ownership) and the handoff from expert kernels to full-model qualification.
- [x] P1.6 Review the [historical PR crosswalk](docs/research/2026-12-22-pr-crosswalk.md) and repaired reproduction links.
- [x] P1.7 Refresh live study links after PR number reuse. Keep dated evidence and the [historical crosswalk](docs/research/2026-12-22-pr-crosswalk.md) intact. Track [controller results](https://github.com/n1024829/vllm-mi250/pull/17) separately from device qualification.
