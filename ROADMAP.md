# Roadmap

Claim a task by ID in a PR. Project GPU jobs on the AMD Slurm cluster need no per-run approval ([scope](CONTRIBUTING.md#gpu-access)); other GPU runs require separate approval. The [contribution guide](CONTRIBUTING.md) describes the ready-gpu and review requirements.

## Mini and Mistral 5 ownership

| Owner | Work | Where to start |
|---|---|---|
| [Mobocop](https://github.com/n1024829/vllm-mi250/pulls?q=is%3Apr+is%3Aopen+assignee%3AMobocop) | Mini DSpark (M1.1–M1.3) | Resolve parity in [#8](https://github.com/n1024829/vllm-mi250/pull/8) before longer histories and probabilistic drafting. |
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

- [x] M1.6 [Qualify Mini DSpark fusion A under normal scheduling](docs/research/2026-12-23-mini-fusion.md#mi210-qualification--24-december-2026) on `perf/m1.6-mini-fusion`. MI210 job `12027` passed both orders (C1 decode +4.8%, no first-token or C2/C4 regression); fusion remains opt-in/default off and MI250 repetition remains in M1.7.

- [ ] M1.1 Resolve the [reproduced Mini drift](docs/research/2026-12-22-mini-untuned.md). Isolate BF16 probability rounding at layer 0 and the previous token's convolution history at layer 5. Forced unsplit still misses decision 6. Keep default unchanged. Require matching winners and gaps strictly below 0.02 nat at all 16 decisions, then repeat isolation and [in-process switching](https://github.com/n1024829/vllm-mi250/pull/20) in both orders. Repeat BF16 control and fusion in reverse order under normal scheduling.
  - Start with the [drift tests](tests/draft_cpu/test_mini_drift.py) on `feat/m1.1-mini-dspark-parity`. Compare target-only and DSpark runs on identical prefixes. Verify rejection recovery and restore the target-only path before advancing to M1.2 and M1.3.
- [ ] M1.2 Test sustained multi-turn 256K histories, long answers and independent references. Separate shared-prefix traffic. Synthetic 256K chats and shared-prefix qualification [passed on one MI210 die](docs/research/2026-12-23-mini-histories.md#mi210-qualification--24-december-2026) in jobs `12025`/`12026`; MI250 repetition remains in M1.7. Longer natural answers, natural stopping, independent full-logit agreement and answer-quality grading remain open.
- [ ] M1.3 Recheck probabilistic drafting and frozen-prefix rollback with identical C4 work. Investigate the 768-token prefill boundary and local/full attention spills. Keep mixed INT8 KV on hold.
- [x] M1.4 [Retire the Mini tiled reader experiment](https://github.com/n1024829/vllm-mi250/pull/39#issuecomment-7943792835). All 112 comparisons matched, but width 16 ran at 0.50–0.75× control speed. Leave the loader and DSpark unchanged.
- [ ] M1.7 Repeat the Mini M1.1, M1.2, M1.5 and M1.6 device qualification on one MI250 die when the MI250 partition returns. MI210 qualification was accepted for merge; record MI250 performance and partition-specific behavior before claiming them.

- [x] M1.5 [Compare greedy and probabilistic Mini DSpark](docs/research/2026-12-23-mini-sampler.md#mi210-results--24-december-2026) with frozen-prefix replay, rejection recovery and matched C1/C4 inputs. MI210 job `12019` passed sampling/recovery and both orders wrote complete reports, but order 0 failed the first-token gate; retain greedy and change no default. MI250 repeat remains in M1.7.

## M2 · Mistral 5 Nano

- [x] M2.13 [Plan the staged MI210 qualification queue and bounded repair handoffs](docs/research/2026-12-20-mi210-qualification-queue.md).
- [x] M2.15 Rehearse independent MI210 jobs and bounded Nano-first recovery. [Paired 4K results](docs/research/2026-12-21-mi210-qualification-results.md), [follow-up plan](docs/research/2026-12-21-mi210-followup.md) and [follow-up results](docs/research/2026-12-21-mi210-followup-results.md). Both Nano repairs passed. Untuned Mini parity remains open.
- [x] M2.22 [Qualify lossless Nano W1 and W2 tiles on CPU, compile for gfx90a and one MI250 die](docs/research/2026-12-21-nano-petit-layout.md). Fixed 32/32 improved full-block and 4K prefill in both orders; single-row size remains opt-in for M2.24.
- [ ] M2.3 Prepare the opt-in TP1 4K candidate and bounded qualification run (claimed on models/nano/4k-qualification). Includes the local M2.1 reference extension and M2.2 rollback fixtures.
- [ ] M2.1 Extend independent traces past eight decisions per prompt. Isolate decay and routing differences.
- [ ] M2.2 [CPU replay is complete](docs/research/2026-12-20-nano-mtp-replay.md). Prove native rollback before depth-one MTP timing. Gate depths two and three on acceptance and speed. Verify TP2 reduction order.

### Next Nano GPU checks

Prioritise M2.25. M2.26 can start at C1 while M2.19 establishes the C4 control.

- [x] M2.25 **Isolate the layout gain.** [Paired qualification](docs/research/2026-12-22-nano-layout-qualification.md) passed on one MI250 die, job 11900. [Fixed 32/32 tiles](docs/research/2026-12-21-nano-petit-layout.md) helped prefill but slowed single rows. [Adaptive 32/8](docs/research/2026-12-22-nano-adaptive.md) recovered single-row execution while retaining prefill and passed both orders and rollback. Compare row-major, fixed 32/32 and adaptive 32/8 on one MI250 die with identical graph and prefill settings.
  - Check full blocks and the [sealed 4K workload](docs/research/2026-12-22-qualification-inputs.md). Verify routes, slot isolation, dispatch, IDs, stops, HTTP and the 0.10 nat bound on two clean passes before timing. Report both orders, medians and ranges for first-token latency, decode and peak memory.
  - Unset the single-row option, then clear both tile settings, reloading weights and graphs at each step. Verify restored outputs and dispatch. Keep M2.22 and M2.24 opt-in. Land [M2.22](https://github.com/n1024829/vllm-mi250/pull/4) first, then retarget [M2.24](https://github.com/n1024829/vllm-mi250/pull/6) to main and recheck the integration.
- [ ] M2.26 **Test the [component finalists](docs/research/2026-12-21-nano-finalists.md) in the full model.** Compare the shared C1 winner and both leading C4 configurations against the ordered baseline. Regenerate the offline report and review the new source hashes if the kernels change. Preserve the original report and checks. Prove four-slot capacity and an unfused reference before C4 timing. Measure single-user latency, four-user throughput and per-user tails separately.
- [ ] M2.16 **Run the [remaining kernel comparisons](https://github.com/n1024829/vllm-mi250/pull/30#issuecomment-7942669498).** R1.9 supplies the missing inputs. Test convolution/SiLU, gated RMS, ordered softmax and wave64 separately. Combine only passing convolution, RMS and wave64 on the same build. Check counters and rollback per switch. The [256/257 peer isolation probe](https://github.com/n1024829/vllm-mi250/pull/45) still needs gfx90a verification for M2.5.
- [ ] M2.19 **Establish [writer controls](https://github.com/n1024829/vllm-mi250/pull/31).** Check cache and scratch headroom, cancellations, mixed lengths, drain and refill with fusion off. Then proceed to M2.18 and check exact BF16 updates, route and state equality, measured dispatch, synchronisation cost and rollback to two slots. Keep graph replay and speculation off for this comparison.

### Nano 4K optimisation

- [x] M2.17 [Map Petit GEMM shapes and arithmetic to Nano TP1](docs/research/2026-12-21-nano-petit-gemm.md). Follow the lossless path in [M2.22](https://github.com/n1024829/vllm-mi250/pull/36).

- [x] M2.28 [Evaluate opt-in FP16 arithmetic for Nano MXFP4 experts](docs/research/2026-12-22-nano-mxfp4-fp16.md). Two clean component passes (job `11998`) matched the synthetic fixture exactly and the real layer-5 bank within the documented BF16-scale envelope; low-batch component timing remains slower, with a separate single-order multi-token diagnostic. Opt-in flag unchanged. Keep [publisher weights](docs/decisions/0001-preserve-publisher-precision.md) intact.

- [ ] M2.4 [Decode graphs](docs/research/2026-12-20-nano-decode-graphs.md) passed the integrated 4K run. Exercise additional length transitions, slot permutations, eviction and sustained memory use.
- [ ] M2.5 [Ordered prefill](docs/research/2026-12-20-nano-prefill-4k.md) passed the integrated 4K run. Verify [256/257 peer isolation, masks, cache and routes](docs/research/2026-12-22-nano-prefill-boundary.md) on device.
- [ ] M2.6 [Bounded performance runner](docs/research/2026-12-20-nano-performance-runner.md) ran both launch orders. Standalone fault handling remains open.
- [x] M2.7 [Screen Nano optimisations in both orders](docs/research/2026-12-20-nano-screen-mi210.md).
- [x] M2.8 [Qualify combined graph decode and prefill](docs/research/2026-12-20-nano-4k-combined.md) on the synthetic 4K boundary.
- [x] M2.14 [Compare refreshed prefill and graph replay on MI210](docs/models/mistral5-nano.md). Keep both opt-in. Long-context quality and deployment rollback remain open.

### Nano CPU workstreams

- [x] M2.20 [Screen GDP, sparse attention and packed expert projections offline](docs/research/2026-12-21-nano-kernel-search.md). The C1 and C4 shortlists supplied 24 distinct plans for M2.23.

The [CPU plan](docs/research/2026-12-20-nano-cpu-workstreams.md) covers M2.2 speculative replay and the four independent experiments below. Claim each implementation separately. Keep the M2.8 qualification bundle unchanged.

- [x] M2.23 [Screen all 24 Nano finalists on MI210 and one MI250 die](docs/research/2026-12-21-nano-finalists.md). Both devices advanced 24 C1 and 20 C4 plans in component tests. Serving qualification remains open.

- [ ] M2.9 Reuse the wave64 prefill recurrence for single-token GDP decode. Compare readout, full recurrent state and slot reuse against the ordered path.
- [ ] M2.10 Fuse masked softmax for sparse attention. Preserve the ordered exponential, short-row sums and eight-lane reduction.
- [ ] M2.11 Fuse four-tap convolution and SiLU. Evaluate gated RMS normalisation separately, retaining the intermediate rounding points.
- [x] M2.12 Test wave64 MXFP4 expert projection tiles and reuse packed weights across prefill rows routed to the same expert. Preserve route order and four-way accumulation. (claimed on perf/m2.12-nano-expert-reuse)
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
- [ ] M5.2 Validate model integration and speculative decoding before serving.

## R1 · Migration follow-ups

- [ ] R1.1 Fix stale linear settings and attention selection when switching profiles. Check both orders on CPU and qualify both paths on gfx90a before merge. [Stock parity investigation](docs/research/2026-12-21-mini-stock-parity.md).
- [x] R1.2 Support weight-free GPU smoke checks and Python diagnostics in the container wrapper. Both modes passed the [MI210 follow-up](https://github.com/n1024829/vllm-mi250/blob/0474ed97671b15cfbc289010c85b7ca9be37a9af/docs/research/2026-12-21-mi210-followup-results.md).
- [x] R1.3 Select the exact project wheel for Docker builds even when older versions remain in dist.
- [x] R1.4 Remove obsolete blame exclusions and document how to record mechanical squash commits.
- [ ] R1.5 After M1.1 passes, remove the shared Inkling backend's dependency on Mini fusion code and consolidate equivalent FP8 and FP4 helpers in kernels/common. Preserve rounding semantics and repeat numerical and GPU parity checks before merge.
- [ ] R1.6 As M1 through M5 complete, audit probe and study imports, CLI entry points and qualification jobs against the installed wheel. Move test-only helpers to tests/helpers, retire superseded studies and group controller helpers where useful. Preserve active probes and verify the affected workflows.
- [x] R1.7 Build the Docker and Apptainer images from source inside the container, keep both recipes in parity, and document local checkpoint storage.
- [x] R1.8 [Recover per-arm ranges and medians for both launch orders](docs/research/2026-12-22-expert-screen.md) from jobs 11857 and 11858. Keep raw logs outside Git and preserve the pinned model checkouts for reproduction.
- [x] R1.9 [Make Nano qualification inputs reproducible](docs/research/2026-12-22-qualification-inputs.md) from a clean checkout. The [M2.24 run](https://github.com/n1024829/vllm-mi250/pull/40#issuecomment-7944596930) used the sealed fixtures.

## P1 · Contribution guidance

- [x] P1.1 Document [when agents must require GPU qualification before merge](AGENTS.md#gpu-qualification-before-merge).
- [x] P1.2 Document [GPU access](CONTRIBUTING.md#gpu-access) without per-run approval for project jobs on the AMD Slurm cluster.
- [x] P1.3 Document [privacy and anti-doxxing rules](AGENTS.md#privacy-and-anti-doxxing-rules).
- [x] P1.4 Reconcile the GPU results with the open workload checks and record the order of follow-up work.
- [x] P1.5 Record [Mini and Mistral 5 ownership](#mini-and-mistral-5-ownership) and the handoff from expert kernels to full-model qualification.
- [x] P1.6 Review the [historical PR crosswalk](docs/research/2026-12-22-pr-crosswalk.md) and repaired reproduction links.
