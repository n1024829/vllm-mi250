# Roadmap

Claim a task by ID in a PR. Project GPU jobs on the AMD Slurm cluster need no per-run approval ([scope](CONTRIBUTING.md#gpu-access)); other GPU runs require separate approval. The [contribution guide](CONTRIBUTING.md) describes the ready-gpu and review requirements.

## D1 · Container deployment

- [x] D1.1 Select the CPU for local runtime checks and [verify Docker, Apptainer and Charliecloud](docs/research/2026-12-20-container-validation.md). GPU qualification remains separate.
- [x] D1.2 [Validate the R1.7 Docker source build and CPU tiers](docs/research/2026-12-22-docker-source.md).

## M1 · Finalise Inkling 2 Mini DSpark

- [ ] M1.1 Resolve the [reproduced Mini drift](docs/research/2026-12-22-mini-untuned.md). Isolate BF16 probability rounding at layer 0 and the previous token's convolution history at layer 5. Forced unsplit still misses decision 6. Keep default unchanged. Require matching winners and gaps strictly below 0.02 nat at all 16 decisions, then repeat isolation and [in-process switching](https://github.com/n1024829/vllm-mi250/pull/20) in both orders. Repeat BF16 control and fusion in reverse order under normal scheduling.
- [ ] M1.2 Test sustained multi-turn 256K histories, long answers and independent references. Separate shared-prefix traffic. Verify one MI250 die before measuring both.
- [ ] M1.3 Recheck probabilistic drafting and frozen-prefix rollback with identical C4 work. Investigate the 768-token prefill boundary and local/full attention spills. Keep mixed INT8 KV on hold.
- [x] M1.4 [Retire the Mini tiled reader experiment](https://github.com/n1024829/vllm-mi250/pull/39#issuecomment-7943792835). All 112 comparisons matched, but width 16 ran at 0.50–0.75× control speed. Leave the loader and DSpark unchanged.

## M2 · Mistral 5 Nano

- [x] M2.13 [Plan the staged MI210 qualification queue and bounded repair handoffs](docs/research/2026-12-20-mi210-qualification-queue.md).
- [x] M2.15 Rehearse independent MI210 jobs and bounded Nano-first recovery. [Paired 4K results](docs/research/2026-12-21-mi210-qualification-results.md), [follow-up plan](docs/research/2026-12-21-mi210-followup.md) and [follow-up results](docs/research/2026-12-21-mi210-followup-results.md). Both Nano repairs passed. Untuned Mini parity remains open.
- [x] M2.22 [Qualify lossless Nano W1 and W2 tiles on CPU, compile for gfx90a and one MI250 die](docs/research/2026-12-21-nano-petit-layout.md). Fixed 32/32 improved full-block and 4K prefill in both orders; single-row size remains opt-in for M2.24.
- [ ] M2.3 Prepare the opt-in TP1 4K candidate and bounded qualification run (claimed on models/nano/4k-qualification). Includes the local M2.1 reference extension and M2.2 rollback fixtures.
- [ ] M2.1 Extend independent traces past eight decisions per prompt. Isolate decay and routing differences.
- [ ] M2.2 [CPU replay is complete](docs/research/2026-12-20-nano-mtp-replay.md). Prove native rollback before depth-one MTP timing. Gate depths two and three on acceptance and speed. Verify TP2 reduction order.

### Next Nano GPU checks

Prioritise M2.25. M2.26 can start at C1. Hold all C4 performance testing until M2.29 passes correctness and isolation on device.

- [ ] M2.29 **Qualify [four-slot graph decode](docs/research/2026-12-22-nano-c4-graph.md).** Claimed on feat/m2.29-nano-c4-graph. Prove body and vocabulary replay with four live requests, mixed lengths, cancellation, drain, refill and rollback. Require graph replay in both arms of subsequent C4 decode comparisons. The [extended campaign](docs/research/2026-12-22-nano-c4-campaign.md) also exercises M2.4. Both await MI250 evidence.

- [x] M2.25 **Isolate the layout gain.** [Paired qualification](docs/research/2026-12-22-nano-layout-qualification.md) passed on one MI250 die, job 11900. [Fixed 32/32 tiles](docs/research/2026-12-21-nano-petit-layout.md) helped prefill but slowed single rows. [Adaptive 32/8](docs/research/2026-12-22-nano-adaptive.md) recovered single-row execution while retaining prefill and passed both orders and rollback. Compare row-major, fixed 32/32 and adaptive 32/8 on one MI250 die with identical graph and prefill settings.
  - Check full blocks and the [sealed 4K workload](docs/research/2026-12-22-qualification-inputs.md). Verify routes, slot isolation, dispatch, IDs, stops, HTTP and the 0.10 nat bound on two clean passes before timing. Report both orders, medians and ranges for first-token latency, decode and peak memory.
  - Unset the single-row option, then clear both tile settings, reloading weights and graphs at each step. Verify restored outputs and dispatch. Keep M2.22 and M2.24 opt-in. Land [M2.22](https://github.com/n1024829/vllm-mi250/pull/4) first, then retarget [M2.24](https://github.com/n1024829/vllm-mi250/pull/6) to main and recheck the integration.
- [ ] M2.26 **Test the [component finalists](docs/research/2026-12-21-nano-finalists.md) in the full model.** Compare the shared C1 winner and both leading C4 configurations against the ordered baseline. Regenerate the offline report and review the new source hashes if the kernels change. Preserve the original report and checks. Prove four-slot capacity and an unfused reference before C4 timing. Measure single-user latency, four-user throughput and per-user tails separately.
- [ ] M2.16 **Run the [remaining kernel comparisons](https://github.com/n1024829/vllm-mi250/pull/30#issuecomment-7942669498).** R1.9 supplies the missing inputs. Test convolution/SiLU, gated RMS, ordered softmax and wave64 separately. Combine only passing convolution, RMS and wave64 on the same build. Check counters and rollback per switch. The [256/257 peer isolation probe](https://github.com/n1024829/vllm-mi250/pull/45) still needs gfx90a verification for M2.5.
- [ ] M2.19 **Establish [unfused controls](docs/research/2026-12-22-nano-c4-reference.md) for [writer fusion](https://github.com/n1024829/vllm-mi250/pull/3).** Claimed on feat/m2.19-c4-reference after M2.29. Check cache and scratch headroom, cancellations, mixed lengths, drain and refill with fusion off. Keep speculation off. Before timing M2.18 at C4, integrate writer selection with M2.29 graph capture and check exact BF16 updates, route and state equality, measured dispatch and rollback to two slots.

### Nano 4K optimisation

- [x] M2.17 [Map Petit GEMM shapes and arithmetic to Nano TP1](docs/research/2026-12-21-nano-petit-gemm.md). Follow the lossless path in [M2.22](https://github.com/n1024829/vllm-mi250/pull/36).

- [ ] M2.4 [Decode graphs](docs/research/2026-12-20-nano-decode-graphs.md) passed the integrated 4K run. Exercise additional length transitions, slot permutations, eviction and sustained memory use.
- [ ] M2.5 [Ordered prefill](docs/research/2026-12-20-nano-prefill-4k.md) passed the integrated 4K run. Check the 256/257 boundary, masks, cache and routes on device.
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
- [ ] M2.12 Test wave64 MXFP4 expert projection tiles and reuse packed weights across prefill rows routed to the same expert. Preserve route order and four-way accumulation.
- [x] M2.24 [Separate Nano W1/W2 execution widths from 32-column storage](docs/research/2026-12-22-nano-adaptive.md) after M2.22. Adaptive 32/8 passed paired 4K qualification and rollback in both orders while retaining the fixed-layout prefill gain; opt-in unchanged.

### Nano writer search

- [ ] M2.18 [Build the offline optimisation framework](docs/research/2026-12-21-nano-offline-search.md) with independent C1 and C4 shortlists and opt-in adaptive residual fusion through the plugin (claimed on feat/m2.18-nano-offline-search).
- [ ] M2.30 [Qualify the graph writer](docs/research/2026-12-22-nano-graph-writer.md) on feat/m2.30-graph-writer. Keep M2.18 eager diagnostics and M2.29 unfused graphs independent. Require M2.19 and M2.29 before C4 timing. C2 and C3 remain unfused.
- [ ] M2.21 Qualify the selected adaptive policies in both orders under normal scheduling. Compare one MI250 die with two independent replicas and verify rollback.

## M3 · Mistral 5 Flash

- [ ] M3.1 Validate real target histories against the CPU oracle and locked vocabulary.
- [ ] M3.2 Establish memory fit, device parity and MTP acceptance before serving.

## M4 · Inkling 2 Small

- [ ] M4.1 Check TP8 placement, full expert geometry, DSpark cache and rollback.
- [ ] M4.2 Compare 256K concurrent users and validate fused reductions against the reference.

## M5 · Amazon Ergo

- [ ] M5.1 Verify exact arithmetic and route order on device against Tiny Ergo and complete layer fixtures.
- [ ] M5.2 Validate model integration and speculative decoding before serving.

## R1 · Migration follow-ups

- [ ] R1.1 Fix stale linear settings and attention selection when switching profiles. Check both orders on CPU and qualify both paths on gfx90a before merge.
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
