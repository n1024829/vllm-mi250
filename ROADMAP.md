# Roadmap

Claim a task by ID in a PR. Project GPU jobs on the AMD Slurm cluster need no per-run approval ([scope](CONTRIBUTING.md#gpu-access)); other GPU runs require separate approval. The [contribution guide](CONTRIBUTING.md) describes the ready-gpu and review requirements.

## D1 · Container deployment

- [x] D1.1 Select the CPU for local runtime checks and [verify Docker, Apptainer and Charliecloud](docs/research/2026-12-20-container-validation.md). GPU qualification remains separate.
- [x] D1.2 [Validate the R1.7 Docker source build and CPU tiers](docs/research/2026-12-22-docker-source.md).

## M1 · Finalise Inkling 2 Mini DSpark

- [ ] M1.1 Verify parity of the consolidated default and untuned paths on gfx90a. Repeat the BF16 control and fusion in reverse order under normal scheduling.
- [ ] M1.2 Test sustained multi-turn 256K histories, long answers and independent references. Separate shared-prefix traffic. Verify one MI250 die before measuring both.
- [ ] M1.3 Recheck probabilistic drafting and frozen-prefix rollback with identical C4 work. Investigate the 768-token prefill boundary and local/full attention spills. Keep mixed INT8 KV on hold.

## M2 · Mistral 5 Nano

- [x] M2.13 [Plan the staged MI210 qualification queue and bounded repair handoffs](docs/research/2026-12-20-mi210-qualification-queue.md).
- [x] M2.15 Rehearse independent MI210 jobs and bounded Nano-first recovery. [Paired 4K results](docs/research/2026-12-21-mi210-qualification-results.md), [follow-up plan](docs/research/2026-12-21-mi210-followup.md) and [follow-up results](docs/research/2026-12-21-mi210-followup-results.md). Both Nano repairs passed. Untuned Mini parity remains open.
- [ ] M2.3 Prepare the opt-in TP1 4K candidate and bounded qualification run (claimed on models/nano/4k-qualification). Includes the local M2.1 reference extension and M2.2 rollback fixtures.
- [ ] M2.1 Extend independent traces past eight decisions per prompt. Isolate decay and routing differences.
- [ ] M2.2 [CPU replay is complete](docs/research/2026-12-20-nano-mtp-replay.md). Prove native rollback before depth-one MTP timing. Gate depths two and three on acceptance and speed. Verify TP2 reduction order.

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

- [ ] M2.9 Reuse the wave64 prefill recurrence for single-token GDP decode. Compare readout, full recurrent state and slot reuse against the ordered path.
- [ ] M2.10 Fuse masked softmax for sparse attention. Preserve the ordered exponential, short-row sums and eight-lane reduction.
- [ ] M2.11 Fuse four-tap convolution and SiLU. Evaluate gated RMS normalisation separately, retaining the intermediate rounding points.
- [ ] M2.12 Test wave64 MXFP4 expert projection tiles and reuse packed weights across prefill rows routed to the same expert. Preserve route order and four-way accumulation.

### Nano writer search

- [ ] M2.18 [Build the offline optimisation framework](docs/research/2026-12-21-nano-offline-search.md) with independent C1 and C4 shortlists and opt-in adaptive residual fusion through the plugin (claimed on feat/m2.18-nano-offline-search).
- [ ] M2.19 Check Nano C4 cache and scratch capacity, slot isolation, mixed batches, refill and drain before adding multi-request graph replay. Keep C2 and C3 controls.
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
- [x] R1.9 [Make Nano qualification inputs reproducible](docs/research/2026-12-22-qualification-inputs.md) from a clean checkout. The [M2.24 run](https://github.com/n1024829/vllm-mi250/pull/40#issuecomment-7944596930) used the sealed fixtures.

## P1 · Contribution guidance

- [x] P1.1 Document [when agents must require GPU qualification before merge](AGENTS.md#gpu-qualification-before-merge).
- [x] P1.2 Document [GPU access](CONTRIBUTING.md#gpu-access) without per-run approval for project jobs on the AMD Slurm cluster.
