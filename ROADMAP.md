# Roadmap

Claim a task by ID in a PR. All items below are open. Hardware work requires separate approval. The [contribution guide](CONTRIBUTING.md) describes the ready-gpu and review requirements.

## M1 · Finalise Inkling 2 Mini DSpark

- [ ] M1.1 Verify parity of the consolidated default and untuned paths on gfx90a. Repeat the BF16 control and fusion in reverse order under normal scheduling.
- [ ] M1.2 Test sustained multi-turn 256K histories, long answers and independent references. Separate shared-prefix traffic. Verify one MI250 die before measuring both.
- [ ] M1.3 Recheck probabilistic drafting and frozen-prefix rollback with identical C4 work. Investigate the 768-token prefill boundary and local/full attention spills. Keep mixed INT8 KV on hold.

## M2 · Mistral 5 Nano

- [ ] M2.16 Compare Nano fusion and wave64 against combined 4K, verify dispatch and rehearse independent diagnostics (claimed on feat/m2.16-nano-model-comparison).

- [ ] M2.14 Requalify updated Nano prefill alone and with decode graphs at 4K (claimed on feat/m2.14-nano-4k-refresh).
- [ ] M2.7 [Integrate and rehearse the 120-minute Nano optimisation screen](docs/research/2026-12-20-nano-screen-integration.md) (claimed on feat/m2.7-nano-screen-integration).
- [ ] M2.8 [Qualify combined Nano graph decode and prefill at 4K](docs/research/2026-12-20-nano-4k-combined.md) (claimed on feat/m2.8-nano-4k-qualification).
- [ ] M2.4 Qualify opt-in ordered 4K target decode graph replay (claimed on perf/m2.4-nano-decode-graphs).
- [ ] M2.5 Accelerate ordered TP1 4K prefill behind an opt-in flag (claimed on perf/m2.5-nano-prefill).
- [ ] M2.6 Rehearse bounded Nano target comparisons and qualification (claimed on feat/m2.6-nano-performance-runner).
- [ ] M2.3 Prepare the opt-in TP1 4K candidate and bounded qualification run (claimed on models/nano/4k-qualification). Includes the local M2.1 reference extension and M2.2 rollback fixtures.
- [ ] M2.1 Extend independent traces past eight decisions per prompt. Isolate decay and routing differences.
- [ ] M2.2 Prove native rollback before depth-one MTP timing. Gate depths two and three on acceptance and speed. Verify TP2 reduction order.

## M3 · Mistral 5 Flash

- [ ] M3.1 Validate real target histories against the CPU oracle and locked vocabulary.
- [ ] M3.2 Establish memory fit, device parity and MTP acceptance before serving.

## M4 · Inkling 2 Small

- [ ] M4.1 Check TP8 placement, full expert geometry, DSpark cache and rollback.
- [ ] M4.2 Compare 256K concurrent users and validate fused reductions against the reference.

## M5 · Amazon Ergo

- [ ] M5.1 Verify exact arithmetic and route order on device against Tiny Ergo and complete layer fixtures.
- [ ] M5.2 Validate model integration and speculative decoding before serving.
