# Roadmap

Claim a task by ID in a PR. All items below are open. Hardware work requires separate approval. The [contribution guide](CONTRIBUTING.md) describes the ready-gpu and review requirements.

## M1 · Finalise Inkling 2 Mini DSpark

- [ ] M1.1 Verify parity of the consolidated default and untuned paths on gfx90a. Repeat the BF16 control and fusion in reverse order under normal scheduling.
- [ ] M1.2 Test sustained multi-turn 256K histories, long answers and independent references. Separate shared-prefix traffic. Verify one MI250 die before measuring both.
- [ ] M1.3 Recheck probabilistic drafting and frozen-prefix rollback with identical C4 work. Investigate the 768-token prefill boundary and local/full attention spills. Keep mixed INT8 KV on hold.

## M2 · Mistral 5 Nano

- [ ] M2.18 [Build the offline optimisation framework](docs/research/2026-12-21-nano-offline-search.md) with independent C1 and C4 shortlists and opt-in adaptive residual fusion through the plugin (claimed on feat/m2.18-nano-offline-search).
- [ ] M2.19 Check Nano C4 cache and scratch capacity, slot isolation, mixed batches, refill and drain before adding multi-request graph replay. Keep C2 and C3 controls.
- [ ] M2.20 Extend the offline screen to GDP, sparse attention and expert projections. Compare up to 24 finalists on MI210 after parity and combined 4K qualification. Measure C1 latency and C4 throughput and tails independently.
- [ ] M2.21 Qualify the selected adaptive policies in both orders under normal scheduling. Compare one MI250 die with two independent replicas and verify rollback.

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
