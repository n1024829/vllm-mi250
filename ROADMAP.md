# Roadmap

**Inference policy.** Use stock vLLM with the CDNA2 plugin. For all models and benchmarks, use only the official speculative decoder supplied or explicitly endorsed by the model publisher for the exact checkpoint. Record the decoder source and revision. If there is no verified match, run target-only.

For Nano, use the checkpoint’s native MTP head. For Inkling, use only the matching publisher DSpark. Optimisations may change execution cost or supported draft depth while preserving the official proposal computation and target verification. Exclude third-party draft models, custom heads and heuristic token proposals.

**Tracking.** Active objectives are GitHub milestones with no due dates. Each issue is one bounded deliverable assigned to its owner and one milestone; each pull request closes one issue. Live status lives on GitHub rather than in this file. Update this roadmap only when an objective, exit criterion or ownership changes. The [historical roadmap and superseded checklists](docs/research/2026-12-27-roadmap-archive.md) are retained as evidence only.

## Numerical qualification

Use [ADR 0002](docs/decisions/0002-numerical-qualification.md) alongside [publisher precision](docs/decisions/0001-preserve-publisher-precision.md). **Reference** keeps the current model checks and rollback path. **Performance** permits opt-in changes to reduction order with FP32 accumulation. Preserve the checkpoint, official decoder, target verification and cache semantics in both modes. Label early timing diagnostic until the declared quality checks pass.

- **n1024829** owns shared acceptance criteria and the evaluation suite. Reuse those methods with model-specific fixtures and limits in each milestone.
- **Mobocop** owns all kernel experiments, including dense projections, packed experts and Mini attention. Keep results on the issue and pull request for that outcome. Measure prefill and decode separately.

## Ownership

| Contributor | Integration and debugging | Optimisation |
|---|---|---|
| n1024829 | Nano model startup, checkpoint loading, TP2 generation, end-to-end parity | Speculative decoding, MTP acceptance, draft depth and rollback |
| Mobocop | Mini serving, profiling and regression checks, Nano collective correctness | Dense projection and expert kernels, packing, fusion, precision and memory traffic |

Each contributor owns their tests, fixes and results and reviews the other's work. Share runtime maintenance by failure location. The person who reproduces a shared failure owns the minimal fix unless handed over. Alternate unrelated maintenance. Keep one writer per branch. A separate operator can run a published commit without editing it. Confirm the operator and check Slurm before submitting. Independent CPU preparation may overlap. Keep the current two-GPU tests separate.

## Milestones

- [Inkling 2 Mini — production ready](https://github.com/n1024829/vllm-mi250/milestone/1)
- [Mistral 5 Nano — production baseline](https://github.com/n1024829/vllm-mi250/milestone/2)
- [Mistral 5 Nano — performance targets](https://github.com/n1024829/vllm-mi250/milestone/3)
- [Mistral 5 Flash — production baseline](https://github.com/n1024829/vllm-mi250/milestone/4)
- [Mistral 5 Flash — performance targets](https://github.com/n1024829/vllm-mi250/milestone/5)
- [vLLM 0.36.0 upgrade](https://github.com/n1024829/vllm-mi250/milestone/6)

No milestone has a due date. Close a milestone only when every exit criterion below is met and evidenced; move incomplete scope to an explicit follow-up milestone at review.

### Inkling 2 Mini — production ready

Production deployment of Inkling 2 Mini with the publisher's official DSpark on one MI250 node at 256K, 512K and 1M context.

- Head-to-head qualification selects the production TP/DP shape and commits configs for 256K, 512K and 1M.
- Greedy deterministic qualification and probabilistic DSpark serving pass the existing numerical bounds, rejection recovery and rollback checks.
- Capacity on every die avoids preemption and eviction on active long chats; sustained multi-turn histories, natural stops, independent references and answer-quality grading pass.
- Cold and warm prefill and decode are qualified at required loads; 1M completes without cancellation; two clean passes, both launch orders, medians, ranges and memory are recorded.
- MI210 regression and rollback are verified; topology, deployment, telemetry, rollback and model documentation are updated before serving is enabled.

### Mistral 5 Nano — production baseline

Production baseline for Mistral 5 Nano on MI210. Target: at least 20 tokens/s single-request decode without MTP on the documented short-prompt benchmark; the official MTP path remains functional.

- 4K serving with four concurrent requests and single-request long context through 256K pass quality, capacity, isolation, cancellation, prefix-reuse and rollback checks.
- The official MTP path is functional and its status (opt-in or default) is documented; publisher precision and official proposal semantics are preserved.
- Single-request decode without MTP reaches at least 20 tokens/s on the documented MI210 short-prompt benchmark. MTP is disabled for the target measurement.
- Numerical qualification passes; prefix reuse and eviction are safe; supported profiles, configs, limits and rollback are documented.
- Two clean passes in both launch orders with medians, ranges, memory and limits are recorded. Experimental status is removed only when the exit criteria pass.

### Mistral 5 Nano — performance targets

Profile-driven performance milestone for Mistral 5 Nano on MI210. Target: more than 50 tokens/s single-request decode without MTP on the documented short-prompt benchmark, with the official MTP path functional.

- Single-request decode without MTP exceeds 50 tokens/s on the documented MI210 short-prompt benchmark.
- The official MTP path remains functional and qualified after retained changes; publisher precision, verification and rollback are preserved.
- Improvements are profile-driven, isolated behind opt-in flags until qualified, and promoted only after numerical and GPU qualification on held-out workloads.
- Two clean passes in both launch orders record decode, time to first token, peak memory and rollback.

Additional speedups beyond this target are a separate later milestone.

### Mistral 5 Flash — production baseline

Production baseline for Mistral 5 Flash with the official publisher decoder on MI210.

- Target histories match the CPU oracle and locked vocabulary; memory fit, device parity, official MTP verification, rejection recovery and rollback pass within declared limits.
- Supported profile, config, context and memory limits are documented; serving stays disabled until two clean passes and rollback pass.
- Greedy and sampling behaviour, stopping, capacity and isolation are qualified for the declared production profile.
- Performance baseline is recorded for defined workloads in both launch orders with medians, ranges and peak memory.
- Model and deployment documentation are updated before serving is enabled.

### Mistral 5 Flash — performance targets

Profile-driven performance milestone for Mistral 5 Flash after the production baseline. Numeric prefill and decode targets will be set from production baseline measurements before optimisation trials begin.

- Performance bottlenecks are profiled and attributable on the production profile.
- Agreed measurable prefill and decode targets are documented and met on held-out workloads.
- The official decoder, publisher precision, target verification, cache semantics and rollback are preserved; changes remain opt-in until qualified.
- Two clean passes in both launch orders record medians, ranges, memory and limits.

### vLLM 0.36.0 upgrade

Upgrade the CDNA2 plugin from the pinned vLLM 0.35.0 runtime to vLLM 0.36.0 while retaining the 0.35.0 lock and rollback image.

- Plugin registration, official MTP identity, target-only fallback, attention metadata, packed page sizes and graph replay are qualified on MI210 for Nano and Mini.
- Mini regressions pass and rollback to the pinned 0.35.0 runtime is demonstrated before changing the lock.
- Local adapters that upstream 0.36.0 replaces are removed only after equivalent CPU, runtime and MI210 checks.
- Supported runtime, image, wheel, limits and rollback are documented; foreign runtime patches and unsupported gfx942-only assumptions remain excluded.

## Retired objectives

Inkling 2 Small and Amazon Ergo are not active objectives. Add them as new milestones if work resumes.
