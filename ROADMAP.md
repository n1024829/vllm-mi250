# Roadmap

**Inference policy.** Use stock vLLM with the CDNA2 plugin. For all models and benchmarks, use only the official speculative decoder supplied or explicitly endorsed by the model publisher for the exact checkpoint. Record the decoder source and revision. If there is no verified match, run target-only.

For Nano, use the checkpoint’s native MTP head. For Inkling, use only the matching publisher DSpark. Optimisations may change execution cost or supported draft depth while preserving the official proposal computation and target verification. Exclude third-party draft models, custom heads and heuristic token proposals.

**Tracking.** Active objectives are GitHub milestones with no due dates. Each milestone description holds its objective and exit criteria. Each issue is the smallest independently reviewable deliverable in at most one milestone; split multi-step outcomes into separately claimable sub-issues under a parent or tracking issue. Each pull request closes exactly one issue with `Closes #N`; `Refs #N` is only for related context or a parent tracking issue, never instead of the closing link. Leave the backlog unassigned. [Assign yourself when starting work](CONTRIBUTING.md#starting-and-pausing-work) and release the issue if you park it. Live status lives on GitHub rather than in this file. Update this roadmap only when milestones change. The [historical roadmap and superseded checklists](docs/research/2026-12-27-roadmap-archive.md) are retained as evidence only.

## Numerical qualification

Use [ADR 0002](docs/decisions/0002-numerical-qualification.md) alongside [publisher precision](docs/decisions/0001-preserve-publisher-precision.md). **Reference** keeps the current model checks and rollback path. **Performance** permits opt-in changes to reduction order with FP32 accumulation. Preserve the checkpoint, official decoder, target verification and cache semantics in both modes. Label early timing diagnostic until the declared quality checks pass.

- Define shared acceptance criteria and model-specific fixtures and limits before evaluating performance candidates.
- Keep kernel experiment results on the issue and pull request for that outcome. Measure prefill and decode separately.

## Milestones

- [Inkling 2 Mini — production ready](https://github.com/n1024829/vllm-mi250/milestone/1)
- [Mistral 5 Nano — production baseline](https://github.com/n1024829/vllm-mi250/milestone/2)
- [Mistral 5 Nano — performance targets](https://github.com/n1024829/vllm-mi250/milestone/3)
- [Mistral 5 Flash — production baseline](https://github.com/n1024829/vllm-mi250/milestone/4)
- [Mistral 5 Flash — performance targets](https://github.com/n1024829/vllm-mi250/milestone/5)
- [vLLM 0.36.0 upgrade](https://github.com/n1024829/vllm-mi250/milestone/6)
- [Mooncake — DRAM KV offload and cross-node pool](https://github.com/n1024829/vllm-mi250/milestone/7)
- [Mooncake — cross-node prefill/decode with KV offload](https://github.com/n1024829/vllm-mi250/milestone/8)
- [Mooncake — GPU-direct RDMA KV transfer](https://github.com/n1024829/vllm-mi250/milestone/9)

Each milestone description holds its objective and exit criteria. No milestone has a due date. Close a milestone only when every exit criterion is met and evidenced; move incomplete scope to an explicit follow-up milestone at review.

## Retired objectives

Inkling 2 Small and Amazon Ergo are not active objectives. Add them as new milestones if work resumes.
