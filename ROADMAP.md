# Roadmap

**Inference policy.** Use stock vLLM with the CDNA2 plugin. For all models and benchmarks, use only the official speculative decoder supplied or explicitly endorsed by the model publisher for the exact checkpoint. Record the decoder source and revision. If there is no verified match, run target-only.

For Nano, use the checkpoint’s native MTP head. For Inkling, use only the matching publisher DSpark. Optimisations may change execution cost or supported draft depth while preserving the official proposal computation and target verification. Exclude third-party draft models, custom heads and heuristic token proposals.

**Tracking.** Active objectives are GitHub milestones with no due dates. Each milestone description holds its objective and exit criteria. Each issue is the smallest independently reviewable deliverable in at most one milestone; split multi-step outcomes into separately claimable sub-issues under a parent or tracking issue. Each pull request closes exactly one issue with `Closes #N`; `Refs #N` is only for related context or a parent tracking issue, never instead of the closing link. Leave the backlog unassigned. [Assign yourself when starting work](CONTRIBUTING.md#starting-and-pausing-work) and release the issue if you park it. Live status lives on GitHub rather than in this file. Update this roadmap only when milestones change. The [historical roadmap and superseded checklists](docs/research/2026-12-27-roadmap-archive.md) are retained as evidence only.

## Numerical qualification

Use [ADR 0002](docs/decisions/0002-numerical-qualification.md) alongside [publisher precision](docs/decisions/0001-preserve-publisher-precision.md). **Reference** keeps the current model checks and rollback path. **Performance** permits opt-in changes to reduction order with FP32 accumulation. Preserve the checkpoint, official decoder, target verification and cache semantics in both modes. Label early timing diagnostic until the declared quality checks pass.

- Define shared acceptance criteria and model-specific fixtures and limits before evaluating performance candidates.
- Keep kernel experiment results on the issue and pull request for that outcome. Measure prefill and decode separately.

## Milestones

- [Inkling 2 Mini - production baseline](https://github.com/n1024829/vllm-mi250/milestone/1)
- [Inkling 2 Mini - production targets](https://github.com/n1024829/vllm-mi250/milestone/10)
- [Mistral 5 Nano — production baseline](https://github.com/n1024829/vllm-mi250/milestone/2)
- [Mistral 5 Nano — performance targets](https://github.com/n1024829/vllm-mi250/milestone/3)
- [Mistral 5 Flash — production baseline](https://github.com/n1024829/vllm-mi250/milestone/4)
- [Mistral 5 Flash — performance targets](https://github.com/n1024829/vllm-mi250/milestone/5)
- [vLLM 0.36.0 upgrade](https://github.com/n1024829/vllm-mi250/milestone/6)
- [Mooncake — DRAM KV offload and cross-node pool](https://github.com/n1024829/vllm-mi250/milestone/7)
- [Mooncake — cross-node prefill/decode with KV offload](https://github.com/n1024829/vllm-mi250/milestone/8)
- [Mooncake — GPU-direct RDMA KV transfer](https://github.com/n1024829/vllm-mi250/milestone/9)

Each milestone description holds its objective and exit criteria. No milestone has a due date. Close a milestone only when every exit criterion is met and evidenced; move incomplete scope to an explicit follow-up milestone at review.

### Mistral 5 Nano on CDNA2

[Upstream PR #75856](https://github.com/vllm-project/vllm/pull/75856) tested MI300X with three official proposals. At [9441a9f](https://github.com/vllm-project/vllm/blob/9441a9feb7ec748f80301dd030c88fc4470f7da0/vllm/model_executor/layers/sparse_attn_indexer.py#L1708), the AITER-free sparse indexer requires CDNA3 or newer. Its results combine different hardware, compilation, graph replay and speculation. Measure each change on MI210 with the pinned plugin.

**Production baseline · milestone 2.** Use [#392](https://github.com/n1024829/vllm-mi250/issues/392) for official MTP correctness and rollback. Check reasoning effort, streaming and tool calls in [#472](https://github.com/n1024829/vllm-mi250/issues/472). Establish a reproducible GSM8K reference in [#473](https://github.com/n1024829/vllm-mi250/issues/473). Publish coverage and limitations through [#393](https://github.com/n1024829/vllm-mi250/issues/393). Keep [#389](https://github.com/n1024829/vllm-mi250/issues/389) and [#390](https://github.com/n1024829/vllm-mi250/issues/390) responsible for long histories. A benchmark score cannot extend the 4K serving limit.

**Performance · milestone 3.** Keep the [fixed workload](https://github.com/n1024829/vllm-mi250/issues/104) and the **>50 tokens/s target-only** objective in [#109](https://github.com/n1024829/vllm-mi250/issues/109). Separately, can official MTP beat the fastest qualified target on both prompts in both launch orders and both clean passes? Compare [complete rounds](docs/decisions/0002-numerical-qualification.md#nano-speculative-decoding) with the same target and report any loss.

| Priority | Comparison | Work and dependencies |
|---|---|---|
| P0 | Reduce the cost of verifying two rows | Start from [the depth-one comparison](https://github.com/n1024829/vllm-mi250/pull/324). Integrate [shared GDP reads](docs/research/2026-12-31-nano-verify-loads.md) in [#466](https://github.com/n1024829/vllm-mi250/issues/466), test vocabulary reuse in [#467](https://github.com/n1024829/vllm-mi250/issues/467) and adapt narrow projections, residuals and routing in [#468](https://github.com/n1024829/vllm-mi250/issues/468). Combine passing changes under [#79](https://github.com/n1024829/vllm-mi250/issues/79). |
| P1 | Remove repeated work during exact sparse selection | Prepare each query once in [#469](https://github.com/n1024829/vllm-mi250/issues/469). Test a stable top-2,048 merge in [#470](https://github.com/n1024829/vllm-mi250/issues/470) with scoring fixed. Keep approximate selection in [#408](https://github.com/n1024829/vllm-mi250/issues/408) separate. |
| P1 | Isolate compilation and capture | Compare target compilation, decode-only capture and independent draft replay in [#471](https://github.com/n1024829/vllm-mi250/issues/471). Keep the target-only geometry checks in [#80](https://github.com/n1024829/vllm-mi250/issues/80). |
| P2 | Test a third official proposal | Use [#475](https://github.com/n1024829/vllm-mi250/issues/475) only after [#392](https://github.com/n1024829/vllm-mi250/issues/392) and the two-row studies establish the supported control and round costs. Preserve every possible committed prefix. |
| P2 | Improve grouped expert prefill | Compare the schedule in [upstream PR #75880](https://github.com/vllm-project/vllm/pull/75880) against packed full chunks and ordered tails in [#474](https://github.com/n1024829/vllm-mi250/issues/474). Measure the complete [#391](https://github.com/n1024829/vllm-mi250/issues/391) workload. |

**Runtime · milestone 6.** Use the adapter inventory in [#70](https://github.com/n1024829/vllm-mi250/issues/70) to assess upstream Mistral 5 when available. Record missing model registration on 0.36 and check both the platform guard and paged-logits dispatch on gfx90a. Retain the plugin until installed parity, capacity and rollback pass. Keep the runtime decision in [#59](https://github.com/n1024829/vllm-mi250/issues/59) and [PR #67](https://github.com/n1024829/vllm-mi250/pull/67) independent.

### Mistral 5 Nano precision experiments

[Milestone 3](https://github.com/n1024829/vllm-mi250/milestone/3) asks which changes improve time to first token, decode or usable capacity on MI210. [ADR 0003](docs/decisions/0003-nano-format-quality.md) defines a separate research comparison against emulated Blackwell formats. It cannot qualify production or establish measured Blackwell parity. Keep the [earlier decisions and evidence](docs/research/2026-12-31-nano-precision-review.md) with each comparison.

| Question | Work to use |
|---|---|
| What can we reuse under the current rules? | Use [#406](https://github.com/n1024829/vllm-mi250/issues/406) to rank [repaired expert tails](https://github.com/n1024829/vllm-mi250/issues/402) and [repaired key projections](https://github.com/n1024829/vllm-mi250/issues/403). Test the smaller BF16 vocabulary cache in [#412](https://github.com/n1024829/vllm-mi250/issues/412) before testing INT8 weights. |
| What does the model tolerate? | Validate the emulation and register independent comparisons in [#401](https://github.com/n1024829/vllm-mi250/issues/401). Test direct BF16 inputs at MXFP8 rounding sites in [#404](https://github.com/n1024829/vllm-mi250/issues/404). Use [#405](https://github.com/n1024829/vllm-mi250/issues/405) to select sensitive layers and protect outliers. |
| Where is lower precision worth testing? | Compare an INT8 vocabulary projection in [#407](https://github.com/n1024829/vllm-mi250/issues/407), sparse index shortlisting in [#408](https://github.com/n1024829/vllm-mi250/issues/408) and INT8 expert dots in [#409](https://github.com/n1024829/vllm-mi250/issues/409). Require the relevant controls first. |
| Which costs justify additional risk? | Only pursue narrower recurrent storage in [#410](https://github.com/n1024829/vllm-mi250/issues/410) or TP2 transfers in [#411](https://github.com/n1024829/vllm-mi250/issues/411) if profiling shows a material opportunity. |

Keep the [production baseline](https://github.com/n1024829/vllm-mi250/milestone/2) independent. Use [#391](https://github.com/n1024829/vllm-mi250/issues/391) for 4K prefill, [#389](https://github.com/n1024829/vllm-mi250/issues/389) for long retrieval and [#392](https://github.com/n1024829/vllm-mi250/issues/392) for official MTP. The existing projection, fusion and graph comparisons stay under [#97](https://github.com/n1024829/vllm-mi250/issues/97), [#79](https://github.com/n1024829/vllm-mi250/issues/79) and [#80](https://github.com/n1024829/vllm-mi250/issues/80).

### Mistral 5 Flash

The [Flash work queue](https://github.com/n1024829/vllm-mi250/issues/185) targets fully GPU-resident inference with stock vLLM and the CDNA2 plugin. Start with one tensor-parallel replica across eight GCDs on four MI250s. Use captured graphs for chunked prefill, target decode, distributed reductions and official MTP verification. Keep the CPU and streamed references for diagnosis and rollback. Exclude host expert caching and eager throughput tuning from the production plan.

| Platform | Work that advances qualification | Evidence |
|---|---|---|
| One MI210 | Load each production rank in turn. Replay resident experts, attention, recurrent state and vocabulary at production shapes. Check eight logical contributions against unsharded controls. | Exact weight bytes, peak HBM, numerical differences, replay latency and state after rejection or slot reuse |
| Two MI210s on one node | Capture a complete two-rank layer with RCCL. Exercise real reductions, changing routes, worker recovery and reduced-scale vLLM scheduling. | Outputs against the same control, collective time, exposed latency, graph pool size and isolation |
| Authorised MI250 deployment | Qualify all eight ranks together before enabling serving or scaling replicas. | Live output, stopping, sampling, cache recovery, worst-rank capacity, sustained concurrency, two clean passes and rollback |

Warm up before capture. Keep buffer addresses stable and vary inputs, routes, lengths and page ownership across replays. Prove that the requested graph ran and reject silent fallback. Check the first decode after chunked prefill and the next request after cancellation. Compare target-only graphs with official MTP on the same target.

Profile verified graphs as each component lands. Compare one opt-in change at a time against the same graph workload under [ADR 0002](docs/decisions/0002-numerical-qualification.md). Separate capture cost, prefill, first-token latency and steady decode. Keep MI210 component timings diagnostic. Set [production performance targets](https://github.com/n1024829/vllm-mi250/issues/108) from measured resident replica results in both launch orders with medians, ranges and peak memory. Current [Slurm submissions](CONTRIBUTING.md#gpu-access) remain MI210-only.

### Inkling 2 Mini image input

The [image work queue](https://github.com/n1024829/vllm-mi250/issues/445) covers opt-in still images in chat under [Mini production targets](https://github.com/n1024829/vllm-mi250/milestone/10). The existing [4K](configs/mini-4k.yaml), [256K chat](configs/mini-256k.yaml) and [256K shared](configs/mini-shared-256k.yaml) profiles keep their zero-image limit. Text serving remains independent of image qualification.

| Workload on one MI210 | Prerequisite | What the test must show |
|---|---|---|
| [One image at 4K](https://github.com/n1024829/vllm-mi250/issues/447) | Target only | The encoder runs and answers change correctly when only the pixels change. Test recognition, OCR, screenshots and charts. |
| [Official DSpark at 4K](https://github.com/n1024829/vllm-mi250/issues/448) | One image at 4K | Verify proposals against the same image-conditioned target and recover correctly after rejection. |
| [Multiple images at 4K](https://github.com/n1024829/vllm-mi250/issues/449) | One image at 4K | Preserve image order and keep requests isolated with speculation off. |
| [One image in 256K chat](https://github.com/n1024829/vllm-mi250/issues/450) | DSpark at 4K | Retrieve visual details across long histories and warm turns within the measured memory budget. |

Preserve [vision weights](docs/decisions/0001-preserve-publisher-precision.md#inkling-2-mini-vision-weights) and apply the [image checks](docs/decisions/0002-numerical-qualification.md#inkling-2-mini-image-input) to each combination separately. Publish tested limits, example requests and rollback in the [Mini guide](docs/models/inkling2-mini.md). Keep untested combinations disabled.

## Retired objectives

Inkling 2 Small and Amazon Ergo are not active objectives. Add them as new milestones if work resumes.
