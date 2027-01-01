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
- [Mistral 5 Nano — multi-GPU performance](https://github.com/n1024829/vllm-mi250/milestone/11)
- [Mistral 5 Flash — production baseline](https://github.com/n1024829/vllm-mi250/milestone/4)
- [Mistral 5 Flash — performance targets](https://github.com/n1024829/vllm-mi250/milestone/5)
- [vLLM 0.36.0 upgrade](https://github.com/n1024829/vllm-mi250/milestone/6)
- [Mooncake — DRAM KV offload and cross-node pool](https://github.com/n1024829/vllm-mi250/milestone/7)
- [Mooncake — cross-node prefill/decode with KV offload](https://github.com/n1024829/vllm-mi250/milestone/8)
- [Mooncake — GPU-direct RDMA KV transfer](https://github.com/n1024829/vllm-mi250/milestone/9)

Each milestone description holds its objective and exit criteria. No milestone has a due date. Close a milestone only when every exit criterion is met and evidenced; move incomplete scope to an explicit follow-up milestone at review.

### Mistral 5 Nano precision experiments

[Milestone 3](https://github.com/n1024829/vllm-mi250/milestone/3) asks which changes improve time to first token, decode or usable capacity on MI210. [ADR 0003](docs/decisions/0003-nano-format-quality.md) defines a separate research comparison against emulated Blackwell formats. It cannot qualify production or establish measured Blackwell parity. Keep the [earlier decisions and evidence](docs/research/2026-12-31-nano-precision-review.md) with each comparison.

| Question | Work to use |
|---|---|
| What can we reuse under the current rules? | Use [#406](https://github.com/n1024829/vllm-mi250/issues/406) to rank [repaired expert tails](https://github.com/n1024829/vllm-mi250/issues/402) and [repaired key projections](https://github.com/n1024829/vllm-mi250/issues/403). Test the smaller BF16 vocabulary cache in [#412](https://github.com/n1024829/vllm-mi250/issues/412) before testing INT8 weights. |
| What does the model tolerate? | Validate the emulation and register independent comparisons in [#401](https://github.com/n1024829/vllm-mi250/issues/401). Test direct BF16 inputs at MXFP8 rounding sites in [#404](https://github.com/n1024829/vllm-mi250/issues/404). Use [#405](https://github.com/n1024829/vllm-mi250/issues/405) to select sensitive layers and protect outliers. |
| Where is lower precision worth testing? | Compare an INT8 vocabulary projection in [#407](https://github.com/n1024829/vllm-mi250/issues/407), sparse index shortlisting in [#408](https://github.com/n1024829/vllm-mi250/issues/408) and INT8 expert dots in [#409](https://github.com/n1024829/vllm-mi250/issues/409). Require the relevant controls first. |
| Which costs justify additional risk? | Only pursue narrower recurrent storage in [#410](https://github.com/n1024829/vllm-mi250/issues/410) or TP2 transfers in [#411](https://github.com/n1024829/vllm-mi250/issues/411) if profiling shows a material opportunity. |

Keep the [production baseline](https://github.com/n1024829/vllm-mi250/milestone/2) independent. Use [#391](https://github.com/n1024829/vllm-mi250/issues/391) for 4K prefill, [#389](https://github.com/n1024829/vllm-mi250/issues/389) for long retrieval and [#392](https://github.com/n1024829/vllm-mi250/issues/392) for official MTP. The existing projection, fusion and graph comparisons stay under [#97](https://github.com/n1024829/vllm-mi250/issues/97), [#79](https://github.com/n1024829/vllm-mi250/issues/79) and [#80](https://github.com/n1024829/vllm-mi250/issues/80).

### Mistral 5 Nano multi-GPU performance

[Milestone 11](https://github.com/n1024829/vllm-mi250/milestone/11) starts with **one request on one MI250 versus one MI210**. In [#510](https://github.com/n1024829/vllm-mi250/issues/510), rerun the fastest qualified MI210 TP1 graph and compare it with TP2 on both dies of the same verified MI250 module. Measure one MI250 die at TP1 separately to isolate the effect of using both dies.

Use the same installed build, checkpoint and [#104](https://github.com/n1024829/vllm-mi250/issues/104) protocol with graph replay on, MTP and prefix reuse off. Require the same TP2 profile to beat MI210 TP1 beyond measured noise on both English and code in each launch order and both clean passes. Publish per-case medians, ranges and paired speedup ratios. Report TP2 4K prefill and time to first token (TTFT) separately. Only decode determines the single-module result. Replica throughput and two-MI210 tests cannot establish this result.

**Until [#510](https://github.com/n1024829/vllm-mi250/issues/510) passes, limit Nano tensor parallelism to TP2 or below.** Start with rank layout and replay in [#489](https://github.com/n1024829/vllm-mi250/issues/489) and graph capture with RCCL on two MI210s in [#490](https://github.com/n1024829/vllm-mi250/issues/490) against the [eager control](https://github.com/n1024829/vllm-mi250/pull/163). Use traces to choose the TP2 changes below. If results are inconclusive or slower, keep the control and resolve the bottleneck before starting TP4 or TP8. Reuse [Flash components](https://github.com/n1024829/vllm-mi250/issues/185) at TP2 where the interfaces match. Pin the revisions and validate each adaptation with Nano weights and histories.

| TP2 experiment | Flash work to reuse | What changes for Nano |
|---|---|---|
| Recurrent projections and state [#491](https://github.com/n1024829/vllm-mi250/issues/491) | [#238](https://github.com/n1024829/vllm-mi250/pull/238) and [#255](https://github.com/n1024829/vllm-mi250/pull/255) | Partition 24 heads, including all three updates per head. |
| Vocabulary [#492](https://github.com/n1024829/vllm-mi250/issues/492) | [#241](https://github.com/n1024829/vllm-mi250/pull/241) and [#253](https://github.com/n1024829/vllm-mi250/pull/253) | Score 262,144 rows of width 3,072. Check global ties and sampling separately. |
| Collective latency [#493](https://github.com/n1024829/vllm-mi250/issues/493) | [#226](https://github.com/n1024829/vllm-mi250/pull/226) and [#228](https://github.com/n1024829/vllm-mi250/pull/228) | Measure waits exposed by graph replay. Keep wire precision fixed. |
| Shared and dense feed-forward layers [#495](https://github.com/n1024829/vllm-mi250/issues/495) | [#231](https://github.com/n1024829/vllm-mi250/pull/231) and [#233](https://github.com/n1024829/vllm-mi250/pull/233) | Preserve Nano ranking, gains and MXFP8 preparation. |
| Sparse attention [#496](https://github.com/n1024829/vllm-mi250/issues/496) | [#243](https://github.com/n1024829/vllm-mi250/pull/243) and [#250](https://github.com/n1024829/vllm-mi250/pull/250) | Split 16 query heads. Keep index selection and packed pages replicated. |

**Four-module targets (one node, eight GCDs).** Choose a qualified layout independently for each workload. A single request runs on one replica at any qualified width from TP1 to TP8. The eight-user target also admits data parallelism (DP) and mixed TP/DP layouts. These measurements leave the production layout open.

| Workload | Qualification on one node | Target with MTP off | Official MTP stretch goal |
|---|---|---:|---:|
| [Interactive decode](https://github.com/n1024829/vllm-mi250/issues/500) | After [#510](https://github.com/n1024829/vllm-mi250/issues/510) passes, use the same single-replica profile on both short [#104](https://github.com/n1024829/vllm-mi250/issues/104) fixtures. TP1 is eligible. | ≥100 delivered tokens/s | 150 tokens/s |
| [Concurrent decode](https://github.com/n1024829/vllm-mi250/issues/501) | Complete eight simultaneous requests over the [shared delivery interval](https://github.com/n1024829/vllm-mi250/issues/494). Compare qualified layouts at equal load. | ≥400 delivered tokens/s aggregate | 600 tokens/s aggregate |
| [Single-request 4K prefill](https://github.com/n1024829/vllm-mi250/issues/535) | Use one configuration on both [fixtures](https://github.com/n1024829/vllm-mi250/issues/391). Divide prompt tokens by host TTFT in seconds. | ≥1,500 prompt tokens/s on each fixture | — |

Give [#510](https://github.com/n1024829/vllm-mi250/issues/510) first use of hardware. The [replica benchmark](https://github.com/n1024829/vllm-mi250/issues/494) and [eight-user comparison](https://github.com/n1024829/vllm-mi250/issues/501) can proceed independently at lower priority. Examples include 8×TP1, 4×TP2, 2×TP4 and 1×TP8 with one, two, four and eight requests per replica respectively. Report eight-request prefill and individual TTFTs separately. The single-request prefill threshold applies only to [#535](https://github.com/n1024829/vllm-mi250/issues/535).

**Wider TP is optional.** A passing TP1 or TP2 layout needs no [#498](https://github.com/n1024829/vllm-mi250/issues/498) work. After a documented #510 win, pursue wider TP through #498 only for an unmet target or a measurable improvement. Qualify TP4 before starting TP8. Validate each width before use and test components individually with the [Flash integration checks](https://github.com/n1024829/vllm-mi250/pull/245). Compare [official MTP](https://github.com/n1024829/vllm-mi250/issues/392) with its matched target on supported profiles, using [#499](https://github.com/n1024829/vllm-mi250/issues/499) for sharded targets.

Follow [ADR 0002](docs/decisions/0002-numerical-qualification.md#nano-multi-gpu-qualification) for scoring and resource reporting. Report throughput per occupied GCD, occupied and unused GCD counts, peak memory per GCD, scaling for measured TP doublings and the per-user rate distribution. Efficiency is diagnostic. Publish each winning layout, launch commands, limits and rollback in [#502](https://github.com/n1024829/vllm-mi250/issues/502). Preserve single-MI210 [decode](https://github.com/n1024829/vllm-mi250/issues/109) and [prefill](https://github.com/n1024829/vllm-mi250/issues/391) targets and defaults.

**Hardware scope.** Use offline checks and [MI210-only Slurm submissions](CONTRIBUTING.md#gpu-access) for development. Both single-module and full-node measurements require separate Nano authorisation and real MI250 hardware. The Flash exception in [#195](https://github.com/n1024829/vllm-mi250/issues/195) covers Flash only.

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
