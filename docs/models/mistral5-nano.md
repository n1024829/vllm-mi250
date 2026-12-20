# Mistral 5 Nano

The [20 December MI210 run](../research/2026-12-20-nano-4k-mi210.md) passed eager TP1 target checks on two fresh engines and HTTP checks at the 4,096-token limit. Both engines repeated 320 decisions against the extended CPU reference. The synthetic 4K boundary has no independent long-context oracle.

The [4K qualification plan](../research/2026-12-20-nano-4k.md) covers two text requests and a separate depth-one MTP comparison. The [profile](../../configs/nano-4k.yaml) remains experimental and opt-in. MTP, native draft rollback and deployment rollback remain unverified. Keep production on Mini. The earlier short graph diagnostic measured 15.32–15.37 tokens/s and provides no 4K performance guarantee.

[4K results](#what-passed-at-4k) · [Performance](#performance-on-one-mi210) · [Optimisation work](#optimisation-work) · [Roadmap](../../ROADMAP.md)

## What passed at 4K

The [tested profile](../../configs/nano-4k.yaml) runs BF16 on one MI210 with up to two concurrent text requests, 512 scheduled tokens per step and prefix caching off. The **4,096-token limit includes the prompt and generated tokens**. The qualification workers set `VLLM_CDNA2_ENABLE=1`, `VLLM_CDNA2_NANO=1`, `VLLM_CDNA2_NANO_4K=1` and `ATEN_CPU_CAPABILITY=avx2`.

- **CPU comparison.** Each engine passed the original 40 decisions, then generated 64 tokens for each of five prompts covering English, French, code, maths and JSON. All four passes over the same 320 decisions produced identical token IDs, scores and stop reasons. The largest absolute log probability difference from the extended CPU reference was 0.00028411 nats against a 0.10 limit.
- **Serving and isolation.** Completion and chat requests passed, as did overlapping requests and recovery. The HTTP server rejected a 4,097-token input.
- **Context limit.** All three tests below produced the same eight tokens from a synthetic 4,088-token prompt. This checks consistency across serving paths. Answer quality on realistic long prompts still needs independent validation.

| 4,096-token test | Elapsed time |
|---|---:|
| First engine, single request | 137.34 s |
| HTTP, single request | 137.45 s |
| Restarted engine, with a concurrent English request | 169.58 s |

## Performance on one MI210

The solo request took **134.89 s to first token**. Peak PyTorch allocation reached 54.16 GiB. The separate short-prompt trials below measured eager decode after the first token. Each cell gives the median and range in tokens/s over three 64-token trials.

| Prompt | First engine | Restarted engine |
|---|---:|---:|
| English | 2.812 (2.803–2.822) | 2.514 (2.379–2.705) |
| Code | 2.744 (2.731–2.766) | 2.403 (2.359–2.696) |

The [earlier graph study](../research/2026-12-19-nano-ordered-mi210.md) used one request and at most 128 positions. The corrected 4K target ran in eager mode throughout the December 20 tests.

## Optimisation work

The three draft PRs below have been tested on CPU. Their GPU performance remains unmeasured.

| Workstream | Next GPU check |
|---|---|
| [M2.4 · Decode graphs](https://github.com/n1024829/vllm-mi250/pull/8) | Measure decode throughput with graph replay in either request slot. Verify cache state and outputs. |
| [M2.5 · Prefill](https://github.com/n1024829/vllm-mi250/pull/9) | Measure time to first token with batched recurrent updates and tiled causal attention. Check that the results match eager execution. |
| [M2.6 · Performance runner](https://github.com/n1024829/vllm-mi250/pull/10) | Compare eager, graph, prefill and combined paths on matched inputs in both launch orders, with correctness checks before timing. |

The [qualification report](../research/2026-12-20-nano-4k-mi210.md#target-result) records the combined experiment as incomplete because there was insufficient time for both multi-token prediction (MTP) launch orders. Before production use, validate natural stopping and long answers, agree latency and load limits, run a sustained workload and rehearse deployment rollback.
