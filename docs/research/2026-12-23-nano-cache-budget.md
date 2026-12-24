# M2.32 · Nano cache planning · 23 December 2026

Run `python -m scripts.nano_cache_budget` for the matrix or `python -m scripts.nano_cache_budget --lengths 125 2045 4088 64 --cache-bytes 209715200` for a mixed example. Specify resident token capacity including lookahead for each request. A negative `spare_blocks` means a shortfall. Additional full peers use the largest supplied length. Supply only the cache budget remaining **after** weights, graph pools, transient allocations, runtime and safety margin. This is a per-rank minimum pool estimate under explicit assumptions. No hardware admission or serving configuration follows from it.

At the [pinned vLLM planner](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_planning.py#L760-L887), assume BLHNC, default 16 alignment, prefix reuse and ReplaySSM disabled. The [binding](../../src/vllm_cdna2/models/mistral5_nano/integration.py) packs eight 660-byte sparse layers per token, including index keys and scales. One optional draft layer adds 1,156 bytes. Each of 32 recurrent layers stores a BF16 convolution history of (3 + depth) × 16,896 and FP32 state of 24 × 64 × 128. Eight states fit in an attention block. The [state manager](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/single_type_kv_cache_manager.py#L1883-L1897) reserves one block per group per request plus one per proposal. Include one null block per pool. Round each request independently. The sparse index selects up to 2,048 keys, but all positions remain resident. Dividing these cache costs by TP would understate replicated storage.

The [ROCm worker](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/utils.py#L669-L679) rounds the entire backing allocation up to 4 KiB once. `pool_bytes` gives the logical blocks and `allocation_bytes` includes `allocation_tail_bytes`. Both budget cutoffs account for this tail. Target-only blocks already align to 4 KiB. Speculative layouts can leave a partial final page.

## Estimated target pool, MiB per rank

| Resident tokens each | 1 user | 2 | 4 | 8 | 16 | 32 |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 56.72 | 106.35 | 205.61 | 404.12 | 801.15 | 1,595.21 |
| 32,768 | 205.61 | 404.12 | 801.15 | 1,595.21 | 3,183.34 | 6,359.59 |
| 262,144 | 1,361.25 | 2,715.41 | 5,423.73 | 10,840.37 | 21,673.65 | 43,340.21 |
| 1,048,576 | 5,317.38 | 10,627.68 | 21,248.26 | 42,489.43 | 84,971.78 | 169,936.46 |

Beyond the two-slot 4K profile, these are sizing scenarios only. Four slots require [M2.29](https://github.com/n1024829/vllm-mi250/pull/16). Depths 2 and 3 are CPU geometry checks only. No changes to publisher formats, cache precision, memory utilization or hardware gates.

The [CPU tests](../../tests/cpu/test_nano_cache_budget.py) cover byte conservation, exact budget cutoffs and page crossings. [Binding tests](../../tests/draft_cpu/test_nano_binding.py) compare actual layer specs and block widths across all depths. No GPU time is needed for this tool. During [M2.19](https://github.com/n1024829/vllm-mi250/pull/19), compare the observed block stride, group and slot counts, and free block deltas under cancellation and refill against this accounting. Report total allocated pool separately from used blocks. Stop on disagreement, leak or loss of one of the four slots. Discard the engine and restore the two-slot profile with fresh caches before retrying.
