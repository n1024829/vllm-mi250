# Mini values-only INT8 with a shared pool

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**Allocator choice deferred until KV cache testing resumes.** The CPU rehearsal recovers 1.864 GiB at 256K with 4,096 tokens in flight. It costs 80.18 MiB more than the [fixed split](MINI-V8-CPU.md) at that operating point. Any free block can change use without moving a live page. The total arena size stays fixed.

## How the stock planner handled Mini

I selected the block-first layouts BLHNC and BLNHC and supplied simplified Mini layer descriptors to the [pinned planner](staging/vllm-0.35.0/vllm/v1/core/kv_cache_planning.py#L760). Its default mixed-page grouping ran before page-size unification. The existing layer-first experiment used a different path that rounded all pages to the largest size.

| Owners | Visits | Page | Visits per shared block | Groups |
|---|---:|---:|---:|---:|
| Full attention, BF16 K and INT8 V | 8 | 97 KiB | 8 | 1 |
| Sliding attention, BF16 | 40 | 128 KiB | 5 or 6 | 7 |
| Convolution, BF16 | 48 | 128 KiB | 6 | 8 |

One block holds 776 KiB. A group of six BF16 pages leaves 8 KiB spare and a group of five leaves 136 KiB. The 16 block tables replace 12 in the split simulation. A separate DSpark layout probe added one full and two sliding BF16 draft owners with matching manager policies. Its full group set a 904 KiB stride and the planner formed 14 groups. The 99 views passed the byte checks. Live draft manager settings, memory and throughput remain unverified.

## Ordinary Mini admission in GiB

Each history includes a further 512 input and 256 output positions. Estimates count cache blocks including the null block. They exclude draft, allocator overhead, block tables, graph buffers, model weights and inactive prefixes. In-flight tokens can be twice the scheduler budget with two asynchronous batches.

| History | In flight | BF16 | Fixed split | Shared | Saved vs BF16 |
|---|---:|---:|---:|---:|---:|
| 256K | 2,048 | 10.010 | 8.067 | 8.111 | 1.899 |
| 256K | 4,096 | 11.822 | 9.880 | 9.958 | 1.864 |
| 256K | 8,192 | 15.447 | 13.505 | 13.653 | 1.795 |
| 512K | 2,048 | 18.010 | 14.130 | 14.173 | 3.836 |
| 512K | 4,096 | 19.822 | 15.942 | 16.021 | 3.802 |
| 512K | 8,192 | 23.447 | 19.567 | 19.715 | 3.732 |

## Dynamic pressure test

The [rehearsal](scripts/mini_v8_shared_cpu.py) changed synthetic block demands in a single live pool. It kept existing IDs where possible, freed the tails and allocated the deficits through the pinned [BlockPool](staging/vllm-0.35.0/vllm/v1/core/block_pool.py#L681). These are stress cases derived from admission bounds. A live server does not change its configured maximum length or scheduler budget each turn.

| Positions / in flight | Fixed 9.880 GiB | Shared 9.880 GiB | Shared 9.958 GiB |
|---|---|---|---|
| 262,912 / 4,096 | Pass | Short | Pass |
| 263,296 / 4,080 | Short | Short | Pass |
| 263,296 / 2,048 | Short | Pass | Pass |
| 66,304 / 8,192 | Short | Pass | Pass |
| 263,296 / 2,048 | Short | Pass | Pass |
| 262,912 / 4,096 | Pass | Short | Pass |

The second row reproduces the demand for 12 more full blocks with 12 fewer window blocks in the old partition. With the shared geometry, 16 fewer window blocks cover the extra 12 full blocks. At 9.958 GiB the trace reassigned blocks 6,168 times in each direction. A separate one-block overcommit was refused and the following exact fit succeeded. A fixed partition covering both independent maxima in this constructed trace would require 13.514 GiB.

The short CPU tensor checks wrote each owner in a distinct block of one backing allocation. They checked keys bitwise, INT8 values against the scalar encoder, FP32 scales, neighbours and the null block. They pinned a cached prefix, dropped both references, switched its block to sliding and convolution storage in turn and checked stale hash removal. Independently, synthetic prefix lookup hit 262,144 tokens or 245,760 after losing a final convolution block. Long runs exercised metadata only.

## Maintenance considerations if the shared allocator is selected

- Keep the current [model registration](cdna2/plugin.py) and vLLM's allocator, scheduler, grouping and cache eviction. General plugins can register out-of-tree models through the [vLLM plugin API](https://docs.vllm.ai/en/latest/design/plugin_system/). The [layout resolver](staging/vllm-0.35.0/vllm/v1/attention/backends/utils.py#L312) requires compatible backends. Check the resolved block-first order, shape, stride and group counts on every supported release.
- A future opt-in plugin would still need the 388-byte full-attention descriptor, an eight-token convolution page, aligned K/V/scale views and fused value-only writes and reads. Check page copies, graph replay, numerical accuracy and latency with real workers. Keep BF16 as the fallback. No need for a platform override or custom grouping hook in this rehearsal.
- Avoid separate resizable allocators. The [coordinator](staging/vllm-0.35.0/vllm/v1/core/kv_cache_coordinator.py#L110) constructs a common pool. Replacing that contract would couple the plugin to allocation, admission and worker addressing. The CPU harness extracts hash-checked vLLM definitions to avoid importing the engine. Its test scaffolding stays out of serving.

## Reproduce

Use the pinned vLLM 0.35.0 tree and CPU PyTorch. Choose a fresh JSON path. The [saved local results](runs/mini-v8-shared/verified.json) include exact sizes, pool transitions and layout checks. The [focused tests](tests/tiers/cpu/test_mini_v8_shared_cpu.py) include 500 seeded table changes and a complete block exchange.

```powershell
.\staging\dflash-cpu\Scripts\python.exe -B -m scripts.mini_v8_shared_cpu runs/mini-v8-shared/new.json
.\.venv\Scripts\python.exe -B -m pytest -q tests/tiers/cpu/test_mini_v8_shared_cpu.py
```
