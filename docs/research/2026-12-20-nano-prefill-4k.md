# M2.5 · Ordered Nano TP1 prefill · 20 December 2026

**CPU preflight only.** Based on the corrected [MI210 result](2026-12-20-nano-4k-mi210.md) at `23d00c9afcca69349bbb057a8ea24f10c168455f`. A1 took 134.89 seconds to first token for 4,088 input tokens (33.0 ms/input). HTTP took 137.45 seconds for the whole request. A2 took 169.58 seconds for mixed work. These are different workloads. There is no measured component breakdown or new speed result.

## Where the work goes

Estimate one unpadded request with seven chunks of 512 and one of 504. Assume each attention maximum is the actual chunk end. A larger scheduler bound can increase padded work. Counts come from the [layer inventory](../../src/vllm_cdna2/models/mistral5_nano/layout.py), [ordered recurrence](../../src/vllm_cdna2/models/mistral5_nano/ordered_device.py) and [attention](../../src/vllm_cdna2/models/mistral5_nano/ordered_attention.py). Bytes below are logical accesses before caching.

| Source | Estimated work for the prompt | Decision |
|---|---|---|
| 32 GDP layers | 130,816 token steps. Each launches decay, two normalizations and four ordered products, so at least 915,712 launches before copies. Four dots per 24 × 64 × 128 state give 102.88 billion FMAs. | Batch normalization and keep state inside one wave per head. Three kernels per layer and chunk give 768 launches before copies. |
| 8 sparse layers | 50,208,768 causal query/key pairs after capping each prefix at 2,048. Rounding widths to 512, 1,024 and six lots of 2,048 gives 56,492,032 padded pairs. Two 16 × 256 products per pair give 462.78 billion FMAs and 1.85 TB of logical FP32 operand reads. | Replace 4,088 groups of eight with 512 groups of at most 64 queries. Tile independent output columns. Retain all ordered dots. |
| Gather and softmax | Old FP8 lookup indices alone expand to 231 GB of int64 over the prompt. A softmax FP64 temporary totals 7.23 GB. Summing groups of eight weights costs about 883k eager additions. | Direct packed page loads and one transpose on unpack. Same vector exponential and ordered sums across wider batches, about 111k additions. |
| Sparse index | Beyond 2,048, four 128-wide index heads over about 54.23 million padded pairs, or 27.77 billion products plus stable selection. | Keep the scalar index, ties, selection order and original cache writes. |
| Projections | GDP linears alone use 8.06 trillion products. Other non-expert linears including router, sparse, dense and shared paths add 5.77 trillion. The 28 routed blocks choose 10 of 512 experts per row, giving 7.20 trillion more products (2 × 768 × 4,096 per route) and 3.83 TB of packed weights and scales before reuse. | Largest arithmetic cost. Preserve panel boundaries, eight-way BF16 sums, four-way expert sums, biased stable ranking and original gains. A generic matrix multiply or regrouped reduction needs separate evidence. |

The [earlier short diagnostic](2026-12-19-nano-ordered-mi210.md) measured 3.24 eager versus 15.32–15.37 replayed decode tokens/s. It motivates investigating launch overhead but cannot predict prefill savings. At an illustrative 10 µs of exposed latency each, 915,712 launches cost 9.16 s. Launch removal alone would need about 98 µs per eliminated GDP launch to save 89.89 s. Strided reads, dependent instructions and projection throughput need device profiles. Hitting 45 s requires a 66.6% reduction, then 15 s requires an 88.9% reduction from A1. Both are experimental objectives.

## Review before device qualification

The first implementation used the widest peer's padded length in both products. With an active one-key peer beside a 4K request that meant 2,048 value steps for a single nonzero weight. The revised path verifies that live keys form a packed prefix, skips wholly masked 64-key tiles in unpack and score, and stops the value loop at the exact live length. It zeroes the partial tile and skipped scores. Null queries keep one finite softmax entry and read no KV scratch.

Across the isolated prompt, rounding each capped prefix up to 64 gives 50,724,864 score pairs. Mixing uses all 50,208,768 live pairs. Multiplying their sum by 16 × 256 gives 413.42 billion FMAs, **10.7% fewer attention product FMAs** than the padded estimate above. Softmax still operates on the padded width. Check the effect of extra bounds checks and variable loop lengths on the device, especially for full-width queries. No runtime improvement has been measured.

The CPU interpreter tests use NaNs in skipped tiles and masked values, include lengths 0, 1, 7, 25, 256, 257 and 2,048, and check the null query beside live requests. Reject truncated selections and holes before using a prefix length.

## Arithmetic and memory

- [GDP](../../src/vllm_cdna2/models/mistral5_nano/prefill.py) handles one non-speculative request window of 17–512 rows. Each of 64 lanes owns 128 FP32 words. It applies decay once, performs three successive error updates and divides the readout by rounded √128. Only dot products use explicit FMA. The original convolution, vector SiLU, table lookup including the Linux softplus tail, gate and RMS stay shared. The existing scheduler commits the final memory and last three convolution rows per request.
- One memory is 0.75 MiB. Twelve state reads/writes per old step amount to about 1,150 GiB, versus 384 MiB for chunk entry and exit, excluding cache copies. Normalized Q and K together cost 24 MiB at 512 rows. The original 16,896-wide convolution processes 2.21 billion values. One full FP64 temporary costs 66 MiB per chunk, 17.68 GB summed across layers and chunks. Avoid replacing this arithmetic before profiling it.
- [Attention](../../src/vllm_cdna2/models/mistral5_nano/prefill_attention.py) takes batches above 16 rows with padded width ≥64. It uses the same causal locations as decode. Short peers keep chronological keys, pads have a single zero value and paired sums depend on each row's live length. Above 256 live keys the corrected serial convention remains. Each score wave reads adjacent transposed keys instead of a 512-float stride. At full width the score grid grows from 128 waves to 32,768 and the value mix from 128 to 4,096.
- At 64 × 2,048, score consumes transposed K before the same stream unpacks V into the same 128 MiB buffer. Each score or probability tensor costs 8 MiB and each full FP64 softmax temporary 16 MiB. Release probabilities after mix. This saves one 128 MiB allocation at the cost of a second page address lookup and one extra launch per group (512 extra launches for 4,088 tokens).

## GPU risk review on CPU

The pinned Triton interpreter matched the original ordered kernels bit for bit on a 17-token GDP window with nonzero initial state, normalized inputs and zero-vector cases (all 64 lanes of one head, every BF16 readout and final FP32 memory). Nonuniform attention also matched the original gather and ordered products with 64, one and zero live keys side by side. Poisoned scratch checks cover both layouts. The compiler lowered the readout division to FP32 in both GDP kernels with the same rounded divisor. Keep the explicit ordered FMAs and separate update operations. Interpreter rounding and device instruction behavior still require comparison on hardware.

The [offline compiler test](../../tests/runtime_cpu/test_nano_prefill_4k.py) covers generic and aligned gfx90a specializations across all six attention widths and GDP. All 63 code objects reported wave64, zero private segment bytes and zero scalar and vector register spills. The table shows the aligned pointer cases.

| Kernel | Vector registers | Scalar registers |
|---|---:|---:|
| GDP chunk | 270 including 14 accumulator registers | 39 |
| Key unpack / value unpack, generic stride | 46 / 18 | 28 / 28 |
| Key unpack / value unpack, stride divisible by 16 | 32 / 20 | 28 / 28 |
| Score / mix | 23–24 / 16 | 24–26 / 36–40 |

GDP has only 24 waves per launch. The accumulator moves, long dependency chains and limited parallelism can still dominate even with zero reported spills. Trying different cache policies and volatile key reloads did not lower the count. Keep the original recurrence and measure wave utilization and latency before tuning further. With generic stride and aligned pointers, key unpack grew from 37 vector registers for the previous combined unpack to 46. Check both unpack times together and verify the actual runtime specializations.

Estimated peaks count unique live storage in PyTorch meta tensor simulations of the indicated operations. Both include the existing vector exponential and FP64 temporaries. The attention simulation includes two successive full groups, scores, output, page indices and live mask. The convolution simulation starts at the projected rows and includes history, kernel, four terms and SiLU.

| Region | Before | After | What changed |
|---|---:|---:|---|
| Attention through softmax | 392.1 MiB | 256.1 MiB | Share KV scratch and release the previous probability tensor |
| Convolution through SiLU, 512 rows | 734.5 MiB | 586.0 MiB | Release 132 MiB of terms and 16.5 MiB of projected rows after summation |

The summed FP32 activation also releases 33 MiB before recurrence. The regional peaks occur at different times and exclude the rest of the model, caches, allocator overhead and concurrent work. A1 reported 54.16 GiB allocated at peak and 4.35 GiB free at the end. The latter does not guarantee peak headroom. Measure allocated and reserved peaks and check for fragmentation with both slots active.

## Handoff and verification

Set `VLLM_CDNA2_NANO_PREFILL_4K=1` only on the [audited](2026-12-20-nano-4k.md) eager TP1 target with `VLLM_CDNA2_NANO_4K=1`. Default is 0. The model constructor validates the flag before allocating the bank, rejects drafts and speculation when enabled and passes the validated setting through weight loading. This covers direct construction outside the runner, including malformed flags with the base candidate disabled.

M2.4 owns optional local decode replay. M2.6 propagates both flags and checks dispatch. Keep graph replay off for attribution, then qualify combinations separately. No profile, launcher, lock or reference changes.

For the [M2.4 controller](https://github.com/n1024829/vllm-mi250/pull/8) at `dfae312` and [M2.6 runner](https://github.com/n1024829/vllm-mi250/pull/10) at `eef305e`, measure integer deltas of `target.decode_graph.replay_count` and `target.model.ordered.prefill_count` around each direct request. The prefill counter increments once per successful optimized GDP window or attention batch outside capture. Each disabled path contributes zero. HTTP runs separately and cannot supply direct dispatch evidence.

| Fixed request | Graph enabled | Prefill enabled |
|---|---:|---:|
| Warm English or code, 64 outputs | 63 | 0 |
| Warm 62/63-row suffix, eight outputs | 7 | 40 |
| Isolated 4,088 + 8 after short requests | 6 after one cold warmup | 320 |

The boundary comprises seven 512-row chunks and a 504-row tail. Each runs 32 GDP and eight sparse layers. These counts are specific to the fixtures. A mixed schedule can split GDP by request, and a 17–32-row prompt with padded width below 64 can run optimized GDP with eager attention.

CPU checks cover flag parsing, mixed chunk commits and counter behavior. The pinned interpreter checks exact synthetic readouts and final FP32 memory across two chunks, strided FP8 pages, both attention products, the paired edge and 2,048-key serial case. Its BF16 stores truncate. Device comparisons must use the unchanged reference rounding. Offline gfx90a compilation produced code objects without private scratch for the tested signatures. High register pressure, few concurrent GDP waves, compiler specialization, occupancy and real-device arithmetic remain open.

## Proposed device experiment

Allow **120 GPU minutes** on a pre-staged MI210 only after separate approval. Estimate 20 minutes for four fresh starts and compilation, 55 for parity and traces, 30 for matched timing and profiling and 15 for contingency and rollback. Stop before exceeding the approved budget. An incomplete pair cannot establish speed.

1. Pin the same wheel, image, weights, tokenizer, AVX2 dispatch, BF16, greedy sampling, scalar index, 4,096 context, 512 scheduled tokens, two slots and no prefix cache. Compare off → on and on → off with fresh engines. Verify counter deltas and retain launch metadata privately.
2. Gate timing on two clean passes per arm with exact IDs and stops, finite scores and ≤0.10 nat absolute gap per decision against both independent references (40 and 320 decisions). Compare traces, routes, cache bytes, GDP state and continuation across boundaries against corrected eager. Check 16/17, 511/512/513, 2,047/2,048/2,049, 4,088 + 8, both mixed request orders, natural stops and recovery. Require independent long histories for quality claims. The synthetic boundary is only a consistency test.
3. After parity, collect three untraced warmed repetitions per launch with identical input IDs. Report TTFT and total time median and min–max separately by order, decode rate, memory and per-chunk deltas. Require lower median boundary TTFT in both orders with unchanged parity and no OOM. Separately profile first and last chunks, kernel counts, launch gaps, register spills, page unpack, index/sort, score, softmax, mix, normalization, GDP, projection families and routing. Exclude synchronization and profiler runs from timing.
4. On mismatch, missing dispatch, memory failure or regression, stop. Remove the prefill flag or set it to 0, restart the corrected eager target with graphs off, recheck known IDs, scores, health and zero dispatch delta. Leave production routing unchanged.
