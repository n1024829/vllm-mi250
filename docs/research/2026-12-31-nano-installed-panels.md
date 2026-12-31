# Enable ordered parallel panels on the installed Nano short graph

31 December 2026 UTC · [Issue #309](https://github.com/n1024829/vllm-mi250/issues/309)

**Retain the opt-in.** Target-only decode improved by 6.57–6.71% on one MI210. Median first-token latency fell 6.44–6.71%. Peak allocation was identical, with 2 MiB higher reservation.

## Select and restore

Use the [short graph setup](https://github.com/n1024829/vllm-mi250/blob/e1ddfd0604d9e94195abbbcdae650d27b3b85b72/docs/models/mistral5-nano.md#opt-in-short-graph) with the revision tested here. Set `VLLM_CDNA2_NANO_SHORT_GRAPH=panels` and start a fresh worker. Set it back to `1` and restart to recover the original short graph. Unset the variable and restart to disable short replay. Defaults stay unchanged.

Keep TP1, the 4,096-token limit, a budget of 512, two slots and only one live request for this comparison. Use scalar indexing, ordered prefill and graph replay, convolution and SiLU, gated RMS, fused routing and a cached FP32 vocabulary head. Disable speculation, prefix reuse, transfer and alternate prefill kernels.

## What changes

[Issue #309](https://github.com/n1024829/vllm-mi250/issues/309) moves [the #269 kernels](2026-12-29-nano-parallel-panels.md) into the plugin. The layout, activation, quantization and accumulation order are unchanged. During warm-up and capture of the one-row graph at width 128, the dispatcher checks 80 signed MXFP8 projections in checkpoint order. There are 36 each at 4,096 × 3,072 and 3,072 × 4,096 and four each at 12,288 × 3,072 and 3,072 × 12,288. Other shapes keep the original projector.

The first kernel computes ordered FP32 partials for independent panels. The second sums them in the original sequence and converts the result to BF16 at the final store. The installed implementation rejects a missing, repeated or out-of-order site or reported spill. Graph replay runs the captured kernels directly. Neither the residual pair nor expert streaming nor the router fold is part of this comparison.

## Qualification

Use the [#104 workload](2026-12-29-nano-target-baseline.md) with six English and seven code input tokens. Run G1, H1, H2 and G2 in fresh workers. G selects `1`, H selects `panels`. The last G worker checks rollback.

Reuse the 12867 component results after comparing both kernels and their geometry and launch functions. In a separate state audit check all 80 raw matrix and scale pointers, the signed mode, both binary hashes, register counts, shared memory and zero spills. Compare the output bits at every site to the original projector during warm-up. Verify the frozen routes, histories, state, attention and scored decisions. Check five controls before and after the benchmark. The timed graph uses installed dispatch with no panel observer.

Exclude one scored warm-up per worker and prompt, then measure three unscored greedy generations of 64 tokens with EOS enabled. Require all IDs, a length stop and unchanged replay counters relative to the expected schedule. Divide 63 by time from first to last token. Report medians (minimum–maximum) and maximum allocated and reserved memory across trials.

For each prompt and order require at least 2% higher median decode and the slowest H trial faster than the fastest G trial. Require no increase in median elapsed time, at most 5% longer median TTFT and at most 1 MiB extra peak allocation.

## Earlier failure and compiler check

Job 13040 stopped at the H1 assembly hash check. The original and installed files have different locations and line numbers. Recompiling the original and installed versions with separate empty caches reproduced all eight original listing hashes and showed byte-identical executable ELF `.text` sections for each pair. The candidate code was unchanged. Keep both sets of listing hashes and check the installed executable hashes against the original bytes. The paired observer rejected 188 injected faults including changed machine instructions.

Job 13093 repeated the complete comparison at 4d34199. The output, compiler, state and dispatch checks passed, including the final rollback. The extra reservation stayed outside live allocation. All four timing comparisons passed.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | G1 | 22.708 (22.704–22.710) | 248.257 (248.186–248.449) | 3.023 (3.022–3.023) | 57668.050 | 57816.000 |
| English | H1 | 24.199 (24.195–24.200) | 232.272 (232.246–232.426) | 2.836 (2.836–2.836) | 57668.050 | 57818.000 |
| English | H2 | 24.201 (24.199–24.208) | 232.060 (232.023–232.129) | 2.835 (2.835–2.836) | 57668.050 | 57818.000 |
| English | G2 | 22.678 (22.677–22.683) | 248.763 (248.633–249.034) | 3.027 (3.026–3.027) | 57668.050 | 57816.000 |
| Code | G1 | 22.709 (22.709–22.710) | 288.038 (287.864–288.151) | 3.062 (3.062–3.062) | 57668.056 | 57816.000 |
| Code | H1 | 24.204 (24.199–24.207) | 269.310 (269.292–269.507) | 2.872 (2.872–2.873) | 57668.056 | 57818.000 |
| Code | H2 | 24.203 (24.198–24.203) | 269.435 (269.431–269.564) | 2.873 (2.872–2.873) | 57668.056 | 57818.000 |
| Code | G2 | 22.685 (22.683–22.688) | 288.544 (288.356–288.594) | 3.066 (3.065–3.066) | 57668.056 | 57816.000 |

| Input | Order | Decode change | Time saved ms/token | TTFT change | Elapsed change | Peak Δ bytes | Checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| English | GH | +6.565% | +2.713 | -6.439% | -6.183% | 0 | pass |
| English | HG | +6.714% | +2.774 | -6.714% | -6.322% | 0 | pass |
| Code | GH | +6.584% | +2.720 | -6.502% | -6.208% | 0 | pass |
| Code | HG | +6.689% | +2.764 | -6.623% | -6.292% | 0 | pass |

Job 13093 at `4d341996b5e6d9474b985b8b63ac694be6d1387b` used wheel SHA-256 `bb4b0ea7b1ca51f7c089aadeb4ba41b709215f85c3c250b268a9d3dc399134e6`.

The short graph CPU tests and targeted runtime CPU cases passed on main 59042f3 with the isolated patch (57 and 18 tests respectively). The installed timings cover only this configuration. The [router fold experiment](https://github.com/n1024829/vllm-mi250/pull/302) includes additional changes.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The model runs used checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
