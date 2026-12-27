# Mistral 5 Nano prefill and timing · 27 December 2026

[Job 12422](https://github.com/n1024829/vllm-mi250/pull/91#issuecomment-8114825830)
ran the full four-arm C1 workload at `10dbcfe4911312b9180cc19fc9e8178423873c8d`
on one MI210, TP1, 4K ordered graph, no prefix reuse or speculation.
**Offline qualification failed.** A ROCm fill and GEMM appeared in different
positions in the decode sequences. All 16 replay assignments were rejected.
Do not infer a decode component ranking or change defaults from this run.

All 16 prefill summaries passed individual validation. Projections ranked first
on every prompt. The long-prompt results point to projection kernels first and
MXFP4 expert kernels second. These are instrumented GPU busy intervals,
with possible overlap. They do not measure memory bandwidth or occupancy.

| Prompt tokens | Projection busy time | MXFP4 expert busy time |
| --- | ---: | ---: |
| 4,088 | 26.97–27.10 s | 15.31 s |
| 3,968 | 26.20–26.37 s | 15.31–15.32 s |

## Uninstrumented decode

Each cell gives median tokens/s and the minimum–maximum over three trials.
Columns follow launch order. Candidate enables convolution/SiLU and gated RMS.
Control disables both. Timed output digests, stop reasons and lengths matched
across the 12 trials for each prompt.

| Prompt | Control 1 | Candidate 1 | Candidate 2 | Control 2 |
| --- | --- | --- | --- | --- |
| English | 13.280 (13.275–13.280) | 15.213 (15.212–15.213) | 15.198 (15.197–15.201) | 13.215 (13.215–13.216) |
| Code | 13.285 (13.275–13.288) | 15.205 (15.200–15.207) | 15.344 (15.340–15.346) | 13.212 (13.211–13.215) |
| 4,088 | 11.230 (11.221–11.236) | 12.580 (12.572–12.580) | 12.658 (12.655–12.659) | 11.169 (11.166–11.170) |
| 3,968 | 11.184 (11.182–11.185) | 12.514 (12.514–12.515) | 12.613 (12.613–12.616) | 11.135 (11.131–11.137) |

## Reproduction

See the [protocol](2026-12-26-nano-profiling.md). Roll back by disabling
both fusion flags and the profiling runner. Raw evidence stays outside Git.

| Artifact | SHA-256 |
| --- | --- |
| Pinned SIF | `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96` |
| Wheel | `3e65d206876fe7cff41612a80f3fbb6cf753f4f7bbbca78add0ef61362d1788d` |
| Kit | `d18e2ae38d150c4d2d862a309e8cd083884dcb2e73cdf7d629c61f913e763428` |
