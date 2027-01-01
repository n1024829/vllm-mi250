# Nano expert scheduling on MI210

**1 January 2027 · Diagnostic only.** Keep the original schedule. Neither sorted tail passed both launch orders. The grouped 512-row experiment stopped at the exact check. The branch removes all three experiments and restores the source and tests from `441a25f`.

[Issue and isolation amendment](https://github.com/n1024829/vllm-mi250/issues/474) · [Registered comparison](https://github.com/n1024829/vllm-mi250/issues/474#issuecomment-8280997795) · [Tested tail implementation](https://github.com/n1024829/vllm-mi250/blob/a9880dabd1aa9210ef3463c13e0acaecb0b85ac3/scripts/nano_expert_schedule.py)

## Correctness and recovery

- [13324](https://github.com/n1024829/vllm-mi250/pull/506#issuecomment-8285489771) at `e2f5bd9` failed the split-lane W1 cancellation witness. Both grouped schedules returned BF16 word 15488 at offset zero after repair. Ordered returned 15489. Stop there for 512. The 504 and 384 ordered tails each passed both synthetic projections and a skewed packed block. Preserve #421, #442 and the interpreter failure.
- [13332](https://github.com/n1024829/vllm-mi250/pull/506#issuecomment-8286427890) at `a9880dab` checked real routes on both capped fixtures. All 28 tail blocks matched IDs, gains, prepared operands, projection words and combine. Six workers matched decode states, scores, tokens, stops, cancellation, refill and rebuilt rollback. Instrumented peaks were 53.911 GiB allocated and 54.531 GiB reserved. The seven unchanged grouped chunks in each request retain the known exactness limitation.
- [13335](https://github.com/n1024829/vllm-mi250/pull/506#issuecomment-8286985635) ended on SIGKILL after 339 seconds with zero timing samples. A CPU allocation overlapped for 126 seconds. The cause remains unknown. Only the single authorised isolated run below contributes timings.

## Isolated timing screen

MI210 job 13361 ran from 22:10:49 to 22:52:47 CET on 1 January. Slurm recorded COMPLETED with exit 0:0. The exclusive allocation accounted for 64 CPUs, with the task pinned to four logical CPUs and one GPU assigned. Startup and full-interval accounting across partitions showed zero visible overlapping allocations, including CPU jobs. Job 13357 finished 75 seconds before startup. Job 13363 started 62 seconds after completion.

Use TP1 with one request, a 4096-token limit, 512-row chunks, scalar exhaustive indexing, fused convolution, packed softmax and fixed residuals. Disable MTP and prefix reuse. Arm A uses width zero. Arm B sorts ten slots per token stably by expert once for W1 and W2, then writes to the original slots. Both keep MXFP4/E8M0 weights, emulated MXFP8 inputs and FP32 accumulation. TTFT includes sorting, unpacking, scratch, padding, repair and launches.

Each worker started fresh, including caches. All 40 short controls passed. Every warm-up verified 56 ordered (A) or sorted (B) tail launches. All eight warm-ups and 24 timed requests matched the frozen token IDs and length stops. Timed requests replayed the graph 7 or 127 times respectively. Both A2 workers rebuilt the original path and reproduced the controls.

Medians [minimum, maximum] over three uninstrumented trials per worker after one excluded warm-up. Prompt rate divides input length by time to first token. Decode excludes the first token. The first four workers ran 4088 + 8, the last four ran 3968 + 128.

| Tail | Arm | TTFT (s) | Prompt (tokens/s) | Decode (tokens/s) | Elapsed (s) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 504 | A1 | 12.40210 [12.39952, 12.40362] | 329.622 [329.581, 329.690] | 16.472 [16.464, 16.476] | 12.827 [12.825, 12.828] |
| 504 | B1 | 12.38800 [12.38334, 12.38818] | 329.997 [329.992, 330.121] | 16.308 [16.300, 16.319] | 12.817 [12.813, 12.818] |
| 504 | B2 | 12.40662 [12.40364, 12.40933] | 329.501 [329.430, 329.581] | 16.268 [16.255, 16.278] | 12.837 [12.834, 12.840] |
| 504 | A2 | 12.40041 [12.39641, 12.40280] | 329.667 [329.603, 329.773] | 16.486 [16.477, 16.493] | 12.825 [12.821, 12.827] |
| 384 | A1 | 12.23119 [12.23050, 12.23243] | 324.417 [324.384, 324.435] | 16.371 [16.370, 16.372] | 19.989 [19.988, 19.990] |
| 384 | B1 | 12.23007 [12.22857, 12.23010] | 324.446 [324.445, 324.486] | 16.221 [16.220, 16.221] | 20.060 [20.058, 20.060] |
| 384 | B2 | 12.22123 [12.21864, 12.22318] | 324.681 [324.629, 324.750] | 16.397 [16.391, 16.399] | 19.967 [19.965, 19.969] |
| 384 | A2 | 12.22992 [12.22973, 12.23092] | 324.450 [324.424, 324.455] | 16.361 [16.359, 16.363] | 19.993 [19.991, 19.993] |

Each order required the slowest B TTFT below the fastest A TTFT, lower median elapsed time, at most 2% median decode loss and no reserved peak increase. Both widths met the decode and memory limits in both orders. All measured trials peaked at 57,543,880,192 bytes allocated and 57,801,703,424 bytes reserved. Each worker initially saw 68,652,367,872 bytes free of 68,702,699,520.

- **504** passed A1 → B1. In B2 → A2 even the fastest B TTFT exceeded the slowest A. Median elapsed increased by 11.82 ms.
- **384** passed B2 → A2. In A1 → B1 the 1.11 ms median TTFT reduction came with a 71.02 ms increase in median elapsed time.

Retire both. The 324–330 prompt tokens/s seen here leave [#391](https://github.com/n1024829/vllm-mi250/issues/391) open. No capacity expansion, speedup, grouped equivalence or held-out quality claim. Any future finalist still needs #105, #391 and two clean qualification passes. No retry under this amendment.

## Run identities

- Revision `a9880dabd1aa9210ef3463c13e0acaecb0b85ac3` on `441a25f32fb79f107b66f399d58827c2abe0029f`, checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, installed wheel SHA-256 `018da6fc1bc63e4dfca41864c46811aa1adf89887884cd640c28044b8b3eaae6`.
- Torch 2.13.0+rocm10.1.0, HIP 7.16.26385 and Triton 3.8.0. Two Python 3.12.16 checks agreed on the sample records and verdicts. Checks digest `506a9879df2e514c296964ef987a47d78b46c34c44a19e4b55bcc30a3987a634`.
