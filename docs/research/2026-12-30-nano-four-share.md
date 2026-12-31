# Share projection weights across four short Nano requests

30 December 2026 UTC · [Issue #294](https://github.com/n1024829/vllm-mi250/issues/294)

**Retain for fused four-row experiments.** Aggregate throughput reached 19.34–19.40 output tokens/s on one MI210. The gain was 14.20–16.70% across matched pairs. All four users improved decode by at least 16.48%. The largest first-token regression was 0.91%.

## Protocol and earlier failures

[Job 12695](2026-12-28-nano-c4-dense.md) remains rejected. One reverse TTFT comparison exceeded the 5% allowance by 0.656 ms. Job 12947 stopped before candidate timing. Its audit applied the 26-token prompt assertion to the four-row decode kernel. Preserve both failures. The repaired observer separates these invocations and rejected 16 injected faults. Job 13041 ran the complete comparison with unchanged kernels and gates.

Use private integration `6548e7f84c8dbcad8202b36789dc51a9436e9f60` on TP1 with [installed prefill](https://github.com/n1024829/vllm-mi250/commit/7d03ed6), 4,096 context, 512-token budget, 0.94 memory fraction and four slots. Hold stock geometry, convolution/SiLU, gated RMS and [residual fusion from 12903](2026-12-29-nano-residual.md) fixed. Disable MTP and prefix reuse. A uses the original 1,184 row products. B uses [layout C](https://github.com/n1024829/vllm-mi250/blob/6bed8482badae966d28aca4fae64b14a680dc904/scripts/nano_c4_dense.py) for 296 four-row projections, sharing loads for 224 products of width at least 128. Preserve independent ordered FP32 accumulators, BF16 weights and rounding. Leave the prompt, head and one-row fallback alone.

Run fresh A1, B1, B2, A2 workers. Submit the short English, code, French and maths prompts simultaneously in forward then reverse order in every worker. For each arrival exclude the audit and one warm-up. Measure three bursts of four 64-token outputs without timers inside the model. Require disjoint aggregate throughput ranges, at least 3% median gain, at most 1% median decode loss and 5% TTFT regression per user, with no increase in peak allocation for each pair.

## Correctness and recovery

All arms selected `wide16_expert128` on 26 prompt rows, with 64 tiled projections and 28 streamed calls each for expert W1 and W2. Both B workers dispatched all 296 replacements at warm-up and capture. Both A workers dispatched zero. All executed 128 convolution and RMS calls each, 72 residual writes consumed on first read and 29 standalone reads.

Short serial and simultaneous state matched. Each arrival reproduced all four control completions, stop reasons and chosen scores within 0.10 nat. Output records matched exactly across arms, including the reversed ordering by request. The seven-step prefix matched the start of the 63-step trace. Recurrent and convolution state, attention, selected routes and model histories matched the paired control. Forward records also reproduced 12903.

Cancellation of three requests and refill while the survivor ran recovered widths 4, 1, 4 for 4, 4 and 54 calls respectively. All four completed. All 662 usable blocks returned to the pool with the reserved block intact. Every timed burst reused the graph for 63 replays. Invalidation and fresh simultaneous checks succeeded, and A2 restored the original projections. Omit the substitution and rebuild the graph to roll back.

## Results

Median (minimum–maximum). Aggregate is 256 tokens divided by final completion time. Each user had identical timing statistics within a burst series because all four advanced together. Decode counts 63 intervals after first delivery. Mapped cache stayed at 4,930,404,352 bytes across all workers. Peak allocation was unchanged within each arrival. Minimum free device memory fell 6 MiB in B.

| Arrival | Worker | Burst s | Aggregate tokens/s | TTFT s | Decode per user tokens/s | Peak MiB | Min free MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| forward | A1 | 15.398 (15.395–15.401) | 16.626 (16.622–16.629) | 1.933 (1.933–1.935) | 4.679 (4.678–4.680) | 54734.334 | 4556 |
| forward | B1 | 13.194 (13.193–13.198) | 19.402 (19.397–19.404) | 1.727 (1.725–1.728) | 5.493 (5.493–5.494) | 54734.334 | 4550 |
| forward | B2 | 13.208 (13.207–13.209) | 19.382 (19.380–19.383) | 1.720 (1.719–1.722) | 5.484 (5.484–5.484) | 54734.334 | 4550 |
| forward | A2 | 15.084 (15.083–15.087) | 16.972 (16.969–16.972) | 1.704 (1.702–1.705) | 4.708 (4.708–4.709) | 54734.334 | 4556 |
| reverse | A1 | 15.432 (15.432–15.433) | 16.589 (16.588–16.589) | 1.939 (1.935–1.941) | 4.669 (4.668–4.670) | 54654.334 | 3918 |
| reverse | B1 | 13.227 (13.224–13.228) | 19.355 (19.353–19.359) | 1.740 (1.738–1.742) | 5.485 (5.484–5.485) | 54654.334 | 3912 |
| reverse | B2 | 13.235 (13.235–13.238) | 19.342 (19.338–19.343) | 1.734 (1.732–1.735) | 5.477 (5.477–5.477) | 54654.334 | 3912 |
| reverse | A2 | 15.255 (15.248–15.257) | 16.781 (16.779–16.789) | 1.725 (1.717–1.727) | 4.656 (4.656–4.656) | 54654.334 | 3918 |

| Arrival | Order | Aggregate | Decode per user | TTFT | Completion |
| --- | --- | ---: | ---: | ---: | ---: |
| forward | AB | +16.70% | +17.41% | -10.67% | -14.31% |
| forward | BA | +14.20% | +16.48% | +0.91% | -12.44% |
| reverse | AB | +16.67% | +17.48% | -10.30% | -14.29% |
| reverse | BA | +15.26% | +17.62% | +0.51% | -13.24% |

## Excluded timing probe

One warm-up per worker and arrival, in milliseconds. Measure prompt forward and a later replay (fifth graph invocation) using host time and device events. Outside is first-step host time less prompt host time. First delivery starts at entry to the diagnostic. The intervals overlap.

| Arrival | Worker | First delivery | First step | Outside | Prompt host | Prompt GPU | Replay host | Replay GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forward | A1 | 2373.50 | 1903.75 | 18.32 | 1885.43 | 1888.35 | 211.34 | 178.15 |
| forward | B1 | 2070.22 | 1696.09 | 16.63 | 1679.46 | 1682.42 | 179.41 | 146.20 |
| forward | B2 | 2059.93 | 1686.41 | 16.56 | 1669.85 | 1672.81 | 179.68 | 146.43 |
| forward | A2 | 2101.27 | 1672.58 | 16.40 | 1656.18 | 1659.23 | 209.50 | 178.63 |
| reverse | A1 | 2366.91 | 1915.76 | 17.69 | 1898.07 | 1901.01 | 211.68 | 178.56 |
| reverse | B1 | 2077.96 | 1713.86 | 16.68 | 1697.17 | 1700.15 | 179.98 | 146.46 |
| reverse | B2 | 2071.93 | 1708.59 | 16.69 | 1691.90 | 1694.85 | 180.13 | 146.43 |
| reverse | A2 | 2101.39 | 1689.35 | 16.67 | 1672.68 | 1675.64 | 211.99 | 178.17 |

Sampled GPU replay fell from 178.15–178.63 to 146.20–146.46 ms. Prompt GPU time varied by over 200 ms between the two controls. The replacement begins after prompt processing, so the first-order TTFT gain cannot be credited to shared loads. Even the less favorable BA comparison cleared every gate. These equal-length bursts do not establish fairness with mixed lengths or acceleration on long prompts.

Job 13041 completed 0:0 with no visible overlapping allocation on the node. Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA-256 `ecaf2a0b3fb6d9f5cf30976c6ef4e578a818402fa6bea14f1cfc02dbe1aba6bc`, checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`. This evidence describes the tested private composition only. No serving changes.
