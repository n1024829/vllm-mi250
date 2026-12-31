# Four simultaneous Nano requests with ordered convolution and gated RMS

**Retain for four-row experiments.** On one MI210, aggregate throughput rose 16.70% and 19.59% in the two orders. Each user's steady decode rate rose 18.88% and 20.40%. All four completed about 2.6–3.0 seconds earlier. The extra work of four requests and the time to first token make this a different metric from the single-request #104 benchmark.

## Scope and controls

Job 12890, 29 December 2026 UTC, tested [66f9f86](https://github.com/n1024829/vllm-mi250/commit/66f9f86) with the #211 geometry harness. Job 12853 had rejected the narrow geometry, so both arms use stock geometry. A uses the original ordered graph. B scopes [the existing convolution with SiLU and gated RMS pair](../../scripts/nano_c4_fusion.py) to the four-row body during warm-up and capture. The one-row drain and prompt path stay unchanged. No serving selector changes.

Private integration `5f32c15c83f759ac926121563a8f271fb13421ac`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `3d259bce3c1bde3c77a53a796f5c08a0eb455c955656769cb4dfe61ff84d56d8`. The default profile uses checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and scalar indexing. No prefix reuse or speculation. Slurm reported exit code zero and no visible overlapping allocations on the node.

Use TP1 with four slots, a 4,096-token limit, a budget of 512 batched tokens and 0.94 memory utilization. Enable the 4K graph and both C4 switches with 4K prefill disabled. Match #211 thread placement on four allocated CPU cores. Require exactly 128 calls of each fused kernel in each four-row warm-up and capture in B and none in A.

## Correctness and recovery

- Verify five short controls in each process. Compare serial state against four simultaneous requests over eight outputs. Check four distinct scored histories over 64 outputs each. All arms matched the same seven-step prefix and 63-step fingerprints for indices, probabilities, attention outputs, routes, convolution and readout words.
- Cancel three requests, drain one and refill with overlap. The replay widths and step counts were four for four steps, one for four and four for 54 in every arm. Check the null block across 72 cache tensors, idle state and cache release.
- Invalidate and rebuild the graph after auditing. Warm once, then run three scored trials without observers. Require the same captured body and head throughout and 63 replays per trial. Restore the original dispatcher, discard the graphs and repeat the simultaneous controls. A2 starts a fresh control process.

## Measurements

Fresh workers ran A1 B1 B2 A2. Medians and ranges are per arm. English, code, French and maths had identical per-user statistics within each arm because the scheduler delivered all four outputs together. The user columns therefore give each of the four measurements. Aggregate throughput divides 256 output tokens by wall time through the last completion. Per-user decode divides 63 intervals by time from first to last token.

| Arm | Total tokens/s | Each user tokens/s | Each TTFT (s) | Each completion (s) | Free MiB |
| --- | --- | --- | --- | --- | --- |
| A1 | 14.238 (14.228–14.246) | 3.882 (3.881–3.883) | 1.752 (1.739–1.766) | 17.980 (17.971–17.992) | 4586 |
| B1 | 16.616 (16.607–16.618) | 4.615 (4.614–4.616) | 1.757 (1.755–1.760) | 15.407 (15.405–15.415) | 4578 |
| B2 | 16.767 (16.765–16.769) | 4.658 (4.658–4.658) | 1.742 (1.742–1.744) | 15.268 (15.266–15.270) | 4578 |
| A2 | 14.020 (14.011–14.199) | 3.869 (3.867–3.869) | 1.975 (1.745–1.978) | 18.260 (18.030–18.272) | 4586 |

The candidate minima exceeded the control maxima for per-user decode and aggregate output in both orders. Median TTFT changed by +0.31% and −11.76%. The second control had a slower first token, so there is no consistent first-token gain. Completion fell 14.31% and 16.38%. All users cleared the [5% regression limits](https://github.com/n1024829/vllm-mi250/issues/277). All arms mapped 4,708 MiB for 664 blocks and peaked at 54,734.33 MiB allocated, with no increase against the 4 MiB allowance. Free memory is the minimum measured snapshot, 8 MiB lower in B.

To roll back, omit the scoped wrapper and create a fresh graph. These are simultaneous short requests. Neither staggered arrivals nor four long requests were timed here. The result cannot establish long-context fairness or a production default.
