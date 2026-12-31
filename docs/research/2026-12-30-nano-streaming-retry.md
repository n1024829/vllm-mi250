# Streaming the ordered Nano experts on the fused short graph

**Retain the 128-wide load for one-row experiments.** Job 12905 on 30 December 2026 UTC raised target-only decode from 26.250–26.299 to 26.783–26.829 tokens/s on one MI210. The gain held on English and code in both orders. It is specific to this composition.

## Why repeat the comparison

[The old 0.46–0.77% result](https://github.com/n1024829/vllm-mi250/pull/68) stands. Expert share grew from 7.57–7.59% to 9.82–10.10% in [the retained graph profile](https://github.com/n1024829/vllm-mi250/pull/275). That triggered one [predeclared comparison](https://github.com/n1024829/vllm-mi250/issues/285). No sweep.

Hold the [installed graph](https://github.com/n1024829/vllm-mi250/pull/268), [signed panels](https://github.com/n1024829/vllm-mi250/pull/286) and [combined residual chain](https://github.com/n1024829/vllm-mi250/pull/283) fixed. G uses 32-wide loads. Both arms cover 16 output rows per tile. H uses the existing 128-wide loads with four ordered groups of 32. Preserve the checkpoint, rounding and expert order. No runtime selector changes.

## Checks and rollback

Use TP1 with a 4,096-token limit, a budget of 512, the cached FP32 vocabulary head and the #104 loop. Run fresh G1 H1 H2 G2 workers. Test five controls before and after each arm. Verify 28 W1 and 28 W2 sites on warm-up and capture. Check exact BF16 intermediates, including two matching 139-step histories from different starting states. Check residuals, routes, attention, recurrence, token IDs, scores, top two and stops. Both expert kernels reported zero spills. Register counts rose from 42 to 84 each and shared memory rose from 1,024 to 4,096 bytes. Verify graph replay throughout and restore the original dispatch. G2 repeats G in a fresh worker.

## Timings

Use six English and seven code prompt tokens, one excluded scored warm-up then three unscored 64-output trials. Decode divides 63 by the first-to-last token interval. Values are medians with ranges. Peak and reservation give the maxima.

| Input | Arm | Decode tokens/s | TTFT (s) | Elapsed (s) | Peak MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | --- |
| english | G1 | 26.298 (26.296–26.300) | 0.212 (0.212–0.212) | 2.608 (2.608–2.608) | 57668.05 | 57816.00 |
| english | H1 | 26.818 (26.817–26.820) | 0.208 (0.208–0.208) | 2.557 (2.557–2.558) | 57668.05 | 57816.00 |
| english | H2 | 26.789 (26.781–26.790) | 0.208 (0.208–0.208) | 2.560 (2.560–2.561) | 57668.05 | 57816.00 |
| english | G2 | 26.250 (26.244–26.251) | 0.213 (0.212–0.213) | 2.613 (2.613–2.613) | 57668.05 | 57816.00 |
| code | G1 | 26.299 (26.298–26.304) | 0.246 (0.246–0.246) | 2.642 (2.641–2.642) | 57668.06 | 57816.00 |
| code | H1 | 26.828 (26.827–26.831) | 0.241 (0.241–0.241) | 2.590 (2.589–2.590) | 57668.06 | 57816.00 |
| code | H2 | 26.783 (26.780–26.790) | 0.241 (0.241–0.241) | 2.594 (2.593–2.594) | 57668.06 | 57816.00 |
| code | G2 | 26.265 (26.254–26.266) | 0.246 (0.246–0.247) | 2.645 (2.645–2.646) | 57668.06 | 57816.00 |

All four candidate minima exceeded the corresponding control maxima. Median decode improved 1.97–2.05%, TTFT fell 1.90–2.03% and elapsed fell 1.94–2.02%. Peak allocation and reservation stayed fixed. These diagnostic results cover one short request. They do not qualify concurrency, native MTP or a production default.

Private integration `71c533b7c71f1e66ddc28670faa7a29441e9595c`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `3e7093a5da519a36f94c9d0e145d19c6c3df1d06012b2f3576cef3c093b46bec`. The default profile uses checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and scalar indexing. No prefix reuse or speculation. Slurm recorded zero exit status and no visible overlapping allocations on the node.
