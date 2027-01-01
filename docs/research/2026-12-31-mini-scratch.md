# Mini attention scratch initialization · 31 December 2026

**Advance the live merge with mass-only initialization to a checkpoint comparison.** On one MI210, two 4K requests in a 256K reservation took 56.72 µs per attention call, down from 350.35 µs with the same reader and merge clearing both buffers. Compact tables took 53.52 µs with the candidate. The gap between large and compact reservations fell from 290.45 to 3.20 µs.

Job 13237 measured a synthetic TP2 rank layout. These diagnostic timings exclude model execution, inter-rank communication and speculative decoding. The [earlier checkpoint comparison](2026-12-31-mini-q8-quality.md) used the original merge. Neither the live bound nor the new clearing policy has checkpoint qualification. Q16 stays the default.

## Why the values can stay untouched

The [reader](../../src/vllm_cdna2/models/inkling2_mini/q8_reader.py) writes each FP32 partial and its log mass together. The [gated merge](../../src/vllm_cdna2/kernels/common/attention/parity.py) loads a partial only when its weight is positive. Resetting the log masses to negative infinity makes each unwritten partial carry zero weight. The candidate retains that reset and skips zeroing the value buffer. For the two 4K requests this avoids clearing 403,931,136 bytes per replay. The storage remains allocated.

Both arms used the [live merge](2026-12-31-mini-live-merge.md). For each of the 11 [fixtures](../../scripts/mini_reader_rank.py), the same Q8v and live merge code objects ran in both arms and both processes. Their digests and the 22 final output digests matched job 13219. The [probe](../../scripts/mini_merge.py) required bitwise agreement with installed Q16 before timing and again after rollback.

- Poisoning both buffers with NaNs tested replay through page aliasing, replacement, owner isolation, shrink, cancellation and refill.
- With one query at length 65, the third tile kept the sentinel value 7 only in the candidate. Both graphs reset its mass to negative infinity. This verified which clear actually ran.
- In nine fixtures per pass the next replay changed to two queries at length 65. Row zero retained a finite partial from its old second tile. Its mass became negative infinity while row one still used that tile. Output matched Q16 in all 18 cases.

## Diagnostic timings

The [declared screen](https://github.com/n1024829/vllm-mi250/issues/423) passed. The candidate won all 264 pairs. Median paired savings were 83.8%, 86.3% and 89.4% on short-in-long, short1 and short2. Each had to win at least nine of 12 pairs per pass with order medians at most 0.95. All six long-history cases stayed below the 1.05 ceiling. Long-history savings ranged from 2.3% to 14.1%. The compact single-query case saved 4.3%.

Each process timed 12 alternating pairs of five warmed graph replays per sample. The second process reversed fixture order. The first two columns are medians over 24 samples per arm, including scratch reset, reader and gated merge. AB runs the two-buffer reset first and BA runs mass-only first. The order columns give the median paired ratio of mass-only time to two-buffer time. Ranges cover all 24 ratios. Wins are counted separately for each pass.

### Total component

| Case | Both buffers µs | Mass only µs | Forward AB / BA | Reverse AB / BA | Ratio range | Wins F / R |
|---|---:|---:|---:|---:|---:|---:|
| compact-one | 35.55 | 34.03 | 0.9676 / 0.9673 | 0.9397 / 0.9395 | 0.9224–0.9802 | 12 / 12 |
| compact-two | 59.90 | 53.52 | 0.8960 / 0.8946 | 0.8906 / 0.8914 | 0.8773–0.9126 | 12 / 12 |
| short-in-long | 350.35 | 56.72 | 0.1617 / 0.1623 | 0.1613 / 0.1604 | 0.1586–0.1645 | 12 / 12 |
| short1 | 173.60 | 23.76 | 0.1367 / 0.1364 | 0.1373 / 0.1378 | 0.1351–0.1523 | 12 / 12 |
| short2 | 329.92 | 34.83 | 0.1063 / 0.1067 | 0.1031 / 0.1031 | 0.1018–0.1087 | 12 / 12 |
| solo | 1175.87 | 1029.41 | 0.8766 / 0.8767 | 0.8739 / 0.8733 | 0.8689–0.8811 | 12 / 12 |
| burst | 2288.29 | 1994.31 | 0.8717 / 0.8705 | 0.8723 / 0.8707 | 0.8671–0.8744 | 12 / 12 |
| padded | 2071.12 | 1779.38 | 0.8589 / 0.8601 | 0.8598 / 0.8590 | 0.8550–0.8634 | 12 / 12 |
| late | 2290.88 | 1998.55 | 0.8725 / 0.8731 | 0.8722 / 0.8714 | 0.8687–0.8761 | 12 / 12 |
| shared | 2284.75 | 1990.15 | 0.8723 / 0.8715 | 0.8704 / 0.8696 | 0.8683–0.8754 | 12 / 12 |
| shared-single | 1641.04 | 1603.11 | 0.9773 / 0.9771 | 0.9769 / 0.9766 | 0.9756–0.9789 | 12 / 12 |

## Run record and rollback

- [Tested revision 8d9eec5](https://github.com/n1024829/vllm-mi250/commit/8d9eec54570fd747a0bf3013baa8f4e035e0770a) on c135573. Slurm 13237 completed in 85 s, exit 0. One MI210, gfx90a, 104 CUs, 68,702,699,520 visible bytes. Peak PyTorch allocation was 1,896,929,280 bytes (1.77 GiB).
- HIP 7.16.26385, torch 2.13.0+rocm10.1.0, Triton 3.8.0+git669b31ac.rocm10.1.0, vLLM 0.35.0+rocm101. BF16 operands, FP32 accumulation, 12 query and four KV heads. One request used 52 splits and two used 26. The profiling intercept queue reported a system-memory ring fallback in both processes, as in job 13219.
- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`
- SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `c790a18cf981b3797225bd8d53f59543906ca0d3c146cf1905b8b7f38f923756`
- Installed site SHA-256 `d116e2c845476175684e5333e94635cd71b913673dea07914e010bb6ac736ae2`
- Forward and reverse JSONL SHA-256 `ff46bc6cd62fbc4ef070bb58e5b250f2729f532176b0e1823aaa63c608a56a93` and `d3f1dc213b7a5fb60e69f49fbe890d603ab9244b72881394d5ec7f88b1cb708a`.

Use the [previous run environment](2026-12-31-mini-live-merge.md#reproduction-and-rollback) with the tested revision in one MI210 allocation. Use a fresh private output directory and separate caches.

~~~bash
set -eu
unset AMDGCN_USE_BUFFER_OPS
for pass in forward reverse; do
    args=()
    if [[ "$pass" == reverse ]]; then args+=(--reverse); fi
    TRITON_CACHE_DIR="$OUT/triton-$pass" TORCHINDUCTOR_CACHE_DIR="$OUT/inductor-$pass" \
      python -u -m scripts.mini_merge --mass-only "$OUT/code-$pass" "${args[@]}" > "$OUT/$pass.jsonl"
done
~~~

Require one scratch, timing and verified record per case in each complete pass. Match the saved binary digests to the recorded reader and merge, and compare the two passes with the prior live controls. Omit `--mass-only` for the previous comparison. Discard experimental graphs and use installed Q16 for rollback. The probe makes no serving changes.
