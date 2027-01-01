# Mini target-only timing on one MI210 · 1 January 2027

**Keep Q16.** Direct Q8v with live-length merge and mass-only reset
matched all 48 greedy streams by token digest, including rollback.
Median decode throughput rose by 0.36–0.77% across the six comparisons.
None reached the [required 5%](https://github.com/n1024829/vllm-mi250/issues/432).
The largest median time to first token (TTFT) regression was 0.043%,
within the 5% limit. This diagnostic result rejects the timing path.
The timing hook, driver and dedicated tests were removed after the run.

## Measured performance

Job 13259 completed in 1,322 seconds with exit 0. A is Q16 and B is Q8v.
Four fresh servers ran in sequence. AB used ascending prefix lengths,
BA descending. Each server warmed up once per length before three
measured rounds. Cells give the median and full range of the three runs.
TTFT measures request start to first token. Decode counts 63 intervals
from first token to last. Total counts all 64 output tokens over the
complete streaming request, including prefill and stream closure.

| Order | Reader | Prefix tokens | TTFT (ms) | Decode (tokens/s) | Total (tokens/s) |
|---|---|---:|---:|---:|---:|
| AB | Q16 | 256 | 193.72 (193.63–193.79) | 8.47 (8.46–8.47) | 8.38 (8.38–8.38) |
| AB | Q16 | 2,048 | 1368.31 (1367.59–1369.00) | 8.51 (8.51–8.51) | 7.30 (7.29–7.30) |
| AB | Q16 | 3,968 | 2704.12 (2703.52–2704.24) | 8.52 (8.51–8.72) | 6.34 (6.33–6.45) |
| AB | Q8v | 256 | 193.71 (193.62–193.75) | 8.51 (8.50–8.52) | 8.42 (8.41–8.43) |
| AB | Q8v | 2,048 | 1368.89 (1368.46–1368.93) | 8.57 (8.56–8.93) | 7.34 (7.33–7.60) |
| AB | Q8v | 3,968 | 2704.22 (2703.61–2704.56) | 8.56 (8.56–8.92) | 6.36 (6.36–6.55) |
| BA | Q8v | 256 | 194.05 (193.97–194.16) | 8.54 (8.54–8.54) | 8.45 (8.45–8.45) |
| BA | Q8v | 2,048 | 1368.20 (1367.77–1368.26) | 8.58 (8.58–8.59) | 7.35 (7.35–7.35) |
| BA | Q8v | 3,968 | 2702.88 (2702.53–2706.96) | 8.61 (8.60–8.98) | 6.39 (6.38–6.58) |
| BA | Q16 | 256 | 194.34 (194.09–194.44) | 8.51 (8.49–8.53) | 8.42 (8.40–8.44) |
| BA | Q16 | 2,048 | 1369.40 (1369.23–1371.71) | 8.54 (8.53–8.56) | 7.32 (7.31–7.33) |
| BA | Q16 | 3,968 | 2705.13 (2703.29–2705.66) | 8.55 (8.53–8.57) | 6.35 (6.34–6.36) |

For 256, 2,048 and 3,968 tokens respectively, the changes in decode
medians calculated before rounding were +0.49%, +0.65% and +0.48% in AB
and +0.36%, +0.49% and +0.77% in BA. Peak PyTorch allocation including
cache was equal within each pair at 63,264,812,032 bytes in AB and
63,262,870,528 bytes in BA (both 58.92 GiB).

## What the audit established

The [native equality gate](https://github.com/n1024829/vllm-mi250/blob/ce7f4ebef57702b02be0c4ed0bd37fb655037d2b/docs/research/2026-12-31-mini-native-q8.md)
passed before timing. This run changed only full-attention singleton
decode. Both arms used eager TP1, one client, one active sequence,
4,096 tokens, 512-token chunks, prefix caching off and no speculation.
Prefill and local attention kept the reference kernels. The candidate
read the original BF16 cache directly with 24 query heads and eight KV
heads. Both paths counted visits in memory. Q8v also tracked compiled
kernel identities. These are instrumented timings.

- Four distinct server and engine processes used the same installed
  site. Each completed 12 streams and 13 separate 32-token control
  requests. Control requests bracketed streams outside the timer.
- Each length used one fixed synthetic prefix. The client used temperature
  zero, seed 7 and ignored EOS. It required 64 single-token events, a
  length stop, matching prompt IDs and usage, and stream completion.
  These checks ran before each measurement was saved. The audit matched
  ordered prompt and output ID hashes across all repeats, including the
  12 warm-ups, and recomputed every range and median. The saved rows
  contain digests and rates, without raw streams or timestamps.
- Each server had eight initial visits before the first measurement.
  Every subsequent counter difference was exactly 504 visits (63 steps
  × eight full-attention visits) on the selected path and zero on the
  other. Each server finished at 6,056. Both Q8v servers recorded the
  same reader and merge binaries (SHA-256 prefixes `4631d813f902` and
  `86313a4b2cc8`). Both Q16 servers had zero candidate receipts.
  The final fresh Q16 server reproduced the first server's token hashes
  and length stops.

This checks fixed-length greedy output only. It gives no evidence about
natural stops, other prompts, graphs, longer contexts, multiple devices
or concurrent clients. It does not qualify a serving speedup.

## Reproduction and rollback

Use the [private build procedure](2026-12-31-mini-q8-quality.md#reproduce-the-comparison)
with [tested commit `f097d10f0f4090f857d33698f2effb697579bc52`](https://github.com/n1024829/vllm-mi250/commit/f097d10f0f4090f857d33698f2effb697579bc52)
as `study`. Keep the pinned reader and Torch-first bootstrap. Add
`--timing` after `stage` and replace the final run command with
`python -u -m scripts.mini_tp1_timing "$WORK/evidence/timing" "$MODEL"`
with an existing empty evidence directory.

- Verified `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
  with publisher precision and BF16 KV.
- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`.
  SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Installed private wheel SHA-256 `3760c561fe19d7e6c93760568dce458bfd414243d909a6ea27c125ca5cefdcd1`.
  Worker site SHA-256 `54514d7ae7d6cf508f420742763816de7c85a65f510b0ec5adf286148c084ed0`.
- MI210 gfx90a, 104 CUs, HIP 7.16.26385, torch 2.13.0+rocm10.1.0,
  Triton 3.8.0+git669b31ac.rocm10.1.0 and vLLM 0.35.0+rocm101.
  Startup warned about the unavailable optional Mooncake expert-parallel
  extension. All four Mini worker checks passed.

For operational rollback, discard the disposable wheel and caches and
restart with the regular Q16 wheel. The measured rollback used a fresh
Q16 process in the same private build. No serving profile changed.
