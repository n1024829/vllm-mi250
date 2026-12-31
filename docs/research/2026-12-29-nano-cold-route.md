# Ordered routing on short Nano prompts

29 December 2026 · [Experiment #224](https://github.com/n1024829/vllm-mi250/issues/224)

**Keep the fused router for further short-prompt experiments.**
On one MI210, median time to first token (TTFT) fell 16.80–24.77%
across both prompts and launch orders in fresh workers. Total
time for 64 output tokens fell 2.03–3.72%. Steady decode stayed
within 0.22% of the control and below 20 tokens/s. This result
applies to the isolated target-only configuration. No serving
default changes.

## What changed

Reanalysing the D traces from
[Job 12739](https://github.com/n1024829/vllm-mi250/blob/de5a3f5/docs/research/2026-12-28-nano-short-gdp.md)
gave 15,512 routing launches on English and 18,088 on code,
about 21% of traced GPU busy time. The linked report describes the
run but does not tabulate this routing breakdown. The later
[G configuration](https://github.com/n1024829/vllm-mi250/blob/4b720f6/docs/research/2026-12-29-nano-prompt-windows.md)
changed the recurrent windows. Its cold router still split the input
into individual rows, then evaluated the sigmoid, stable sort and
normalization separately.

A is G. B also calls the existing fused router for each cold row.
It preserves the split, FP32 logit projection, bias for ordering only,
ten expert choices, gain arithmetic and expert dispatch. Both arms
already use the same fused router for one-row graph decode. The
earlier profile used different kernels and excluded host gaps from the
busy-time denominator. The 21% figure cannot predict the end-to-end
effect of removing eager launches in G.

## One-token comparison

Slurm 12790 completed with exit 0 in 8m31s. One MI210, no overlapping
allocation visible on that host. Image `e8557794`, wheel `eff7b69e`.
The worker kept the same graph and weights across all eight periods.
English ran first in ABBA, code first in BAAB. Each period warmed
each input once, then ran three cleared one-token requests per input.
The table reports median and min–max. Each B median had to beat its
paired A median by at least 5% with disjoint ranges and at most
4 MiB additional peak allocation.

| Pair | Prompt | A median ms (range) | B median ms (range) | TTFT reduction | Peak change (bytes) | Passed |
| --- | --- | --- | --- | --- | --- | --- |
| AB1 | English | 490.2 (489.8–490.7) | 370.8 (370.5–371.7) | 24.37% | 0 | yes |
| AB1 | Code | 545.1 (544.1–545.2) | 405.9 (404.8–406.5) | 25.55% | 0 | yes |
| BA1 | English | 490.7 (489.4–490.7) | 371.1 (370.6–371.5) | 24.37% | 0 | yes |
| BA1 | Code | 545.5 (543.7–546.1) | 406.0 (405.6–406.0) | 25.58% | 0 | yes |
| BA2 | English | 490.9 (490.6–491.3) | 370.8 (369.8–370.9) | 24.47% | 0 | yes |
| BA2 | Code | 545.0 (544.9–545.9) | 405.8 (405.3–406.4) | 25.55% | 0 | yes |
| AB2 | English | 491.3 (490.1–491.4) | 370.8 (370.6–371.4) | 24.52% | 0 | yes |
| AB2 | Code | 544.0 (543.8–545.1) | 405.2 (405.0–405.8) | 25.52% | 0 | yes |

All comparisons passed. Peak allocation ranged from 60,477,646,848 to
60,477,652,992 bytes in both arms. Every one-token result matched the
first ID, chosen score and top two from the longer request. The final
A rollback verified both 64-token outputs, the same graph objects and
377 replays.

## Dispatch and output checks

Before timing, each arm checked 168 English and 196 code rows across
28 routed layers. A ran zero fused cold calls and B ran all 364.
The input logits, bias, ordered top ten and FP32 gain bits agreed.
Graph warm-up and capture made 56 fused calls in each arm. The
instrumented kernels reported zero spills. The GPU test also checked
equal scores, biased ties and 13 rows including extreme logits.

Both arms reproduced the pinned state and history receipts. Checks
included all 416 recurrent updates, convolution history, sparse
selections and attention output, widths 4–17, five short controls,
English refill and 125 parity replays. The worker passed 21 CPU,
49 draft CPU, one GPU and 63 runtime CPU tests.

## Fresh workers and 64-token generation

Slurm 12815 completed with exit 0 in 21 min 20 s on 29 December
2026. One MI210, four allocated CPUs, no overlapping allocation
visible on that host. This run used the same integration and image
as 12790 but a different wheel. Its SHA-256 was
`3221b8ae6112bfef5f52df915e474085e2ce69ebddafefae2dc37be3840e27aa`.

Use [the #104 benchmark](https://github.com/n1024829/vllm-mi250/issues/104)
with the pinned six-token English and seven-token code inputs.
Launch fresh A1, B1, B2 and A2 workers in that order. Repeat the
dispatch, output, state, history, refill and CPU placement checks
in each worker. Rebuild the graph after the audit. Warm each
input once, then take three cleared, uninstrumented measurements
in the same worker. Allow natural EOS up to 64 outputs. Both
inputs reached 64 in every run.

The [declared gates](https://github.com/n1024829/vllm-mi250/issues/224)
require a median TTFT reduction of at least 5% with disjoint
ranges, no median elapsed regression, at most 1% median decode
loss and at most 4 MiB additional peak allocation in each
comparison. Prompt rate divides input length by TTFT. Decode
divides the 63 remaining intervals by elapsed time minus TTFT.
Entries are medians with min–max in parentheses.

| Arm | Input | TTFT ms | Prompt tokens/s | Decode tokens/s | Elapsed s | Peak bytes |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | English | 496.9 (496.8–497.3) | 12.07 (12.07–12.08) | 19.504 (19.502–19.510) | 3.727 (3.726–3.727) | 60,523,028,480 |
| B1 | English | 378.6 (378.5–379.3) | 15.85 (15.82–15.85) | 19.531 (19.521–19.531) | 3.604 (3.604–3.607) | 60,523,028,480 |
| B2 | English | 408.3 (408.2–408.4) | 14.69 (14.69–14.70) | 19.474 (19.473–19.482) | 3.644 (3.642–3.644) | 60,523,028,480 |
| A2 | English | 490.8 (490.2–490.8) | 12.23 (12.22–12.24) | 19.515 (19.512–19.515) | 3.719 (3.718–3.720) | 60,523,028,480 |
| A1 | Code | 552.2 (550.6–621.6) | 12.68 (11.26–12.71) | 19.491 (19.467–19.503) | 3.783 (3.782–3.858) | 60,523,028,480 |
| B1 | Code | 415.4 (414.6–415.5) | 16.85 (16.85–16.89) | 19.523 (19.523–19.525) | 3.642 (3.641–3.642) | 60,523,028,480 |
| B2 | Code | 446.4 (445.6–446.7) | 15.68 (15.67–15.71) | 19.474 (19.472–19.479) | 3.681 (3.681–3.682) | 60,523,028,480 |
| A2 | Code | 544.5 (544.2–545.1) | 12.86 (12.84–12.86) | 19.509 (19.507–19.511) | 3.774 (3.773–3.774) | 60,523,028,480 |

| Order | Prompt | TTFT change | Decode change | Time saved per step (ms) | Elapsed change | Peak change (B) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1B1 | English | -23.82% | +0.14% | 0.070 | -3.30% | +0 | yes |
| A1B1 | Code | -24.77% | +0.17% | 0.085 | -3.72% | +0 | yes |
| B2A2 | English | -16.80% | -0.21% | -0.109 | -2.03% | +0 | yes |
| B2A2 | Code | -18.02% | -0.18% | -0.093 | -2.47% | +0 | yes |

### Interpretation and checks

All four comparisons passed. English TTFT fell by 118.3 ms
in the first pair and 82.5 ms in the reverse pair. The code
reductions were 136.8 and 98.1 ms. The two candidate workers
differed by about 30 ms on each prompt. The earlier one-worker
result therefore overstates the reduction in the second pair.
No single cause for the difference between workers has been
established.

All four workers repeated the dispatch and output checks above.
The independently checked routing digest matched job 12790.
The fresh graphs recorded 503 replays per worker across warm-up
and timing, with no captures in measured requests. Minimum free
memory across the 16 samples before and after timing
was 4,609,540,096 bytes. A2 restored the G path, with zero
fused cold calls, matching state, scores, top two, IDs, stops
and peak allocation. Each worker restored the original thread
affinity and dispatch bindings.

The change applies only to first-token work. The candidate
decode medians of 19.474–19.531 tokens/s miss the #104 and
#109 thresholds. Keep the two prompts and both orders separate.
The independent #105 quality checks, native MTP and serving
qualification remain separate.

## Reproduction and rollback

Use the [G worker recipe](https://github.com/n1024829/vllm-mi250/blob/4b720f6/docs/research/2026-12-29-nano-prompt-windows.md#reproduction)
at `0d9693fb2fcaf4a6f05fbd296df2c7a27dd9ea04`. Add only the three
files from [the isolated trial](https://github.com/n1024829/vllm-mi250/commit/ad02f702d36700205605bb5a7011e2fb3fe8f628)
to obtain private integration `f5634d33f3ac835824539fd95a613c142a2d0b8f`.
Use the locked Nano checkpoint and tokenizer, TP1, one active request
on the two-slot 4K engine, chunk limit 512, scalar index, graph and
prefill enabled, convolution/SiLU, gated RMS and router fusions,
cached FP32 vocabulary projection and G's prompt windows. Disable
prefix reuse and MTP. Use the same lower pair from
[the placement study](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8178054870)
for the inference thread after model loading, leaving helper masks
unchanged. Restore the full grant afterwards.

In a dedicated worker only, scope `scripts.nano_cold_route.prompt`
around each B request for the six- or seven-token inputs. Remove the
checks for timing. Exiting the wrapper restores G. Neither serving
registration nor any default changed. Preserve the earlier #172,
#217 and #219 rejections.
