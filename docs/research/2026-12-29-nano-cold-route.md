# Ordered routing on short Nano prompts

29 December 2026 · [Experiment #224](https://github.com/n1024829/vllm-mi250/issues/224)

**The one-token comparison passed.** Reusing the graph router on
cleared prompts cut median time to first token (TTFT) by 24.37–24.52%
on English and 25.52–25.58% on code in one worker. Peak allocation was
unchanged. This diagnostic leaves steady decode and the effect of
restarting workers to the separate 64-token comparison.

## What changed

[Job 12739](https://github.com/n1024829/vllm-mi250/blob/de5a3f5/docs/research/2026-12-28-nano-short-gdp.md)
recorded 15,512 routing launches on English and 18,088 on code in D,
about 21% of traced GPU busy time. The later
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
