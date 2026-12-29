# Nano ordered softmax on cold prompts and graph replay

29 December 2026 · Diagnostic · TP1 · Target only

**Retire the trial.** On one MI210, median steady decode rose from
19.489–19.507 to 20.786–20.788 tokens/s. Total elapsed time fell
3.71–5.68% with identical allocated peak. In the reverse order,
median time to first token (TTFT) increased by 10.95% on English and
10.90% on code. Both exceeded the 5% limit. Retain the G control.

## Question and baseline

[Issue #219](https://github.com/n1024829/vllm-mi250/issues/219)
tests one change to the G configuration. Job 12739 attributed about
8.6–8.7 ms and 1,552 launches per traced step to sparse attention.
[Step 12703.5](https://github.com/n1024829/vllm-mi250/pull/212)
saved 235–237 microseconds per isolated 128-key softmax. Eight calls
would save about 1.9 ms if the isolated result carried over. G at
19.398 tokens/s needed about 1.55 ms per step to reach 20 tokens/s.

Job 12711 changed graph replay alone on an earlier baseline and
failed its TTFT requirement. Keep that rejection. Here B also
covers the cold prompt, with the same router fusion, FP32 vocabulary
cache and ordered projection windows as A. [Job 12772](https://github.com/n1024829/vllm-mi250/pull/222)
rejected H. Neither arm enables the grouped one-row projection or
the whole-prompt kernel.

## Reproduction

Start from [8e1113f](https://github.com/n1024829/vllm-mi250/commit/8e1113f240b804d522066b2fc3d338e8ecd0d4ac)
on 73d7637. In private integration
`4b60642f7722c87f6ecd9e10ae9780ab0a575d53`, model source and
control scripts match 12772 at 41f3634. The only added script is
`scripts/nano_short_prob.py`. Use the same locked checkpoint,
tokenizer and image with SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.

Use [G from #216](https://github.com/n1024829/vllm-mi250/pull/216)
on one MI210 with TP1, a 4,096-token context, 512-token chunk
budget, two slots, one active request and scalar index. With prefix
`VLLM_CDNA2_NANO_`, set `GRAPH_4K=1`, `PREFILL_4K=1`,
`CONV_SILU=1`, `GATED_RMS=1`, `FUSED_ROUTER=1` and
`VOCAB_HEAD=cached_fp32`. Disable MTP and prefix reuse. Wrap
`model.gdp` with `scripts.nano_prompt_windows.prompt`. Keep the
original one-row graph projection.

Follow the [placement decision](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8178054870)
from 12770. Verify that the four granted CPUs represent separate
cores and form two pairs on two packages. Before parity and timing,
allow the inference thread to run on the lower pair in **every**
worker. Leave the helpers unchanged. Check the running CPU at request
boundaries and restore the grant afterwards. This limits the
conclusions to the tested placement.

### Masked softmax

A retains `ordered_sigmoid.vector_softmax`. B uses the ordered
kernel from a5356a2 with the new shape and phase selector. Pass
`phase="graph"` during the one-row graph warm-up and capture,
`phase="cold"` for the six- and seven-row prompts. Use 16 heads and
16 keys for the cold inputs, 128 keys for the graph. Retain the
reference for other shapes. One wave handles each row and head,
keeping the live mask, exponential coefficients, eight-lane FP32
sum and FP64 reciprocal. Preserve the score and value mix kernels.

Before model execution, check probability bits, ties, underflow,
padding, both sides of the short reduction boundary, value mixes,
unchanged inputs, fallback and zero spills. For each model arm,
capture the score, live mask, FP32 probability, selected indices
and BF16 output at all eight cold attention sites per prompt.
Check all eight probability tensors after each of 63 decode steps
per input. Require identical histories. In B require eight cold
kernel launches per prompt and eight each at graph warm-up and
capture. Require none in A.

Check the reference residual, routing, recurrent, convolution and
attention histories, 416 ordered updates over 128 prompt windows,
the 4–17 row boundaries and isolation. Require exact IDs, scores,
top two and stops, all five short controls at the original 0.10 nat
score tolerance and English refill. Require 125 parity replays.
Then remove audit hooks, rebuild the graph and reset peak allocation.

### Timing and decision

Use the [#104 workloads](https://github.com/n1024829/vllm-mi250/issues/104)
in fresh A1, B1, B2, A2 workers. Keep English (six input tokens)
and code (seven) separate. Clear 72 state entries before each
request, allow natural EOS with a 64-token cap, warm once per input
and take three unprofiled measurements per input. Require one
capture and 503 body and head replays across warm-ups and timed
requests. A2 checks rollback.

Report medians (minimum–maximum). Prompt rate divides input length
by time to first token (TTFT), including the first token. Steady
decode divides the remaining 63 tokens by elapsed time after the
first token. Peak is the framework allocation high-water mark over
both inputs including warm-ups. Require at least 20 tokens/s and
2% faster median steady decode with disjoint ranges, at most 5%
median TTFT regression, no increase in median elapsed time and at
most 4 MiB extra peak on each input in each order.

## Job 12785

Slurm recorded completion 0:0 in 21m16s with no visible overlapping
allocation on the same host. Wheel SHA-256
`15e020b34ea468f631a32e1c93d1753ccdcd32392be90f0df9426c67d7a6d0d5`.
The integration passed 21 CPU, 39 draft CPU, 5 GPU and 67 runtime
CPU checks. All four workers matched the recorded reference
histories. The probability checks were bitwise identical, and all
dispatch counts, short controls, boundary tests and rollback checks
passed. Each worker restored the four-CPU mask.

| Arm | Input | TTFT ms | Prompt tokens/s | Decode tokens/s | Elapsed s | Peak bytes |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | English | 494.3 (493.7–495.0) | 12.14 (12.12–12.15) | 19.496 (19.490–19.497) | 3.726 (3.726–3.726) | 60,523,028,480 |
| B1 | English | 483.2 (483.1–485.4) | 12.42 (12.36–12.42) | 20.787 (20.784–20.787) | 3.514 (3.514–3.516) | 60,523,028,480 |
| B2 | English | 543.5 (542.7–544.6) | 11.04 (11.02–11.06) | 20.788 (20.783–20.790) | 3.575 (3.573–3.575) | 60,523,028,480 |
| A2 | English | 489.8 (489.0–490.4) | 12.25 (12.24–12.27) | 19.507 (19.506–19.508) | 3.720 (3.719–3.720) | 60,523,028,480 |
| A1 | Code | 548.9 (548.7–549.2) | 12.75 (12.75–12.76) | 19.489 (19.486–19.489) | 3.782 (3.782–3.782) | 60,523,028,480 |
| B1 | Code | 537.7 (537.2–538.3) | 13.02 (13.00–13.03) | 20.786 (20.785–20.790) | 3.568 (3.568–3.569) | 60,523,028,480 |
| B2 | Code | 603.5 (601.6–604.4) | 11.60 (11.58–11.64) | 20.788 (20.786–20.788) | 3.634 (3.632–3.635) | 60,523,028,480 |
| A2 | Code | 544.2 (543.9–544.4) | 12.86 (12.86–12.87) | 19.502 (19.501–19.507) | 3.775 (3.774–3.775) | 60,523,028,480 |

| Order | Prompt | TTFT change | Decode change | Time saved per step (ms) | Elapsed change | Peak change (B) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1B1 | English | -2.25% | +6.62% | 3.187 | -5.68% | +0 | yes |
| A1B1 | Code | -2.05% | +6.65% | 3.201 | -5.65% | +0 | yes |
| B2A2 | English | +10.95% | +6.57% | 3.160 | -3.89% | +0 | no |
| B2A2 | Code | +10.90% | +6.59% | 3.170 | -3.71% | +0 | no |

Free memory sampled after warm-up and after each input ranged from
4,609,540,096 to 4,682,940,416 bytes on A and 4,605,345,792 to
4,678,746,112 bytes on B. Peak allocation was identical across all
four workers.

## Interpretation

The observed step saving of 3.16–3.20 ms exceeds the isolated
estimate. This comparison measures the combined effect at all
eight sites within a graph. It cannot attribute the extra savings
to a specific launch or interaction. All B medians exceeded the
20 tokens/s floor and none exceeded 50 tokens/s.

Between B1 and B2 the English median TTFT rose by 60.3 ms and the
code median by 65.8 ms. Both shifts greatly exceed the within-worker
ranges. The [#73 placement experiment](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8178054870)
identified a pair effect on the original control. Holding that pair
fixed during parity and timing did not eliminate the variation on G
with the new softmax. Worker initialization preceded the affinity
restriction. Neither the cause nor the effect of binding earlier
is established by this run.

A2 restored the original softmax, outputs, graph behavior and
allocated peak. Removing the worker wrappers restores ordinary
serving. Keep the trial only at the tested commit, with the original
12711 failure intact. No default, numerical policy, MTP or serving
change is implied. This diagnostic cannot close #104 or #109.
