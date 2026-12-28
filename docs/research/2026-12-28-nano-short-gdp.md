# Short Nano prompts and grouped GDP decode on one MI210

28 December 2026 · [Experiment #172](https://github.com/n1024829/vllm-mi250/issues/172)

**Reject the combined configuration F.** All four candidate medians
cleared 20 tokens/s, with matching state and no peak allocation
increase. In the first launch order, however, time to first token
(TTFT) fell only 0.83% on English and 1.15% on code. The comparison
required at least 3% on each input in each order. The second order
passed. Retain D as the control for this workload.

| Launch order | Prompt | Decode gain | Time saved per decode step | TTFT reduction | Decision |
| --- | --- | --- | --- | --- | --- |
| D then F | English | 7.84% | 3.736 ms | 0.83% | TTFT miss |
| D then F | Code | 7.86% | 3.744 ms | 1.15% | TTFT miss |
| F then D | English | 8.00% | 3.814 ms | 10.22% | pass |
| F then D | Code | 7.98% | 3.805 ms | 10.56% | pass |

F decoded at 20.973–20.999 tokens/s and reduced total elapsed time
by 6.07–8.08%. Its per-step savings are close to the 3.6 ms estimate
from the isolated kernel. At 21 tokens/s, the observed step takes about
47.6 ms. The 50 tokens/s target requires
a step of 20 ms, a further reduction of about 27.6 ms.

The 12732 control workers differed in median TTFT by 76 ms on English
and 94 ms on code, more than the isolated kernel’s estimated prompt
savings. The prefill-only experiment S passed the entry requirement in
12719, where worker variation was even larger. Neither result identifies
the cause of that variation. Keep the paired comparisons separate.
The diagnostic follow-ups cannot change the original decision.

Peak allocation was 60,523,028,480 bytes across the four arms in 12732.
Slurm accounting showed no other allocation on the same host during
12719 or 12732. D2 restored the original projections in a fresh worker.
The experimental helper and its tests were removed from the branch.
The tested source remains available at the revisions below. There
is no change to default serving, MTP or long-prompt behaviour.

## Six ordered projections

[Issue #172](https://github.com/n1024829/vllm-mi250/issues/172) tests
whether the recurrent layers can reuse six weight matrices across the
short prompt. Each wave computes eight adjacent output rows from one
matrix for up to 16 tokens. It preserves the eight ordered FP32 lanes,
their reduction and the separate BF16 conversion. The six weights keep
their original addresses. Only independent inputs can be prepared
together. Convolution, recurrent updates and output projection still
advance one token at a time.

### Pointer failure and repair

Job 12701 failed the first FP32 comparison on both alignments at
`eef76b0`. The decay projection subtracted its end offset, so the three
waves starting at 16,968, 16,976 and 16,984 addressed rows −24, −16 and
−8. No timing from that implementation counts. After deriving offsets
from the same boundaries as selection, all 2,316 wave starts mapped
to the correct matrix and row.

The [repaired revision](https://github.com/n1024829/vllm-mi250/tree/8264424b803a9ea0c661cb4d993d706c18a84661)
contains the isolated helper and `tests/gpu/test_nano_short_gdp.py`.
Both tests passed in MI210 step 12703.2. A separate sibling step in
that allocation failed. The two tests used CUDA seeds 172 and 173,
with zero and one BF16 element of input and weight offset respectively.
Across lengths 1–16 and both offsets, all 5,039,616 FP32 and the same
number of BF16 words matched six independent ordered products.
Tail sentinels remained intact. The loaded kernels reported no spills,
at most 54 registers, separate FP32 multiplies and adds, and no fused
accumulation or MFMA. The 6- and 7-row kernels reported 41 registers
and 2,048 bytes of LDS.

### Component measurements

The private harness used runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel `12450fff3ad8c3f701432c262463e4db47041a9c5a75cd6a7d550209fb6b72c0`.
Step 12703.2 had a dedicated MI210 on a two-card host with another
step active on the other card. These timings are diagnostic.

Using CUDA seed 172, draw eight banks of six independent matrices in
FP32 and round to BF16. For each shape, draw one activation per bank.
A runs six separate matrix products per token and joins Q, K and V.
B reuses each matrix across tokens. Warm three times per arm, capture
the eight banks, negate the first input in place and verify replay.
Restore it, replay eight times and check all outputs again. Take nine
paired HIP event samples per order. Divide the time for 32 replays at
one row or 12 replays at six and seven rows by the number of bank calls.
After each order, check the original products, pointers and operand
hashes. The graph measurement isolates the projection cost. Short
prompts in the full model execute eagerly.

Times are median (min–max) µs per bank. Extra bytes are the change
in additional peak allocation during graph capture across eight banks.
Both orders had to save at least 40 µs at one row or 20% at six and
seven rows, with disjoint ranges and at most 4 MiB extra.

| Rows | Order | A | B | Extra bytes |
| --- | --- | --- | --- | --- |
| 1 | AB | 351.610 (350.969–352.024) | 237.753 (237.711–238.075) | 36,352 |
| 1 | BA | 352.013 (351.577–352.291) | 237.998 (237.743–238.137) | 36,352 |
| 6 | AB | 2111.788 (2109.648–2112.918) | 1245.113 (1242.931–1246.531) | 374,272 |
| 6 | BA | 2110.368 (2108.573–2112.173) | 1245.064 (1243.673–1246.529) | 374,272 |
| 7 | AB | 2463.971 (2462.582–2465.152) | 1294.935 (1292.966–1296.413) | 440,320 |
| 7 | BA | 2462.849 (2461.049–2464.572) | 1295.150 (1291.816–1296.141) | 440,320 |

At 32 recurrent layers, transferring the measured differences unchanged
would save about 3.6 ms per decode step and 27.7 or 37.4 ms per prompt.
The full-model test also includes host dispatch and graph effects.

## Integrated comparison

The private integration `074bd4b4ebd6720d5fc9ead4c1eb9735b6eb08a1`
uses main `8f0c2d6`, the repaired helper and the
[D control from #168](https://github.com/n1024829/vllm-mi250/pull/168).
D combines convolution/SiLU, gated RMS and router fusion with the 3 GiB
FP32 vocabulary cache. S adds the short prompt projection alone. F adds
one-row graph projection to S. The failed TTFT comparison in
[#171](https://github.com/n1024829/vllm-mi250/pull/171) still stands.

Job 12708 ended with signal 9 after control checks. It contributes
no candidate timing. Jobs 12719 and 12732 used the component runtime, Nano
revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` and
[the #104 workload](https://github.com/n1024829/vllm-mi250/issues/104).
One MI210, TP1, one request, 4K graph, no prefix reuse or MTP. Use
six English and seven code input tokens, natural stopping and a cap
of 64 output tokens. After parity, reset the graph, warm once per
workload and take three capture-free trials per prompt in each fresh
worker. Decode rate is 63 divided by elapsed time after the first token.
Use the paired order indices separately throughout.

S must lower median time to first token (TTFT) in all four comparisons
within a 4 MiB peak budget to test F. F must reach 20 tokens/s, raise
median decode by 2% or more and lower median TTFT by 3% or more, with
disjoint ranges on both metrics, no median elapsed regression and the
same peak budget on every comparison.

### Job 12719 · D1, S1, S2, D2

Wheel SHA-256 `bcbf947845c5167ac93a7834d1010bf40ddc5463b6637154e5ce76ad5e8be393`.
Two GPU tests, 33 draft CPU tests and 63 runtime CPU tests passed.
Each worker reproduced both control histories and the state checks
from the earlier baseline, including routing, IDs, scores and stops.
Both candidate workers compared each independent projected BF16 value
at 32 layers for both prompts before timing. Five controls and refill
passed. Each arm checked 125 parity replays and 503 warm-up and timed
replays. D2 restored the control. Minimum sampled free memory was
4,609,540,096 bytes.

Medians (min–max), in tokens/s and ms. Peak allocated bytes cover
both prompts in each arm.

| Arm | Prompt | Decode | TTFT | Elapsed | Peak bytes |
| --- | --- | --- | --- | --- | --- |
| D1 | English | 19.416 (19.413–19.416) | 862.76 (861.61–863.29) | 4108.00 (4106.41–4108.02) | 60,523,028,480 |
| S1 | English | 19.436 (19.430–19.439) | 697.22 (691.52–700.76) | 3938.14 (3932.90–3943.09) | 60,523,028,480 |
| D1 | Code | 19.416 (19.414–19.417) | 995.83 (993.17–996.44) | 4240.32 (4238.25–4241.15) | 60,523,028,480 |
| S1 | Code | 19.433 (19.429–19.433) | 798.23 (792.96–798.41) | 4040.07 (4034.82–4040.94) | 60,523,028,480 |
| D2 | English | 19.451 (19.443–19.451) | 693.30 (692.42–694.81) | 3932.67 (3932.21–3933.64) | 60,523,028,480 |
| S2 | English | 19.422 (19.418–19.422) | 615.57 (614.98–615.97) | 3859.29 (3858.70–3860.32) | 60,523,028,480 |
| D2 | Code | 19.454 (19.448–19.454) | 796.88 (796.22–796.92) | 4035.36 (4035.34–4035.71) | 60,523,028,480 |
| S2 | Code | 19.426 (19.419–19.428) | 705.22 (703.99–705.90) | 3948.16 (3948.04–3948.94) | 60,523,028,480 |

Across the four pairs, median TTFT changed by -19.84% to -11.21%,
decode by -0.15% to +0.11% and elapsed time by -4.72% to -1.87%.
4 of 4 comparisons cleared the S gate.

### Job 12732 · D1, F1, F2, D2

Wheel SHA-256 `dd1e62c2a57c77d90a745ded627d8a331a7a4812feac2fc1bcf386464b40f74e`.
Two GPU tests, 33 draft CPU tests and 63 runtime CPU tests passed.
Each worker reproduced both control histories and the state checks
from the earlier baseline, including routing, IDs, scores and stops.
Both candidate workers compared each independent projected BF16 value
at 32 layers for both prompts before timing. Five controls and refill
passed. Each arm checked 125 parity replays and 503 warm-up and timed
replays. D2 restored the control. Minimum sampled free memory was
4,607,442,944 bytes.

Medians (min–max), in tokens/s and ms. Peak allocated bytes cover
both prompts in each arm.

| Arm | Prompt | Decode | TTFT | Elapsed | Peak bytes |
| --- | --- | --- | --- | --- | --- |
| D1 | English | 19.468 (19.467–19.475) | 697.38 (695.90–697.55) | 3932.34 (3932.07–3933.83) | 60,523,028,480 |
| F1 | English | 20.994 (20.992–20.997) | 691.59 (689.92–692.04) | 3692.39 (3690.32–3693.21) | 60,523,028,480 |
| D1 | Code | 19.468 (19.468–19.475) | 802.74 (802.22–803.07) | 4038.80 (4037.09–4039.07) | 60,523,028,480 |
| F1 | Code | 20.999 (20.991–20.999) | 793.54 (793.31–795.30) | 3793.65 (3793.45–3796.54) | 60,523,028,480 |
| D2 | English | 19.420 (19.417–19.430) | 773.79 (773.45–773.82) | 4017.56 (4016.20–4018.41) | 60,523,028,480 |
| F2 | English | 20.973 (20.972–20.977) | 694.69 (693.65–694.95) | 3698.51 (3696.98–3698.91) | 60,523,028,480 |
| D2 | Code | 19.425 (19.423–19.425) | 897.08 (895.67–898.49) | 4140.30 (4138.87–4141.99) | 60,523,028,480 |
| F2 | Code | 20.976 (20.975–20.977) | 802.32 (801.24–802.45) | 3805.69 (3804.72–3805.87) | 60,523,028,480 |

Across the four pairs, median TTFT changed by -10.56% to -0.83%,
decode by +7.84% to +8.00% and elapsed time by -8.08% to -6.07%.
2 of 4 comparisons cleared the F gate.

## Paired first-token diagnostic

Job `12734` on 28 December 2026 UTC completed 0:0 in 8m21s
on one MI210 without visible same-node overlap. It used the same
`074bd4b` integration and runtime as 12732. Wheel SHA-256
`c15c69fe8cf0843cf32a74879df3461ca20ee3cbcc1f2071800d54433124f4ce`.

Does changing the **prompt only** help within one process? Keep the
D weights, graph and one-row decode fixed. Toggle the six prompt
projections in D/S/S/D and S/D/D/S order. Run English first during
the first sequence and code first during the second. For each of eight
periods and each prompt, issue four one-token requests. Discard the first
and compare the median of the next three to the adjacent period. These
are 64 requests in one worker, including 16 discarded observations.
The four pairs per prompt share a worker and a prompt.

All eight comparisons passed the diagnostic criterion. TTFT and wall
time fell in every pair. The table shows TTFT medians by arm and
differences of medians (D minus S) in milliseconds. Wall time ends at
the final synchronized stream event. CPU time covers the submitting
thread. Stream events can include gaps waiting for the host.

| Sequence | Pair | Prompt | D | S | TTFT saved | Wall saved | CPU saved | Stream saved |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSSD | D → S | English | 859.82 | 764.91 | 94.91 | 94.93 | 94.89 | 94.91 |
| DSSD | D → S | Code | 994.36 | 880.34 | 114.02 | 114.06 | 113.94 | 114.03 |
| DSSD | S → D | English | 857.38 | 767.62 | 89.76 | 89.76 | 90.17 | 89.76 |
| DSSD | S → D | Code | 994.63 | 881.40 | 113.23 | 113.52 | 113.28 | 113.23 |
| SDDS | S → D | English | 860.26 | 765.87 | 94.39 | 94.39 | 94.57 | 94.39 |
| SDDS | S → D | Code | 993.97 | 879.46 | 114.51 | 114.51 | 114.66 | 114.51 |
| SDDS | D → S | English | 859.47 | 767.33 | 92.14 | 92.14 | 92.39 | 92.14 |
| SDDS | D → S | Code | 995.40 | 880.50 | 114.90 | 114.62 | 114.50 | 114.91 |

Median TTFT fell 10.47–11.04% on English and 11.38–11.54% on code.
Across the 24 retained requests per arm, D recorded 10,546 voluntary
and 38 involuntary context switches. S recorded 11,447 and 44. No
request ended on a different CPU from where it started. That endpoint
test cannot rule out migration during a request. Neither the switch
counts nor the events establish the cause of the fresh-worker spread.

The 64 projection checks covered all 32 recurrent layers. The first
generated token and score matched the full control in every isolated
request. The graph had no calls, replacement or replay during those
requests. The full English and code controls, histories, refill and D
rollback passed with 377 replays in total. The result supports a prompt
benefit in the tested worker. It cannot change the failed fresh-worker
comparison for F, or establish the 64-output-token throughput target.
