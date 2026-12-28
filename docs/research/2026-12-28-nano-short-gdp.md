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


## Where the savings came from

Job 12739 tested the [launch-count prediction](https://github.com/n1024829/vllm-mi250/issues/172#issuecomment-8162888969)
on one MI210. Private revision
`589b540666f5c6d9b04a69e22282a07d391afe26` adds the two profiling
modules from [#91](https://github.com/n1024829/vllm-mi250/tree/8e5dfa1a48609954f32d56c987d36d7bdc0c9f1b)
to the 12732 integration. Same runtime, model and TP1 configuration,
wheel `0698c0d6c0d638a51be8f954ae30f55c02b13d3bda3f93437c3b84ca144d10a7`.

Profile D then F, one fresh process per arm, followed by a fresh D
rollback. Separate one-token prompt runs from decode runs with a
16-token budget and EOS ignored. Verify warm-up, capture, a mapped
steady replay and a following token, then abort and check cleanup.
Attribute the new grouped operation and BF16 conversion to projections.
Each row represents one diagnostic trace. Busy time is the union of
kernel intervals. Gaps are uncovered time between the first and last
kernel. Neither measures CPU work directly.

| Prompt | Phase | Arm | All launches | Projection launches | Projections ms | Busy ms | Gaps ms | Kernel span ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | prefill | D1 | 44,668 | 4,920 | 132.943 | 319.214 | 1216.656 | 1535.870 |
| English | prefill | F1 | 42,236 | 2,680 | 105.862 | 290.134 | 950.780 | 1240.914 |
| English | decode | D1 | 5,390 | 800 | 23.038 | 55.975 | 4.075 | 60.050 |
| English | decode | F1 | 5,038 | 480 | 19.218 | 51.631 | 3.754 | 55.386 |
| Code | prefill | D1 | 51,504 | 5,720 | 153.611 | 368.904 | 1385.626 | 1754.530 |
| Code | prefill | F1 | 48,656 | 3,096 | 115.894 | 327.822 | 1118.378 | 1446.199 |
| Code | decode | D1 | 5,390 | 800 | 23.085 | 56.371 | 4.004 | 60.374 |
| Code | decode | F1 | 5,038 | 480 | 19.261 | 51.691 | 4.241 | 55.933 |

The decode launch count fell by 352 on each prompt. Each of the 32
recurrent layers replaced six projections and six casts with one of
each. That accounts for the predicted 320 projection launches. Reusing
the leading slice of the grouped output also eliminated one QKV
concatenation per layer. For a prompt of length *n*, the corresponding
reductions are 32 × (12 × *n* − 2) projection launches and 32 × *n*
concatenations. The component differences exactly matched both counts.

The original offline reader rejected the code receipt in D and F.
It expected two attention widths. The worker asserted exactly two
128s at the time of each trace, but saved a reference to the list.
The final English control invalidated the graph and appended its own
warm-up and capture to the last list before serialization. Replaying
the receipt method reproduced the alias. A separate reader required
exactly two 128s for English, four for code, and the original per-trace
capture, replay and dispatch counts. It rejected 32 corrupted records.
The original reader, traces and failures remain intact.

The five controls, refill, graph checks and D rollback all passed.
All three workers matched the 12732 D1 states and histories. Slurm
showed no overlapping allocation on this host. Projection time fell
3.820 ms on English and 3.824 ms on code in the decode profiles.
The independent clean runs in 12732 saved 3.736–3.814 ms per step
overall. Profiled prompt gaps alone fell about 266–267 ms, much more
than the unprofiled TTFT savings. Do not extrapolate those gaps to
request latency or use them to explain the worker differences.

### Implications for target-only decode

Projections account for 41.0–41.2% of D's profiled decode busy time.
Apply that share to the whole clean D step as an optimistic estimate,
holding everything else fixed. A twofold projection speedup would imply
24.4–24.5 tokens/s. Removing all projection time would imply 32.9–33.1.
Reaching 50 tokens/s requires cutting D's step time by over 61%. These are
sensitivity estimates. Profiling perturbs the step, and an optimisation
can also change the time spent in other components.

In F, projections still account for 37.2–37.3% of busy time, sparse
attention 16.6%, convolution and RMS 16.2%, experts 9.0% and routing
7.1–7.2%. Short decode performance needs work across multiple components.
The separate long-history and concurrent traces have different costs.
