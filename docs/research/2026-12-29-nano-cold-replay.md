# Reusing the ordered Nano decode graph for a cleared prompt

29 December 2026 UTC · [Issue #247](https://github.com/n1024829/vllm-mi250/issues/247)

**Keep the grouped replay experiment for short prompts.** Job
12859 reached 20.881–20.952 tokens/s on one MI210 without MTP.
Both inputs cleared the 20 tokens/s threshold in both launch
orders. The gain includes grouping the six projections during
decode. The one-token experiment separately measures prompt replay
without changing those projections. Serving stays unchanged.

## Baseline and hypothesis

[Job 12848](https://github.com/n1024829/vllm-mi250/pull/261) measured
333 ms to first token on six English prompt tokens and 368 ms on
seven code tokens. Its steady decode was about 19.5 tokens/s. At
that rate, six or seven complete decode steps would cost about
308 or 359 ms. A warm graph can omit all but the final vocabulary
projection and skip sampling between the known input rows. The
metadata, state reset and output copies still cost time. The
comparison measures the combined effect.

This experiment needs a **previously captured** target graph. A
worker's first request must still use the ordinary path. The probe
uses a cleared request after a different request established the
graph. It retains no prompt tokens or cache prefix from that request.

## First attempt

Job 12855 ran on one MI210 with the original asynchronous probe.
The instrumented comparison passed both prompts, including 258
vocabulary and 271 body replays. The first control timing group
finished. No second group finished in the next 223 seconds. Three
samples after the delay showed 100% GPU activity. I stopped the
job and kept its partial receipts. It supplies no replay timing
or rollback result. The precise cause is unknown.

The observer reads data after each row. Without the observer,
several complete model bodies can be queued before any output is
read. The [revised probe](https://github.com/n1024829/vllm-mi250/commit/c37dd4e954fb1dae5ae1c30d3f1fbd3d3485e53a)
waits on the owning stream for each prompt row. The wait counts
towards first-token latency. The repeat required the original proof digest
`f7bb80c21be66820ba0d190eab8ac47216af0e3b10916e9bb75c6b178b636fe4`
and limited each group of eight requests to 90 seconds. A timeout
fails the run. The performance gates are unchanged.

## Experimental setup

Use the [#229 worker recipe](https://github.com/n1024829/vllm-mi250/blob/306fcce/docs/research/2026-12-29-nano-prompt-fusion.md#reproduction-on-29-december-2026-utc)
and add [fe413dd](https://github.com/n1024829/vllm-mi250/commit/fe413dda35486af192c39acc63937321dd9f7a8e)
and the unchanged [six-input helper](https://github.com/n1024829/vllm-mi250/blob/8264424b803a9ea0c661cb4d993d706c18a84661/scripts/nano_short_gdp.py)
to private integration `9749a39` to obtain
`a2ab8a0703bae54fdef07cbb44ae7f80f8f8c80d` for 12855. For the
bounded trial, add `c37dd4e` to obtain private integration
`2f2432fa8c31b2270a651fa2e724264ac597957d`. Use the locked checkpoint
and tokenizer on one MI210, TP1, 4,096 context, two slots, one live
target, 512-token chunk, scalar index, convolution/SiLU, gated RMS
and router fusions with the FP32 vocabulary cache. Disable prefix
reuse and speculation. Apply the same lower pair of four allocated cores
at initialization and inference in every worker, verify load-time thread masks and
restore the original grant at exit.

In the pilot, A uses both ordered projection windows, cold routing
and the two prompt fusions. B replaces only the multi-row target call with
`scripts.nano_cold_replay.prompt`. Keep embeddings, scheduling,
final prompt logits, sampling and ordinary decode unchanged.
Validate the active graph, stream, parameter and pool addresses,
metadata grouping, one cold slot, physical pages and logical offsets
before clearing that slot. For each row, copy its end and slot into
the replay buffers, execute one captured body with 128-key attention
and keep the cloned output. Concatenate in input order. Leave the
graph failed after an interrupted replay.

### Integration boundaries

The private worker enables the FP32 vocabulary cache with the
fused router. This combination is guarded on main at `8ef0b57`.
The [#252 opt-in](https://github.com/n1024829/vllm-mi250/pull/262)
uses a narrower public profile. The 28 replay tests passed on
that source at `1b08e61` as well. Keep the timings attributed to
the private integrations above. To reproduce the grouped call,
use [the isolated kernel](../../scripts/nano_short_gdp.py) at
each ordered window in H during graph warm-up and capture. The
kernel and its [GPU test](../../tests/gpu/test_nano_short_gdp.py)
match the [component tested in 12703.2](https://github.com/n1024829/vllm-mi250/blob/8ef0b57/docs/research/2026-12-28-nano-short-gdp.md).
Only the single-row shape runs in this comparison. Install no hooks
in the server.

### Checks before timing

Prime the graph with the JSON control. Instrument the body during
warm-up and capture to compare A and B on the two 64-output requests.
Start with different values in the live slots. Verify 32 recurrent
layers, 72 residual writes, 28 routed layers, eight sparse selections
and attention outputs per prompt row. Check hidden output, prompt
logits, 88 active cache tensors or slices, untouched adjacent slots,
all 63 decode histories, routes, chosen tokens, scores, top two
and stops. Require 13 extra body replays and unchanged head counts
for B across both prompts. Discard the instrumented graph. Prime a
new graph for timing. Restore the original control graph and repeat
the five short controls at exit.

## One-token screen

Keep the original graph kernels identical in A and B. Use one worker
with ABBA in English-first order, then BAAB in code-first order.
Each period warms each input once and times three cleared requests.
All 32 B requests together add 208 body replays. The timing stage
makes no extra graph head calls. Require at least 5% lower median
time to first token (TTFT), disjoint ranges and at most 4 MiB extra
peak on every input and order. The table gives medians and min–max.

Job 12857 completed in 7 min 31 s. The two prompts matched the
original state proof. All 37 worker threads had the expected mask at
load time. The five controls and refill passed before shutdown, with
4,613,734,400 bytes free and 60,523,028,480 bytes peak allocation.
Every comparison passed, including the per-row wait in B.

| Order | Prompt | Control TTFT ms | Replay TTFT ms | TTFT change | Extra peak bytes | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| AB1 | English | 329.5 (329.3–330.1) | 287.0 (286.8–287.0) | -12.92% | 0 | pass |
| AB1 | Code | 365.0 (364.5–365.3) | 333.2 (333.1–333.4) | -8.73% | 0 | pass |
| BA1 | English | 328.9 (328.8–329.5) | 286.8 (286.7–286.9) | -12.80% | 0 | pass |
| BA1 | Code | 363.9 (363.8–364.2) | 333.2 (333.2–333.6) | -8.43% | 0 | pass |
| BA2 | English | 329.7 (328.5–330.1) | 286.8 (286.6–286.9) | -13.02% | 0 | pass |
| BA2 | Code | 364.3 (363.4–364.9) | 333.3 (333.2–333.4) | -8.51% | 0 | pass |
| AB2 | English | 328.8 (328.2–329.0) | 286.9 (286.4–287.2) | -12.74% | 0 | pass |
| AB2 | Code | 363.4 (363.2–363.8) | 333.0 (332.8–333.0) | -8.36% | 0 | pass |

## Full comparison

Use fresh workers in G1, H1, H2, G2 order. G uses the same prompt
and graph as A. H uses B for the prompt and groups six ordered BF16
projections in **every** captured body, including ordinary decode.
The helper reads the six original weight pointers, writes one FP32
buffer and rounds it to BF16. Pass views of the six regions to the
window. Use the first three regions together for the convolution,
avoiding an extra concatenation. Require zero compiler spills for
the grouped kernel. Check both warm-up and capture for 32 groups,
32 joined views, all 192 projection inputs, 32 outputs and eight
width-128 sparse layers. G must use no grouped calls.

Use the [shared workload](https://github.com/n1024829/vllm-mi250/issues/104)
with raw Tekken inputs, greedy sampling, natural EOS and a cap of 64
output tokens. Require the exact 64 decisions per input. After the
state checks, build a fresh timing graph and warm once per input.
Time three requests per input without the observer. Each worker
adds 504 body and head calls after priming, plus 52 body calls in H.
Rebuild G after timing, check both inputs with 64 outputs, run the
five short controls again and restore the original bindings and
CPU grant. For an ordinary worker, omit the experimental hooks and
start a new process.

Require each H median to reach 20 tokens/s and improve steady decode
by at least 2%, with TTFT at least 5% lower. Both sets of ranges
must be disjoint. No median elapsed increase or more than 4 MiB
extra peak allocation is allowed. Compare H1 with G1 and H2 with
G2 separately for each input. A failure in any pair rejects H.

Report median (minimum–maximum) across the three trials. Input rate
is prompt length divided by TTFT. Decode rate is 63 divided by
elapsed seconds after the first token. Peak is the largest allocated
value and free is the smallest observed value after a timed request.

| Arm | Prompt | TTFT ms | Input tokens/s | Decode tokens/s | Elapsed s | Peak bytes | Free bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | English | 332.8 (331.9–332.9) | 18.03 (18.02–18.08) | 19.469 (19.468–19.472) | 3.569 (3.567–3.569) | 60,523,028,480 | 4,613,734,400 |
| G1 | Code | 367.9 (367.7–368.5) | 19.03 (18.99–19.04) | 19.473 (19.472–19.478) | 3.603 (3.602–3.604) | 60,523,028,480 | 4,613,734,400 |
| H1 | English | 268.4 (268.0–268.5) | 22.36 (22.35–22.39) | 20.951 (20.949–20.956) | 3.275 (3.275–3.276) | 60,523,028,480 | 4,613,734,400 |
| H1 | Code | 311.5 (311.2–311.6) | 22.47 (22.47–22.49) | 20.952 (20.951–20.953) | 3.318 (3.318–3.319) | 60,523,028,480 | 4,613,734,400 |
| H2 | English | 269.3 (269.0–269.7) | 22.28 (22.25–22.31) | 20.881 (20.874–20.883) | 3.287 (3.286–3.287) | 60,523,028,480 | 4,613,734,400 |
| H2 | Code | 312.3 (312.2–312.3) | 22.41 (22.41–22.42) | 20.885 (20.884–20.885) | 3.329 (3.329–3.329) | 60,523,028,480 | 4,613,734,400 |
| G2 | English | 332.3 (332.0–332.9) | 18.06 (18.02–18.07) | 19.466 (19.460–19.466) | 3.569 (3.569–3.569) | 60,523,028,480 | 4,613,734,400 |
| G2 | Code | 366.4 (366.1–366.7) | 19.11 (19.09–19.12) | 19.467 (19.466–19.469) | 3.602 (3.602–3.603) | 60,523,028,480 | 4,613,734,400 |

| Order | Prompt | TTFT change | Decode change | Elapsed change | Extra peak bytes | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| G1 then H1 | English | -19.35% | +7.61% | -8.22% | 0 | pass |
| G1 then H1 | Code | -15.33% | +7.60% | -7.90% | 0 | pass |
| H2 then G2 | English | -18.95% | +7.27% | -7.92% | 0 | pass |
| H2 then G2 | Code | -14.76% | +7.28% | -7.59% | 0 | pass |

Job 12859 completed in 20 min 59 s. H saved 3.48–3.63 ms per
steady step across the four comparisons. The TTFT reduction was
18.95–19.35% for English and 14.76–15.33% for code. Total latency
fell 7.59–8.22% with the same peak allocation. Although the H2
medians were slightly slower than H1, the slowest H trial still
exceeded 20 tokens/s. The whole comparison passed.

All four workers reproduced the original state proof and the
per-prompt histories. Each matched all 37 startup masks and
completed refill, graph restoration, cleared-slot checks and
rollback. Timing used 63 head replays per request. G used 63
body replays. H used 69 for English and 70 for code.

## Build and scope

The three jobs ran on one MI210 each using image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Slurm showed no overlapping allocation on the measured host for
12857 or 12859. Both completed 0:0. Retain the cancellation of 12855.

| Job | Purpose | Wheel SHA-256 |
| --- | --- | --- |
| 12855 | Stalled pilot | `e570b8dd2da46d0788a80afa3b811fdb58cbce448ac84fbc880557d61be76b8b` |
| 12857 | Bounded pilot | `8fc267423e9f8d5b87f8a4ed5770a39b64491356a4af51b310412daac0ea6cdd` |
| 12859 | Full comparison | `9a3ee00b38d55e257bab73d67ae1a9e36f257fe42eea1a3525977385658c63e9` |

This diagnostic covers two cleared inputs after graph capture.
It does not establish worker startup cost, long-prompt behavior,
concurrent throughput, MTP verification or production readiness.
The failures in #171, #172, #217 and #219 stand. Qualification
under #104 and numerical work under #105 remain separate.
