# Nano whole-prompt projections on one MI210

29 December 2026 · Diagnostic · TP1 · Target only

**Retire H and keep G as the control.** The new prompt path passed
all eight comparisons on a shared graph. With grouped decode in fresh
workers, steady decode rose from 19.43–19.45 to 20.92–20.95 tokens/s
and total time fell by 6.56–7.76%. The first code comparison missed
the required 3% reduction in time to first token. The measured
reduction was 2.85%. Leave the serving path unchanged.

## Change and controls

[Issue #217](https://github.com/n1024829/vllm-mi250/issues/217)
tests whether the whole prompt benefits from a single ordered GDP
window. G is the [12752 control](https://github.com/n1024829/vllm-mi250/pull/216).
It uses two smaller windows for each of the six-token English and
seven-token code inputs. H uses one window. For 32 layers and seven
projections per window, G makes 448 projection calls per prompt. H
makes 64 by grouping the six independent projections into one and
running the output projection once. The FP32 recurrent state still
advances one token at a time. Both paths use the same seven BF16
weight addresses. No stacked weights are required.

Start from [9d457c4](https://github.com/n1024829/vllm-mi250/commit/9d457c41fb74af9ad054b7f4d477ca7a79d50edd)
on 73d7637. For private integration
`41f363413e0783b820a6c35aaae7df3a80999c34`, include
`scripts/nano_prompt_windows.py` from #216 and the same router and
vocabulary head compatibility changes used by 12752 in
`candidate.py` and `integration.py`. These three files match the
12752 source at 0d9693f. The six-matrix kernel matches 8264424b.
Preserve the negative results of #158, #172 and #71.

Use the locked checkpoint and tokenizer, one MI210, TP1, 4,096 context,
512 batched tokens, scalar index, one active request and two slots.
Use the `VLLM_CDNA2_NANO_` prefix for `GRAPH_4K=1`, `PREFILL_4K=1`,
`CONV_SILU=1`, `GATED_RMS=1`, `FUSED_ROUTER=1` and
`VOCAB_HEAD=cached_fp32`. Disable MTP and prefix reuse. Keep the
original CPU affinity. Wrap `model.gdp` with
`scripts.nano_prompt_windows.prompt`. Replace its module's `_run`
with `scripts.nano_whole_prompt.run` for H only. Keep the original
fallback outside a single contiguous cold 5–16 token TP1 prompt.

## First-token diagnostic

Job 12765 ran in 8m29s, completed 0:0 with no visible overlapping
allocation on the same host and passed all 21 CPU, 39 draft, 2 GPU
and 63 runtime CPU checks. Runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel SHA-256
`abf198bb7285db1439786700ed85f9b2cc5e7e2f017427b649288e434ad50587`.

The two parity runs matched the 12680 state and 12692 history hashes.
These cover route order, residuals, convolution, recurrent state,
sparse selection, attention outputs, IDs, scores, top two and stops.
Both arms also passed five controls and English refill. Check the
grouped BF16 results against individual projections, the convolution
history, output and every FP32 snapshot against the one-row reference.
Across both prompts, 128 G windows and 64 H windows performed 416
updates per arm. Sweep lengths 4–17, including the fallback boundaries
and two untouched slots. The grouped kernel used 41 vector registers
at lengths 5–8 and 54 at 9–16, with no reported spills.

Hold the same ordinary decode graph throughout the timing sequence.
Run GHHG with English first, then HGGH with code first. Per period
and input, clear state before each one-token completion. Warm up once,
then take three observations. Require matching first IDs, scores and
top two. Pair adjacent periods. Each comparison requires at least
3% lower median time to first token (TTFT), disjoint ranges and at
most 4 MiB additional peak allocation.

| Pair | Prompt | G median ms (range) | H median ms (range) | TTFT reduction | Peak change (B) | Passed |
| --- | --- | --- | --- | --- | --- | --- |
| GH1 | English | 494.3 (494.1–494.5) | 431.0 (430.3–432.2) | 12.80% | 491,520 | yes |
| GH1 | Code | 549.1 (543.8–550.3) | 481.3 (478.8–481.7) | 12.35% | 1,758,720 | yes |
| HG1 | English | 490.4 (488.5–492.2) | 429.3 (426.4–430.3) | 12.45% | 491,520 | yes |
| HG1 | Code | 550.6 (545.1–551.0) | 480.5 (479.9–480.6) | 12.73% | 1,758,720 | yes |
| HG2 | English | 489.7 (488.8–489.9) | 429.2 (428.0–429.3) | 12.36% | 491,520 | yes |
| HG2 | Code | 543.7 (543.6–548.2) | 480.1 (480.1–480.4) | 11.70% | 1,758,720 | yes |
| GH2 | English | 493.7 (488.7–495.3) | 429.3 (425.8–430.4) | 13.05% | 491,520 | yes |
| GH2 | Code | 550.4 (550.0–551.7) | 479.2 (478.8–480.7) | 12.94% | 1,758,720 | yes |

All eight comparisons passed. G peaks ranged from 60,477,646,848 to
60,477,652,992 bytes. H peaks ranged from 60,478,138,368 to
60,479,411,712 bytes. Before timing, warm both prompts on G and
check the uninstrumented H path on 64-token requests. Require 125
replays after G warm-up and 251 after H. The one-token requests
did not change this count. The final G rollback reached 377 with
unchanged graph objects and no requests left in the engine.

## Fresh workers with grouped decode

Use the [#104 protocol](https://github.com/n1024829/vllm-mi250/issues/104)
on the same image, integration and inputs. Launch G1, H1, H2, G2
in separate workers. In H only, use the [#172 grouped
projection](https://github.com/n1024829/vllm-mi250/pull/209)
in the one-row decode graph as well. Job 12732 had reached
20.97–21.00 tokens/s with that projection and a different prompt
path, missing its first-token requirement against D. Compare against
G here. The two changes in H prevent attributing the full effect to
the new prompt kernel.

In each worker, check the same intermediate histories, controls,
refill and boundary lengths before timing. Require one capture and
125 replays in the parity check. Rebuild the graph and reset peak
allocation statistics. Clear 72 state entries before every request.
For each input, warm up once and time three requests without profiling.
Allow natural EOS with a limit of 64 tokens. Require matching IDs,
scores, top two and stops on every request. Expect 503 replays
across warm-up and measurement and no recapture. Restore the original
functions after each arm. G2 checks rollback in a fresh worker.

Require at least 20 tokens/s and a 2% median steady decode gain
alongside a 3% reduction in median TTFT. Both metrics must have
disjoint ranges. Allow no increase in median elapsed time and at
most 4 MiB extra peak allocation. Apply every check to each input in
each launch order.

The table reports median (minimum–maximum). Prompt rate divides
input length by TTFT, including the first token. Steady decode
divides the other 63 tokens by elapsed time after the first token.
Peak is the framework allocation high-water mark for the worker.

Job 12772 completed 0:0 in 21m18s without visible overlap on the
same node. Wheel SHA-256
`a262e1a876c8b5e6c0713532d47753cd33cd3f3cf7306badc3563a2d4f77723f`.
The same 21 CPU, 39 draft CPU, 2 GPU and 63 runtime CPU checks
passed. So did the five short controls with the original 0.10 nat
score tolerance, English refill, exact state and history comparisons
and graph checks. Both H workers recorded 32 grouped calls and
32 joined outputs in the capture. Both G workers used the original
projection path. Each worker restored the prompt functions. G2
reproduced G1's IDs, scores, top two, stops and histories.

| Arm | Input | TTFT ms | Prompt tokens/s | Decode tokens/s | Elapsed s | Peak bytes |
| --- | --- | --- | --- | --- | --- | --- |
| G1 | English | 497.5 (496.4–498.8) | 12.06 (12.03–12.09) | 19.448 (19.443–19.449) | 3.737 (3.737–3.738) | 60,523,028,480 |
| H1 | English | 476.0 (476.0–477.0) | 12.60 (12.58–12.61) | 20.947 (20.943–20.950) | 3.484 (3.483–3.485) | 60,523,028,480 |
| H2 | English | 428.0 (426.7–428.5) | 14.02 (14.00–14.06) | 20.917 (20.914–20.917) | 3.440 (3.439–3.440) | 60,523,028,480 |
| G2 | English | 487.5 (487.1–488.0) | 12.31 (12.30–12.32) | 19.434 (19.429–19.441) | 3.729 (3.729–3.730) | 60,523,028,480 |
| G1 | Code | 551.4 (551.0–551.5) | 12.70 (12.69–12.71) | 19.440 (19.436–19.442) | 3.792 (3.792–3.793) | 60,523,028,480 |
| H1 | Code | 535.6 (534.8–535.8) | 13.07 (13.06–13.09) | 20.949 (20.940–20.949) | 3.543 (3.542–3.544) | 60,523,028,480 |
| H2 | Code | 480.4 (480.2–480.8) | 14.57 (14.56–14.58) | 20.919 (20.917–20.920) | 3.492 (3.492–3.493) | 60,523,028,480 |
| G2 | Code | 540.6 (540.3–540.7) | 12.95 (12.95–12.96) | 19.434 (19.433–19.437) | 3.782 (3.782–3.782) | 60,523,028,480 |

| Order | Prompt | TTFT change | Decode change | Time saved per step (ms) | Elapsed change | Peak change (B) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1H1 | English | -4.32% | +7.71% | 3.680 | -6.76% | +0 | yes |
| G1H1 | Code | -2.85% | +7.76% | 3.705 | -6.56% | +0 | no |
| H2G2 | English | -12.21% | +7.63% | 3.648 | -7.76% | +0 | yes |
| H2G2 | Code | -11.13% | +7.64% | 3.652 | -7.67% | +0 | yes |

Allocated peak matched in every arm. Free memory sampled after
warm-up and after each input ranged from 4,609,540,096 to
4,682,940,416 bytes on G and 4,596,957,184 to 4,674,551,808 on H.

## Interpretation and rollback

The 55 ms difference between H1 and H2 code TTFT exceeded the
within-worker spread. The shared-graph test had held the worker
fixed. Neither experiment establishes the cause of the variation
between workers. [Issue #73](https://github.com/n1024829/vllm-mi250/issues/73)
investigates host placement separately. Keep the failed comparison
even if a later test identifies a cause.

All four H medians cleared the #104 speed floor and none reached
the #109 target. This isolated comparison cannot qualify serving,
MTP, longer prompts or concurrent requests. Returning to G removes
both the grouped graph projection and the whole-prompt override.
Dropping the worker wrappers entirely restores the original serving
code. The trial files are removed from the final change. The linked
commit preserves them for reproduction.
