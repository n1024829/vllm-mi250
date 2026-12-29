# Ordered convolution and gated RMS on short Nano prompts

29 December 2026 · [Experiment #229](https://github.com/n1024829/vllm-mi250/issues/229)

## What the comparison measures

[Job 12739](https://github.com/n1024829/vllm-mi250/blob/de5a3f5/docs/research/2026-12-28-nano-short-gdp.md)
measured 67.42 ms of GPU work on the English input and 78.42 ms on
code in the convolution and RMS bucket. That profile used an earlier
configuration and included work outside the two recurrent windows.
It cannot predict the end-to-end benefit.

A starts with the [two-window prefill](https://github.com/n1024829/vllm-mi250/pull/216)
and [ordered router](https://github.com/n1024829/vllm-mi250/pull/244) tested
in 12815. B also uses the existing ordered convolution with SiLU and
gated RMS kernels on each of the 32 recurrent layers. English has
two three-row windows. Code has four rows then three. Both arms keep
the same projections, recurrent updates, history writes, sparse
attention, expert dispatch and one-row decode graph.

This is a target-only worker on one MI210 with TP1, a 4,096-token
context, a 512-token scheduler budget, two sequence slots and one
live request. Prefix caching and speculative decoding stay off. The
worker keeps the FP32 vocabulary cache and restricts the inference
thread to the lower pair of four allocated CPU cores during measurement.
It restores the original affinity on exit. Only the combined experimental
worker includes the dependencies. No serving changes.

## One-token comparison

The [decision rule](https://github.com/n1024829/vllm-mi250/issues/229)
requires at least 5% lower median time to first token (TTFT), disjoint
ranges and at most 4 MiB additional peak allocation in **every** pair
before proceeding to fresh workers. One worker holds the graph and
weights across eight periods. English runs first in ABBA. Code runs
first in BAAB. Each period warms each input once and measures three
cleared requests per input. The table gives medians and min–max.

| Pair | Prompt | A median ms (range) | B median ms (range) | TTFT reduction | Peak change (B) | Passed |
| --- | --- | --- | --- | --- | --- | --- |
| AB1 | English | 374.4 (373.7–374.7) | 327.3 (327.2–329.1) | 12.59% | 0 | yes |
| AB1 | Code | 409.8 (409.3–410.3) | 362.8 (362.5–362.9) | 11.48% | 0 | yes |
| BA1 | English | 374.3 (373.7–374.9) | 327.9 (327.8–327.9) | 12.39% | 0 | yes |
| BA1 | Code | 409.6 (409.2–409.8) | 362.8 (362.4–364.4) | 11.43% | 0 | yes |
| BA2 | English | 374.6 (374.3–375.2) | 327.5 (327.4–328.4) | 12.56% | 0 | yes |
| BA2 | Code | 409.6 (409.4–409.8) | 363.2 (363.0–363.2) | 11.35% | 0 | yes |
| AB2 | English | 373.8 (373.8–374.8) | 327.7 (327.6–328.1) | 12.35% | 0 | yes |
| AB2 | Code | 409.6 (409.1–409.8) | 363.3 (362.9–364.2) | 11.30% | 0 | yes |

All eight comparisons in MI210 job 12829 cleared the first stage.
The worker restored A and checked 377 replays. A separate GPU check
started after timing ended. The first stage measures warm-worker
arrival to first token and says nothing about steady decode.

## Full 64-token comparison

The second stage follows the [short benchmark](https://github.com/n1024829/vllm-mi250/issues/104)
in fresh A1, B1, B2, A2 workers. Use the same six and seven raw
Tekken IDs per prompt as in that benchmark, natural EOS and a cap
of 64 decisions. Initialize every worker on the same core pair before
importing Torch. Require all thread masks at load to match the pair.
Restore the grant and restrict the inference thread to the same pair
for measurement. This follows the
[initialization result](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8183498893).
The pilot fixed inference placement only. Compare within each stage.

The timing graph is rebuilt without the numerical audit. Each worker
runs English then code, one warm request and three timed requests
per input, clearing state before each. All trials reached the cap.
Input rate divides prompt length by TTFT. Decode divides the remaining
63 decisions by elapsed time after the first token. Each column gives
the median and min–max of three trials. Peak is per worker after reset.

Require a median TTFT reduction of at least 5% with disjoint ranges,
no median elapsed increase, at most 1% median decode loss and at most
4 MiB extra peak allocation in each of the four comparisons.

| Arm | Prompt | TTFT ms | Input tokens/s | Decode tokens/s | Elapsed s | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 | English | 408.5 (408.4–409.4) | 14.69 (14.66–14.69) | 19.519 (19.518–19.520) | 3.636 (3.636–3.637) | 60,523,028,480 |
| A1 | Code | 446.1 (446.0–447.8) | 15.69 (15.63–15.69) | 19.516 (19.512–19.521) | 3.675 (3.673–3.676) | 60,523,028,480 |
| B1 | English | 333.2 (332.4–333.4) | 18.01 (18.00–18.05) | 19.537 (19.535–19.542) | 3.558 (3.556–3.558) | 60,523,028,480 |
| B1 | Code | 367.9 (367.4–368.0) | 19.03 (19.02–19.05) | 19.534 (19.534–19.539) | 3.593 (3.592–3.593) | 60,523,028,480 |
| B2 | English | 332.7 (332.5–333.2) | 18.03 (18.00–18.05) | 19.560 (19.559–19.562) | 3.554 (3.553–3.554) | 60,523,028,480 |
| B2 | Code | 368.2 (367.5–368.2) | 19.01 (19.01–19.05) | 19.559 (19.548–19.561) | 3.589 (3.589–3.590) | 60,523,028,480 |
| A2 | English | 380.2 (380.0–381.1) | 15.78 (15.74–15.79) | 19.569 (19.568–19.574) | 3.600 (3.599–3.600) | 60,523,028,480 |
| A2 | Code | 415.9 (415.5–416.2) | 16.83 (16.82–16.85) | 19.570 (19.566–19.571) | 3.635 (3.635–3.636) | 60,523,028,480 |

| Order | Prompt | TTFT change | Ranges separated | Decode change | Elapsed change | Peak change (B) | Decision |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| A1 then B1 | English | -18.42% | yes | +0.09% | -2.15% | 0 | pass |
| A1 then B1 | Code | -17.52% | yes | +0.09% | -2.24% | 0 | pass |
| B2 then A2 | English | -12.50% | yes | -0.05% | -1.28% | 0 | pass |
| B2 then A2 | Code | -11.46% | yes | -0.06% | -1.26% | 0 | pass |

**Keep both prompt fusions in the isolated short-prompt worker.**
Job 12848 lowered TTFT by 47–78 ms in both orders. All 37 threads
at load had the expected mask in each worker. Even with this control,
A1 exceeded A2 by 28–30 ms. The two candidate medians differed by
less than 1 ms per prompt. The earlier single-worker comparison also
cleared the gate. The fresh-worker spread remains unexplained, so
the larger first-order gain should not be assumed on every launch.

The unchanged decode path moved by −0.06% to +0.09%. None of the four
B medians reached the 20 tokens/s baseline or the higher #109 target.
The measured reduction in total latency was 1.26–2.24%. The #224 and
#229 percentages have different controls and cannot be added.

## Correctness, dispatch and rollback

Each B prompt made 64 convolution/SiLU and 64 gated RMS calls outside
the graph, one of each for every window. A made none. Both paths kept
the one-row graph calls. The audited fusion kernels reported zero
spills. The paired checks compared mixed outputs, history writes,
readouts, intermediate FP32 recurrent states, route decisions and
sparse attention histories. All matched. The seven- and six-token
inputs hit the same 196 and 168 router rows in both arms. The
combined window and routing digest was
`1c4a87a3b5e97cb74556c599e153e2b41c3cca0f2ae1a616af340c51fc1ca0f7`.

Each worker passed five short controls, a cleared English refill and
the boundary probes from 4 through 17 input rows. All timed IDs,
scores, top two and stops matched A1. The decode graph warmed and
captured once and replayed 503 times in each timing phase. The
first warm request captures on its first decode step. The other
seven requests each contribute 63 replays. The vocabulary cache,
projection pointers and dispatch checks passed after timing. Exiting
the request wrapper restores the original methods. Fresh A2 repeats
the control with both prompt fusions disabled.

## Reproduction on 29 December 2026 UTC

Use the [cold router recipe](https://github.com/n1024829/vllm-mi250/blob/46ad502/docs/research/2026-12-29-nano-cold-route.md#reproduction-and-rollback)
with the locked checkpoint, tokenizer and worker at
`f5634d33f3ac835824539fd95a613c142a2d0b8f`. Add the three files from
[612626c](https://github.com/n1024829/vllm-mi250/commit/612626ca7e4aa15154f035637d40c7c43b448258)
to reproduce private integration
`9749a39ea8a176293e10ebffa5bdf1642e3f103a`. In B only, enter
`scripts.nano_prompt_fusion.prompt(target, engine, len(ids))`
inside the existing cold router context before generating either
cleared request. Leave the two projection windows enabled in both
arms. The context managers have to span the complete request in
the isolated worker. The public helper installs no serving hooks.

Runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Slurm accounting showed no other allocation on the measured host
during either job. Both jobs completed with exit 0:0.

| Job | Purpose | Wheel SHA-256 |
| --- | --- | --- |
| 12829 | One token | `8b33d6d55bb1af3d260925c2790ed1edd0ea7c0d180991eb348ddb78ef05ce3b` |
| 12848 | 64 tokens | `3d587f33400ae08779473ca304191db3157d0eb9932f2db6d3e8c339f19ea7e7` |

This is a diagnostic on warm short prompts in one specific target-only
configuration. It cannot establish 4K prefill performance, concurrent
throughput, MTP acceptance or production qualification. Keep #105
and the earlier #172, #217 and #219 rejections separate.
