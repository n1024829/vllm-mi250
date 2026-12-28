# Mini DSpark work per emitted token · 28 December 2026

**Keep seven.** Fewer verifier rows can cost more when they require extra
draft passes and KV scans. No width or sampling change earns a device trial
yet. [Prospective comparison](https://github.com/n1024829/vllm-mi250/issues/141#issuecomment-8144166277)
from e317681, code a019dcc. Run on CPU with the draft extras installed.

~~~sh
python -m scripts.mini_verification
python -c "from scripts.mini_verification import sampling_control; print(sampling_control())"
python -m pytest --tier draft_cpu tests/draft_cpu/test_mini_verification.py tests/draft_cpu/test_dspark.py tests/draft_cpu/test_mini_offline.py
~~~

## Real observations and the missing comparison

The [original CPU walk](2026-12-16-dspark-policy.md) had 874 post-anchor
tokens from ten development prompts, seven natural stops and three caps.
Use the original draft column only. Seven took 282 rounds, 2,256 rows,
600 accepted, 3.099 tokens/round. Trim-four took 309 rounds and 1,545 rows.
At equal fixed cost the scalable fraction f of a seven-round cost must
exceed (1−282/309)/(3/8) = 23.3% just to break even. Padding to eight
removes that opportunity. The [independent direct-four replay](2026-12-19-mini-load.md)
took 311 rounds and 1,555 rows and changed 281/874 proposal prefixes.
This changes the draft computation. It is excluded from same-chain comparisons.
The [width interface](../../src/vllm_cdna2/models/inkling2_mini/mini_width.py)
distinguishes these cases and currently constrains the worker to 4K.

[1,008 matched device requests](2026-12-19-mi210-results.md) preserved IDs,
but switching at three clients moved C4 aggregate by +7.3% and −15.0% across
orders. Latency increased in both. The archived C4 simulation reduced rows
2,256→1,613 while decode waves rose 86→93. The next budget depends on the
previous scheduled batch, and drain, refill, graph buckets and prefill
change the time spent at each width. Those mechanisms explain why row
savings do not predict sign. The precise cause of the reversal remains
unknown without the per-wave device traces. [Sampler job 12019](2026-12-23-mini-sampler.md)
passed recovery but breached 1.05 first-token ratio in order zero. Retain
that rejection independently of throughput.

## A test of recent rejection history

Synthetic verifier fixtures only. No checkpoint, replacement proposal model,
or real private draft trajectories. In a private replay, populate Trace with
fixed target continuations after the anchor and seven IDs at every offset
from [the existing publisher replay](../../tests/helpers/mini_width_replay.py),
using the exact fcd43a4 target, matching original mtp.safetensors, shared
prefix states and original probabilities. Do not infer unobserved positions
from aggregate counts. The test vectors supply known matches and mismatches
to the unchanged accepted_prefix helper, never proposals to a runtime.

Python 3.12.16 random.Random, development seeds 181218–181233, disjoint
held-out 281218–281233. Each seed drives paired input families, length
73–384 ending in EOS or capped at 512, alternating 48-offset easy/difficult
spans (0.93/0.53 per-position match probabilities). C1/C2/C4 refill when a
slot completes. Use one pending budget per request. Keep seven at C1.
At C2+ trim the **next** draft after two consecutive waves where all active
requests accepted at most two. Reset the streak when membership changes.
Compare this with trimming everywhere and the old concurrency-only rule.
Charge seven draft positions every time. Verifier rows include the anchor.
Waste counts evaluated rows beyond emitted tokens, including terminal tails.
Each walk checks target IDs and stops, even on full acceptance.

| Held-out EOS, C4 | Accepted / round | Emitted / round | Request rounds / waves | Rows / wasted | Corrections | Logical KV reads, GiB per full layer at 256K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven | 2.213 | 3.202 | 1226 / 323 | 9808 / 5882 | 1009 | 1226.67 |
| Trim four | 1.766 | 2.757 | 1424 / 379 | 7120 / 3194 | 1000 | 1424.79 |
| Concurrency | 1.772 | 2.763 | 1421 / 375 | 7216 / 3290 | 1007 | 1421.78 |
| Recent | 2.192 | 3.182 | 1234 / 325 | 9533 / 5607 | 1008 | 1234.67 |

All emitted 3,926 tokens with 16 EOS. Seven rejected at positions 1–7
460/215/143/97/39/37/18 times. The capped cohort emitted 8,192 tokens
and 16 length stops. Context labels 3,584 plus up to 512 tokens and 262,144
plus continuation change **traffic accounting only**. Same synthetic IDs.
A logical scan reads 4,096 bytes per cached position per full layer
(K/V × eight heads × 128 × BF16). Seven reads 17.43 GiB in the short
cohort and writes 38.31 MiB of candidate rows per layer. No prefix reuse,
cross-wave cache hits, eviction or repeated tile loads are modelled.
The separate FP32 logit materialisation scenario uses 201,024 columns,
13.77 GiB cumulative draft plus target writes for seven, 12.80 for trim,
21.47 MiB peak C4 draft logits alone. These are logical quantities, not
measured HBM transfers or peak model memory.

## Sensitivity

One full seven wave costs 1 hypothetical unit before sampling. Draft 0.30
and fixed verification 0.60−f scale with active lanes, variable verification
f with evaluated rows, launch 0.10 per wave. A separate scenario adds 0.15
per full active batch for sampling with trajectories frozen. No timings.
Percent change in cost per correct token versus seven, negative is better.

| Held-out workload | Policy | f=10% | 25% | 50% | Padded, 25% | Extra sampling, 25% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| EOS C1 | Trim | +11.79 | +5.26 | −5.63 | +16.15 | +6.68 |
| EOS C2 | Recent | +0.89 | −0.58 | −3.02 | +1.86 | −0.26 |
| EOS C4 | Trim | +11.94 | +5.44 | −5.39 | +16.27 | +6.83 |
| EOS C4 | Concurrency | +11.72 | +5.40 | −5.13 | +15.93 | +6.76 |
| EOS C4 | Recent | +0.31 | −0.21 | −1.07 | +0.65 | −0.10 |
| Cap C4 | Recent | −0.22 | −0.79 | −1.73 | +0.16 | −0.67 |

Development C4 recent at 25% was −0.27% EOS and −0.72% capped.
The small benefit reverses under padding. The held-out experiment does
not establish actual acceptance, graph coverage, latency or model quality.

## Sampling and next action

Independent categorical control, seed 281218, 40,000 draws. For target
(0.1,0.2,0.7) and proposal (0.7,0.2,0.1), accept i with min(1,pᵢ/qᵢ),
else sample the normalised positive residual. Observed frequencies
(0.099225,0.200850,0.699925), acceptance 0.3998 versus exact 0.4.
Tests cover forced first rejection and correction, full acceptance and bonus,
cancellation, stale ownership and slot reuse. The ±0.01 test tolerance is
a toy regression check only. Actual sampled runs require the exact proposal
probabilities, target distribution and rollback state, separately from greedy.

First collect **seven-only** observed graph widths, per-offset acceptance,
launch gaps, Markov logits and temporary traffic with sealed inputs.
Only if materialisation dominates, test consuming bias and base logits
together with a stable greedy reduction, preserving each dependent Markov
step, FP32 rounding and tie order. Eliminating one full draft write/read
would avoid at most 42.94 MiB logical C4 traffic per wave in that scenario.
Do not combine dependent steps or discard probabilities in sampled mode.
Reject if a profiler finds no such buffer or paired gains vanish. Require
[#137](https://github.com/n1024829/vllm-mi250/pull/143) and actual recovery
evidence before qualification. Drop the replay, restore seven and clear any
experimental width, rebuild graphs and rerun the unchanged control.
