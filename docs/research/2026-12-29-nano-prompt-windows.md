# Batch ordered GDP windows for a short Nano prompt

29 December 2026 · [Experiment #213](https://github.com/n1024829/vllm-mi250/issues/213)

**Keep G for short-prompt experiments.** In MI210 job 12752, time to
first token fell by 12.76–35.49% on English and 15.70–38.22% on code.
Every comparison passed the 10% requirement. Peak allocation was
unchanged. Steady decode stayed within 0.15% of D at 19.398–19.442
tokens/s. Neither the 20 nor the 50 tokens/s milestone was reached.

Individual workers were consistent across three trials, but the
two D workers differed by 73 ms on English and 89 ms on code. The G
workers differed by 111 and 124 ms respectively. Even the slower
G worker beat the faster D worker on both inputs. Use the smaller
gains for planning. These comparisons cannot isolate the cause of the
worker variation or predict a combined result with a different graph.

## Results

| Arm | Input | TTFT (s) | Input tokens/s | Decode tokens/s | Elapsed (s) |
| --- | --- | --- | --- | --- | --- |
| D1 | English | 0.693 (0.693–0.694) | 8.65 (8.65–8.66) | 19.426 (19.421–19.426) | 3.936 (3.936–3.938) |
| G1 | English | 0.605 (0.605–0.605) | 9.92 (9.92–9.92) | 19.399 (19.394–19.404) | 3.852 (3.852–3.853) |
| G2 | English | 0.494 (0.493–0.495) | 12.14 (12.11–12.18) | 19.442 (19.435–19.445) | 3.735 (3.733–3.736) |
| D2 | English | 0.766 (0.765–0.767) | 7.83 (7.82–7.84) | 19.427 (19.425–19.430) | 4.009 (4.009–4.009) |
| D1 | Code | 0.797 (0.796–0.798) | 8.78 (8.77–8.79) | 19.425 (19.419–19.430) | 4.040 (4.040–4.042) |
| G1 | Code | 0.672 (0.671–0.672) | 10.42 (10.41–10.43) | 19.398 (19.395–19.399) | 3.920 (3.919–3.920) |
| G2 | Code | 0.548 (0.548–0.548) | 12.78 (12.77–12.78) | 19.442 (19.433–19.444) | 3.789 (3.788–3.790) |
| D2 | Code | 0.886 (0.885–0.887) | 7.90 (7.89–7.91) | 19.427 (19.425–19.429) | 4.129 (4.129–4.130) |

| Order | Input | TTFT change | TTFT ranges separated | Elapsed change | Decode change | Peak change (bytes) | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DG | English | -12.76% | Yes | -2.13% | -0.14% | +0 | pass |
| DG | Code | -15.70% | Yes | -2.96% | -0.14% | +0 | pass |
| GD | English | -35.49% | Yes | -6.82% | +0.08% | +0 | pass |
| GD | Code | -38.22% | Yes | -8.24% | +0.08% | +0 | pass |

| Arm | Peak allocated (bytes) | Minimum free sample (bytes) |
| --- | --- | --- |
| D1 | 60,523,028,480 | 4,613,734,400 |
| G1 | 60,523,028,480 | 4,609,540,096 |
| G2 | 60,523,028,480 | 4,609,540,096 |
| D2 | 60,523,028,480 | 4,613,734,400 |

The first comparison is D1 then G1 and the second is G2 then D2.
Changes are relative to the corresponding D median, except for peak
allocation where the table gives the difference in bytes. Slurm
accounting showed no other visible allocation on the host during the
20 minutes 30 seconds of this job.

## Output, dispatch and rollback

Both G workers matched all 416 one-row updates and passed the 4–17 row
boundary sweep. Every worker passed all five short controls at the
original 0.10 nat bound, English refill, and exact checks against the
12680 state and 12692 history receipts. All measured requests reached
the 64-token cap. Token IDs, scores, top two and stop reasons agreed
exactly. The parity passes matched routes, residuals, recurrent state,
convolution history, sparse positions and attention output. Each
worker verified 125 decode replays in parity and 503 across warm-up
and timed runs, including the cached head and router. G restored
the original function and D2 reproduced D's outputs and state.

The script is isolated from model registration. Omit the wrapper to
restore D. No change to serving, weights, defaults or native MTP.
These diagnostic results leave the failures in
[#171](https://github.com/n1024829/vllm-mi250/pull/171),
[#209](https://github.com/n1024829/vllm-mi250/pull/209) and
[#212](https://github.com/n1024829/vllm-mi250/pull/212) intact.

## What changed

[Trace 12739](https://github.com/n1024829/vllm-mi250/blob/de5a3f5/docs/research/2026-12-28-nano-short-gdp.md)
found tens of thousands of eager launches even for short prompts.
For a first, contiguous 5–16 token prompt on one request, G partitions
the rows into the fewest groups of 2–4 without a one-row tail. It calls
the existing ordered verification window for the seven BF16 projections
and advances the convolution history and FP32 state in order. Only the
last history and state go back to the request slot.

At six tokens this replaces 192 one-row windows with 64 windows of three.
At seven it replaces 224 with 32 pairs of four and three. The corresponding
projection calls fall from 1,344 and 1,568 to 448 per prompt. These are
counts of calls to `project`. Device launch counts may differ.
Each matrix still uses a separate call to `ordered_mv`. Only the second
grid dimension changes. The implementation does not stack weights or
alter the reduction.

For the compiler check, use Triton 3.8.0 with the HIP gfx90a wave64
target, one warp, one stage and FP fusion disabled. For aligned pointers
with 32-bit range, test K = 3,072 with and without 16-divisible M and
K = 1,536 with 16-divisible M. All three assemblies reported 30 vector
registers, 256 bytes of shared memory and zero private segment bytes,
with separate FP32 multiply and add. This offline check cannot measure
runtime occupancy or spills.

## Reproduction

The [predeclared comparison](https://github.com/n1024829/vllm-mi250/issues/213#issuecomment-8169633075)
uses D from [#168](https://github.com/n1024829/vllm-mi250/pull/168).
Start at [the isolated experiment](https://github.com/n1024829/vllm-mi250/commit/a0d146a)
on `73d7637`. For both arms apply the #168 router and head compatibility
changes to Nano's `candidate.py` and `integration.py`, keeping the current
context guard. This gives private integration
`0d9693fb2fcaf4a6f05fbd296df2c7a27dd9ea04`.

Use the locked Nano checkpoint and tokenizer, one MI210, TP1, a 4K
context, a 512-token chunk limit and one active request on the two-slot
engine. Enable `GRAPH_4K`, `PREFILL_4K`, `CONV_SILU`, `GATED_RMS` and
`FUSED_ROUTER` with the `VLLM_CDNA2_NANO_` prefix. Select
`VOCAB_HEAD=cached_fp32` with the same prefix. Disable MTP and prefix
reuse. In G alone, wrap `model.gdp` inside the worker with
`scripts.nano_prompt_windows.prompt`, keeping the original as fallback.
For timed G requests raise on any fallback of 5–16 rows. Leave the
one-row decode graph unchanged.

Before timing, compare all seven addresses and each grouped output,
convolution history and FP32 snapshot against a one-row call starting
from the same state. For each G arm require 416 updates across 128
windows and 32 layers. Reuse the first observed layer's inputs to
check lengths 4–17, including both boundaries on the original path.
Compare the entire three-slot pool with the original after each request
and require untouched neighbours.

Use the [#104 protocol](https://github.com/n1024829/vllm-mi250/issues/104)
with fresh D1, G1, G2, D2 workers. Keep English (six raw Tekken tokens)
and code (seven) separate. Clear all 72 caches before every request.
After parity, rebuild the graph and warm once per input per worker.
Measure three capture-free trials per input without profiling. Allow
natural EOS with a 64-token cap. Report medians (min–max). Input
tokens/s divides prompt length by time to first token (TTFT), including
first-token work. Steady decode divides the remaining 63 tokens by
elapsed time after the first token. Peak is the framework allocation
high-water mark after resetting statistics before warm-up. Free memory
is sampled after warm-up and after the trials for each input.

Require at least 10% lower median TTFT with non-overlapping ranges on
each prompt in each order. Also require no increase in median elapsed
time, at most 1% median decode loss and at most 16 MiB extra peak.

The pinned runtime SHA-256 was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
The wheel SHA-256 was
`e7aca3c9c26a7bb8329ea8ecda490518b6c3a5ab2c0c878db715b91be8f997fa`.
Job 12752 also passed 21 CPU, 34 draft CPU and 63 runtime CPU checks
on the integration. Separate CPU checks rejected 48 faulty dispatch or
state cases and 70 corrupt receipt or timing cases.
