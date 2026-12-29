# Ordered Nano softmax with fixed worker placement

29 December 2026 UTC · [Issue #259](https://github.com/n1024829/vllm-mi250/issues/259)

**Keep the ordered softmax on the grouped short graph.** Job
12862 delivered 22.327–22.341 tokens/s on one MI210 without MTP.
Median time to first token fell to 250.5–250.8 ms on English and
290.6–290.7 ms on code. All four comparisons passed. The probe
is isolated from serving.

## Why rerun this kernel?

[12785](2026-12-29-nano-short-softmax.md) saved 3.16–3.20 ms per
decode step and reached 20.786–20.788 tokens/s. First-token latency
increased by 10.90–10.95% in reverse order. That failed the original
5% limit. The earlier graph-only test in 12711 also failed.

[A separate placement study](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8183498893)
found an 11.85–12.80% change in first-token latency with a different
initialization pair on an unfused control. It cannot establish the
cause of either previous failure. This experiment asks whether
the unchanged arithmetic helps a stronger prompt implementation
when all four workers use the same pair from startup.

## Reproduction

Start from the [cached router model](https://github.com/n1024829/vllm-mi250/commit/1b08e61)
and add the [probe and tests](https://github.com/n1024829/vllm-mi250/commit/0ef244c6da3d66ca93e344836917ebe0f405ac78).
The private integration `63b014bc52008468e908b695400791616b04af75`
uses those files plus the four isolated prompt helpers from
[#247](https://github.com/n1024829/vllm-mi250/issues/247) at
`2f2432fa8c31b2270a651fa2e724264ac597957d` and its replay CPU
test. Model source matches `1b08e61`. Use the locked checkpoint
and tokenizer on a single MI210 with TP1, a 4,096-token context,
two slots, one live target, a 512-token chunk and scalar index.
Set `GRAPH_4K=1`, `PREFILL_4K=1`, `CONV_SILU=1`, `GATED_RMS=1`,
`FUSED_ROUTER=1` and `VOCAB_HEAD=cached_fp32`, each prefixed
with `VLLM_CDNA2_NANO_`. Disable MTP and prefix reuse.

Before importing Torch, make worker threads inherit affinity
and restrict startup to the lower pair of four allocated physical
cores. Check every load-time thread mask, restore the main thread's
grant and use the same lower pair at inference. Check the running
CPU and restore the grant again on exit. This placement limits
the scope of the comparison.

Both arms call `scripts.nano_short_prob.bind` on the idle
target, passing the original `ordered_sigmoid.vector_softmax` for
fallback. Only the candidate uses the returned kernel during timing.
Keep the #219 operands, masks, FP32 reductions, exponential
and launch configuration. Check all probability words, routes,
attention outputs, state, sparse selections, scores, top two,
greedy decisions and stops against the pinned records before
uninstrumented timing. Rebuild the graph without the observer.

### Selecting the comparison

The [cached-head combination](https://github.com/n1024829/vllm-mi250/pull/262)
passed job 12849. The [grouped prompt worker](https://github.com/n1024829/vllm-mi250/pull/265)
passed the one-token screen in 12857 and the full comparison in
12859. Its 20.881–20.952 tokens/s on the two short inputs already
exceeded the #104 speed threshold. This became the control. Only
this comparison ran. The earlier prompt alternative stays unused.

Both G and H now group six ordered input projections per recurrent
layer **and** use six or seven additional body replays on the
cleared prompt. The already captured graph is required. H alone
changes the softmax in that graph. It covers both the input rows
and ordinary single-row decode. The ordinary first use of a worker
remains outside the timing comparison.

For each worker check the eager prompt and the replayed prompt
with the same grouped decode. At each of eight sparse layers,
check the active mask, zero probability on inactive columns and
bitwise equality to 12785 on the first 16 columns of each input
row. The other 112 columns must be inactive with zero mass. Check
the full 128 columns on all 63 decode steps. Require exactly eight
softmax calls per body on warm-up and capture. H must dispatch 16
specialized launches in the two calls together with no spills.
G must dispatch none. Check the original state proof
`f7bb80c21be66820ba0d190eab8ac47216af0e3b10916e9bb75c6b178b636fe4`
and verify the FP32 vocabulary cache against all BF16 source words.

### Timing and decision

Use the [shared protocol](https://github.com/n1024829/vllm-mi250/issues/104)
with the six-token English and seven-token code inputs, a 64-token
cap and natural EOS. Each of four fresh workers warms once and
measures three trials per input without capture. Report median
(minimum–maximum). Input rate divides prompt length by time to
first token (TTFT). Decode divides 63 by the number of seconds
between the first and last token.

Launch G1, H1, H2, G2. Compare adjacent control and trial, once
in each launch order. Keep the original conditions for each input
and order. Require at least 20 tokens/s and 2% higher median decode
with disjoint ranges. Allow up to 5% TTFT regression, no median
elapsed increase and at most 4 MiB extra peak allocation. Any failed
pair rejects the change.

| Arm | Input | TTFT ms | Input tokens/s | Decode tokens/s | Elapsed s | Peak bytes | Free bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | English | 268.9 (268.8–269.1) | 22.31 (22.30–22.32) | 20.902 (20.901–20.904) | 3.283 (3.283–3.283) | 60,523,095,040 | 4,609,540,096 |
| G1 | Code | 311.7 (311.6–311.7) | 22.46 (22.46–22.46) | 20.902 (20.896–20.911) | 3.326 (3.324–3.327) | 60,523,095,040 | 4,609,540,096 |
| H1 | English | 250.5 (250.5–250.7) | 23.95 (23.93–23.95) | 22.334 (22.330–22.339) | 3.072 (3.071–3.072) | 60,523,095,040 | 4,607,442,944 |
| H1 | Code | 290.7 (290.4–290.9) | 24.08 (24.07–24.11) | 22.341 (22.334–22.341) | 3.111 (3.110–3.111) | 60,523,095,040 | 4,607,442,944 |
| H2 | English | 250.8 (250.6–250.9) | 23.93 (23.92–23.94) | 22.327 (22.322–22.331) | 3.073 (3.072–3.073) | 60,523,095,040 | 4,607,442,944 |
| H2 | Code | 290.6 (290.5–291.1) | 24.09 (24.05–24.10) | 22.328 (22.325–22.328) | 3.112 (3.112–3.113) | 60,523,095,040 | 4,607,442,944 |
| G2 | English | 268.5 (268.4–269.1) | 22.35 (22.30–22.35) | 20.938 (20.936–20.941) | 3.278 (3.277–3.278) | 60,523,095,040 | 4,609,540,096 |
| G2 | Code | 311.9 (311.8–312.1) | 22.44 (22.43–22.45) | 20.940 (20.939–20.940) | 3.320 (3.320–3.321) | 60,523,095,040 | 4,609,540,096 |

| Order | Input | TTFT change | Decode change | ms saved per step | Elapsed change | Extra peak bytes | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| G1 then H1 | English | -6.83% | +6.85% | 3.068 | -6.44% | 0 | pass |
| G1 then H1 | Code | -6.74% | +6.88% | 3.080 | -6.46% | 0 | pass |
| H2 then G2 | English | -6.60% | +6.63% | 2.970 | -6.26% | 0 | pass |
| H2 then G2 | Code | -6.83% | +6.63% | 2.969 | -6.27% | 0 | pass |

### Interpretation

G measured 20.902–20.940 tokens/s on the same build. The candidate
saved 2.969–3.080 ms per steady step. Both launch orders improved
decode by 6.63–6.88%, TTFT by 6.60–6.83% and total time by 6.26–6.46%.
Peak allocation was unchanged. H had 2 MiB less free device memory
after the timed requests. The comparison includes the per-row
stream wait in both arms. It does not isolate a cause for any
previous regression.

The new step takes 44.76–44.79 ms. Exceeding 50 tokens/s would
require less than 20 ms per step, a further reduction of more
than 55.3%. Use [#263](https://github.com/n1024829/vllm-mi250/issues/263)
to remeasure the device breakdown after the head, grouped projection
and softmax changes.

### Evidence and rollback

Job 12862 ran on one MI210 in 20 min 52 s. The parent completed 0:0 with no
visible overlapping allocation on that node. Each worker matched
all 37 thread masks. The allocation ran 30 runtime CPU checks,
28 replay checks and three device tests. The runtime image was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
The wheel SHA-256 was
`5aa56276488380add0a44eab00acaa92db25b7556cc13bfd24080eabf30ad754`.

Each worker matched both state histories, all prompt and decode
probability words and all 64 output decisions per input. The
instrumented graph was discarded. After priming, each timing
worker recorded 504 head and 556 body calls including warm-ups.
The warm-up and capture in H each dispatched the candidate kernel
eight times with zero reported spills.

After timing, each worker rebuilt the previous graph, ran the two
64-output requests without the short softmax, repeated the five
short controls and checked the cached head and original bindings.
To roll back, start a fresh process with the unmodified ordered
softmax and no experimental hooks.

These are target-only short-prompt diagnostics. They do not measure
the first request on a new worker, long prompts, concurrent requests
or native MTP. Keep the #104 and #105 requirements separate.
