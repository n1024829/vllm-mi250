# Nano single-token BF16 projections · 27 December 2026

**Rejected on MI210.** All-layer Q changed the English decision at 15.
Both English and code exceeded the chosen-score limit. The earlier
K and V failures stand. [Full diagnosis and rollback](#sixty-four-decisions-and-rollback).

[Issue #111](https://github.com/n1024829/vllm-mi250/issues/111) starts with
the unscaled Q, K and V matrices in the first recurrent layer. The
[short decode profile](https://github.com/n1024829/vllm-mi250/blob/27d3e5a7c82bc48e8276f0fe313b649370f644bc/docs/research/2026-12-27-nano-mi210.md)
attributes about 32% of fused GPU busy time to projections as a group.
Only part of that time belongs to these three matrices.

## Comparison

Check out the [measured revision](https://github.com/n1024829/vllm-mi250/tree/eabbbfa8c4afaccecab98768dd3e37c9862802aa) to reproduce this experiment.

A wave processing one output row can use more independent FP32 sums and
shorten the dependency chain. Compare this with the existing eight-row
kernel on identical BF16 inputs and the original checkpoint matrices
(3,072, 9,216 and 4,608 outputs, each with 3,072 inputs). Keep each weight
in place and retain the same rounding to BF16. The [earlier stacking
trial](2026-12-25-nano-decode-fusion-round-1.md) added 3.44 GiB of peak
memory and remains retired.

- **Reference.** Each output accumulates eight partial sums in 384 steps.
  Pair the low and high halves, then sum adjacent pairs twice.
- **Performance experiment.** Each output accumulates 256 partial sums in
  12 steps. Sum adjacent pairs eight times. Disable FP fusion in both
  kernels. The only invocation is through the opt-in diagnostic.
- **Scope.** Teacher-force the first eight continuation tokens from each
  locked English and code history. These are eight single-token inputs
  after the complete prompt. Both arms share the CPU prefill implementation.
  Keep all other computations on CPU, including the recurrent update.
  Compare identical normalized inputs, FP32 accumulators, BF16 projections,
  convolution history, recurrent memory, readout and residuals at every step.
  Record every exact mismatch, including signed zeros. Reject any non-finite
  value, prefill difference, missing projection or changed input.

## Reproduction and stop conditions

Use the pinned installed wheel, single-threaded AVX2 CPU, the verified
Nano snapshot, the 4K kit and the private checkpoint identity receipt.
Supply its independently recorded digest. Use fresh private outputs.

~~~sh
python -m scripts.nano_decode_gemv "$MODEL" "$KIT" "$IDENTITY" "$IDENTITY_SHA256" "$OUT/cpu.json"
~~~

The optional device check requires one MI210 under Slurm. Allow 15 minutes.
Use the same command with a fresh output and append `--mi210`. Compare
each device accumulator bit for bit with its own CPU tree before timing.
A difference between trees remains a reference discrepancy under
[ADR 0002](../decisions/0002-numerical-qualification.md). Investigate
unexplained drift before proceeding.

Use the first decode input per case for a Q-only warm-weight diagnostic. Run
ordered, parallel, parallel, ordered. Collect seven samples per arm of
32 launches including the BF16 conversion. Report median and range,
peak allocation and additional allocated bytes above the live inputs
and retained control. Rerun the ordered projection and require bitwise
rollback. No persistent weight copies or separate reduction workspace
are needed by the kernel. Omit the diagnostic for normal operation.

This first layer has no expert router. The experiment cannot establish
routing parity, first divergent greedy decision, full-model latency or
quality. Before claiming a gain, check routing and state across the model,
apply [#105](https://github.com/n1024829/vllm-mi250/issues/105) and repeat
the [#104 workload](https://github.com/n1024829/vllm-mi250/issues/104)
with this change alone, including dispatch verification, both launch
orders, memory and rollback. Serving defaults stay unchanged.

## First CPU replay and follow-up

Job 12531 ran revision `ec24c5a34e55f8ade5bc556873cbd4eacb2c4619`
with image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel SHA-256 `01110a3fc31f83eab4cae890aef6e8323c5076bb01be64af1ce00c6136ab2622`.
Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` supplied the
layer-zero weights and embeddings. The CPU comparison completed and showed
a **failure of exact reference agreement**. Both prefill traces matched.
The first FP32 and BF16 projection differences occurred at decode input 1
in both histories.

| Case | Changed BF16 Q / K / V elements | First changed memory step | Largest absolute memory gap | First changed residual step |
| --- | ---: | ---: | ---: | ---: |
| English | 2 / 7 / 5 | 5 | 0.00001238 | 7 |
| Code | 2 / 10 / 4 | 3 | 0.00012676 | None through 8 |

Thirty of 270,336 BF16 outputs changed. The largest FP32 accumulator
gap was 0.0000028611. To separate the causes, repeat each history three
times, injecting only the Q, K or V candidate rows into the ordered
control. For each changed element, also recompute the dot in FP64 with
the existing `precise_bf16` diagnostic and round through FP32 to BF16.
Keep the original reference result regardless of the FP64 comparison.

## Projection isolation

Job 12532 repeated the comparison at
`da7b693019ef69f5c4d0fabb705bde54a9a3a0f4` using the same checkpoint
and image. Wheel SHA-256 was
`675543d9ae2d6b4967893f42c8a89068cbf51a54ce663e3423e54853079bb09b`.
All per-step combined difference summaries reproduced exactly. The counts
below cover disputed BF16 elements across both histories. Each FP64
diagnostic dot uses the original BF16 operands and rounds through FP32.

| Only projection changed | Matches ordered | Matches parallel | Matches neither | First downstream differences |
| --- | ---: | ---: | ---: | --- |
| Query | 0 | 4 | 0 | No memory, readout or residual difference in either history |
| Key | 5 | 11 | 1 | Code memory at 3 and readout at 8. No residual difference |
| Value | 2 | 4 | 3 | Code memory at 7. English memory at 5, readout and residual at 7 |

Value alone reproduced the English residual mismatch counts of 79 and
85 elements at steps 7 and 8. Key alone changed 10,730 code memory
elements at step 3. Comparing only the last layer output would miss
that earlier divergence. Four key or value results matched neither
rounded FP64 dot. Leave both projections out of timing pending further
investigation.

**Decision for the first MI210 screen.** Check both FP32 trees and BF16
casts on all three projections. Time only the 3,072 × 3,072 query matrix.
Require every disputed query value to match the parallel result in the
FP64 diagnostic, and require unchanged isolated memory, readout and
residuals for every step in both cases. This screen was selected after
the CPU observations. It cannot certify query quality on held-out data or
waive any of the four query reference discrepancies. A full-model trial
must test the query change separately from key and value.

## Device screen and full-model failure · 28 December 2026

Use the [diagnostic revision](https://github.com/n1024829/vllm-mi250/tree/eabbbfa8c4afaccecab98768dd3e37c9862802aa)
for the commands above. On MI210, job 12533 reproduced both CPU reductions
and casts. The 30 BF16 disagreements in 270,336 outputs remain exact
failures. All four disputed query values matched the parallel result
after rounding the FP64 calculation through FP32. Both isolated query
histories retained every memory, readout and residual. Only Q advanced
to a diagnostic timing. Each entry gives the
median and range in microseconds across seven groups of 32 calls.
The two rows per prompt follow actual arm order, with the original
projection restored and checked after each set.

| Prompt | First arm | Ordered (µs) | Parallel (µs) |
| --- | --- | ---: | ---: |
| English | Ordered | 62.76 (60.89–64.16) | 59.25 (58.67–60.90) |
| English | Parallel | 61.61 (61.02–62.12) | 58.67 (57.70–65.03) |
| Code | Ordered | 61.54 (61.18–62.74) | 58.35 (57.99–59.69) |
| Code | Parallel | 63.44 (63.12–64.70) | 59.72 (57.95–66.00) |

Each arm added 18,432 bytes above its starting allocation and peaked
at 18,905,088 bytes. Multiplying the median differences by all 32 recurrent
layers gives just 0.09–0.12 ms per token if the whole saving is exposed.
This is a scale estimate for one component. The full model failed the
next check before any speed comparison.

### Where drift reaches the router

Job 12609 was interrupted before inference. In job 12622 a fresh eager
TP1 worker used the unchanged ordered prompt, 4,096 context, one slot,
512-row chunks, scalar indexing, no graph, prefix reuse or speculation.
After a cache reset repeat the sealed English request, substituting
only the single-token GDP Q projection after the first decision.
Observe the same 224 projection calls, 504 residual writes and 196
expert dispatches in each arm. Compare identical logical steps up to
the first different input token. The eight IDs and stop were identical.
The maximum absolute chosen-score difference was 0.057062 nat.

| First changed quantity at the first decode input | Checkpoint layer |
| --- | ---: |
| Rounded Q and convolution history | 7 |
| GDP output before the residual write | 16 |
| Residual after attention | 50 |
| Subsequent projection input, recurrent memory, router scores and gains | 52 |
| Ordered top-ten expert IDs | 61 |

The downstream comparison counts differences on evolving inputs.
Across seven decode inputs, 214 of 1,960 expert slots changed.
On each arm independently, the AVX2 CPU reproduced all 196 rankings
and dispatched gains given that arm's actual router logits. Rank sigmoid
scores plus the checkpoint bias with stable descending order and normalize
the ten unbiased scores. The smallest tenth-to-eleventh gap was
0.00003833 on the control and 0.00001477 on the trial.

Separately, recomputing ordered Q on the candidate's own operands gave
80 differing BF16 elements. Of those, FP64 rounded through FP32 agreed
with parallel on 50, ordered on 25 and neither on five. Better local
agreement on some rows cannot certify later recurrent or routing decisions.
The worker stopped on the failed downstream invariant. No code prompt
or full-model rollback ran in this attempt. Preserve the failed allocation
and exclude this path from held-out qualification under #105.

Both runs used the pinned checkpoint and image above. The following hashes identify the wheels.

- 12533 · `4bb6646ee9088db06f03bf8dcce150e01ebdaa9e665dee1be2d4fc87b6a398c9`
- 12622 · `26cbda2be36a262686a95e8cc0fb82bbb2cbeb166ce2e3170a04c5833fe23ef7`

### Sixty-four decisions and rollback

Job 12627 completed the diagnosis in 6 min 28 s on 28 December.
Use the same image, checkpoint, diagnostic revision, single MI210 and
settings as in 12622. The new wheel SHA-256 was
`e97fd4f31fae4646e440eac3df3e25cfe89255123406c7ac33e0fa5b11cc26f9`.
Peak PyTorch allocation including instrumentation was 58,152,810,496 bytes.

For each sealed prompt, generate up to 64 greedy decisions with the
ordered model, the Q change, then the restored model. Clear all 72
caches between arms. The full-model worker and raw logs are kept
outside Git. To reproduce the diagnostic, wrap `Bank.linear` only after
the first logits call, for keys ending in `.attention.wq` with output
shape 1 × 3,072. Feed the original input and checkpoint weight to both
`project_fp32` modes. On every BF16 disagreement, recompute both
FP32 trees for those weight rows with `reduce_cpu` and independently
sum the products in FP64. The device results matched each corresponding
CPU tree exactly. Both satisfied the conservative serial FP32 error
bound γ₃₀₇₂ times the sum of absolute products, with unit roundoff 2⁻²⁴.

Record the first decode residual difference at `wide_write`, the winning
logit margins before sampling, and actual IDs and gains passed to
`Bank.partial`. Independently verify every dispatch as in 12622.
Compare route rows only while the inputs are identical. When decision 15
differs, those rows include the decode input that produces decision 15.
Use only matching chosen tokens for score gaps. Steps and decisions are
one-based, checkpoint layers are zero-based.

| Observation | English | Code |
| --- | ---: | ---: |
| Common greedy decisions | 14/64 | 64/64 |
| First chosen-score gap above 0.10 nat | 11 | 31 |
| Maximum absolute gap on common tokens (nat) | 0.113133 | 0.117204 |
| First changed residual at decode input 1, layer | 50 | 25 |
| First changed ranking, input / layer | 1 / 61 | 1 / 32 |
| First changed membership, input / layer | 4 / 25 | 1 / 32 |
| Changed ordered top-ten rows | 193/392 | 1,275/1,764 |
| Changed ten-expert sets | 62/392 | 605/1,764 |
| Changed slots | 554/3,920 | 4,725/17,640 |

English changed its winning ID at decision 15. The ordered winning margin
was 0.094669 nat, above the 0.05 high-margin boundary in #105. The
new winner's margin was 0.021120 nat. At the first ranking change, two
experts swapped order without a membership change. The tenth-to-eleventh
gaps at the first **membership** change were 0.001126 and 0.001212
for English and 0.002020 and 0.003453 for code, in router score units.
Each of the two ordered and two candidate trajectories reached the
64-token length limit. The two restored runs matched their controls.

Across 2,016 query calls per candidate history, the local disputed
BF16 counts were 769 for English and 746 for code. Given the candidate's
own operands, rounded FP64 agreed with ordered / parallel / neither on
195 / 544 / 30 and 212 / 486 / 48 respectively. These counts cover the
entire free run, including English after divergence. They cannot be used
as measurements on a common history.

**Reject the parallel Q, K and V paths.** Both 64-decision rollback
runs reproduced their ordered controls including every chosen score,
stop and ID, and passed the sealed checks. Preserve the earlier failures.
The changed routing and chosen scores preclude qualification. No #105
held-out comparison or timed #104 run was performed. No end-to-end
speedup is claimed. The submitted change retains the report only. The
[experimental implementation and tests](https://github.com/n1024829/vllm-mi250/tree/eabbbfa8c4afaccecab98768dd3e37c9862802aa)
remain available at the measured revision.
