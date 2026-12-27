# Nano single-token BF16 projections · 27 December 2026

[Issue #111](https://github.com/n1024829/vllm-mi250/issues/111) starts with
the unscaled Q, K and V matrices in the first recurrent layer. The
[short decode profile](https://github.com/n1024829/vllm-mi250/blob/27d3e5a7c82bc48e8276f0fe313b649370f644bc/docs/research/2026-12-27-nano-mi210.md)
attributes about 32% of fused GPU busy time to projections as a group.
Only part of that time belongs to these three matrices.

## Comparison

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
