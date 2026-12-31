# Fold the ordered Nano router projection inside selection

30 December 2026 UTC · [Experiment #281](https://github.com/n1024829/vllm-mi250/issues/281)

**Retain the one-row experiment.** Median target-only decode reached
27.925–27.937 tokens/s on one MI210. Folding the projection partials
inside selection raised throughput by 4.24–4.59% on top of the
[streaming result](https://github.com/n1024829/vllm-mi250/pull/291).
No installed profile selects the experiment.

## Isolating the change

For a BF16 input of width 3,072 and 512 router outputs, compute ten
ordered FP32 partials per output in parallel. The first eight span 320
columns each and the last two span 256 each. Preserve the 16-column
addition order. Fold those ten values in order inside the existing
selector before applying the same bias, tie rules, sigmoid and
normalization. This removes the separate logits handoff in the candidate.
The baseline uses the original projection and selector.

The first check in 12889 stopped after four GPU tests passed. It rejected
fused operations even in the original selector's FP32 division sequence.
Keep that failure. Compare the original selector, refactored selector and
candidate on aligned and offset operands. All three have nine reciprocal,
nine division adjustment and nine final fixup operations, 18 scale
operations, 27 FMA and 18 FMAC instructions. The candidate adds 40 packed
FP32 additions. Check no contraction in the projection. Registers per
thread and shared bytes were 44/1,024 and 44/0 for the original pair,
42/1,024 and 64/0 for the candidate. All four reported zero spills.

Generate eight separate banks on device with seed 281. In each, draw
standard normal input and weights in FP32, divide weights by 64 and
round both to BF16. Multiply the FP32 bias draw by 0.05. Capture both
graphs, negate the first input in place and verify changed decisions,
then restore it. Warm eight replays. Use nine alternating event samples
of 32 replays per arm, dividing by 256 bank calls. Recheck all outputs,
operand hashes, addresses and the original pair after each order.

Job 12906 at [c7d8385](https://github.com/n1024829/vllm-mi250/commit/c7d8385) passed the repaired instruction check on one MI210. Keep 12889 as the failed first check. The component comparison verified ordered partials, logits, ten selected IDs and FP32 gains, dispatch, zero reported spills, changed graph inputs and rollback. Per-site microseconds give medians and ranges.

| Order | Original | Fold in selector | Saving per 28 |
| --- | --- | --- | --- |
| AB | 69.443 (69.398–70.897) | 16.694 (16.664–17.871) | 1.477 ms |
| BA | 69.535 (69.475–70.928) | 16.693 (16.663–17.394) | 1.480 ms |

The peak increment grew from 11,264 to 29,696 bytes. Both comparisons
saved more than 0.5 ms per 28 sites with disjoint ranges and less than
64 KiB extra. A fully exposed saving of 1.48 ms from a 37.3 ms step
would imply roughly 4.1% higher throughput.

## Short target-only graph

MI210 job 12943 used fresh G1 H1 H2 G2 workers. Both arms include
[the installed graph](https://github.com/n1024829/vllm-mi250/pull/268),
[ordered signed projections](https://github.com/n1024829/vllm-mi250/pull/286),
[residual write and read](https://github.com/n1024829/vllm-mi250/pull/283)
and 128-wide ordered expert loads. Only H selects the new pair.
The private worker extracted the original routing call from the model
and bound the experiment only on the active one-row graph. Verify all 28
weight and bias pairs in layer order on warm-up and capture. Check
the selected IDs and FP32 gains alongside residual and expert words
for two matching 139-step histories. Check the original route, state,
attention, scored decisions, stops, graph replays and five controls
before and after each arm. The final G2 worker restores the control.

Use TP1, a 4,096-token limit, a budget of 512, scalar indexing, cached
FP32 vocabulary head, no prefix reuse or MTP. Feed six English or seven
code tokens. Exclude one scored warm-up then time three unscored
64-output requests. Decode divides 63 by the first-to-last interval.
Times and rates give medians with ranges. Memory columns give maxima.

| Input | Arm | Decode tokens/s | TTFT s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | --- |
| english | G1 | 26.790 (26.786–26.791) | 0.208 (0.208–0.208) | 2.560 (2.560–2.560) | 57668.050 | 57816.000 |
| english | H1 | 27.927 (27.921–27.932) | 0.199 (0.199–0.199) | 2.455 (2.455–2.455) | 57668.050 | 57816.000 |
| english | H2 | 27.937 (27.934–27.943) | 0.199 (0.199–0.199) | 2.454 (2.454–2.455) | 57668.050 | 57816.000 |
| english | G2 | 26.711 (26.710–26.716) | 0.209 (0.209–0.209) | 2.568 (2.567–2.568) | 57668.050 | 57816.000 |
| code | G1 | 26.784 (26.779–26.786) | 0.241 (0.241–0.241) | 2.594 (2.593–2.594) | 57668.056 | 57816.000 |
| code | H1 | 27.928 (27.922–27.933) | 0.231 (0.231–0.231) | 2.487 (2.486–2.487) | 57668.056 | 57816.000 |
| code | H2 | 27.925 (27.922–27.926) | 0.231 (0.231–0.231) | 2.487 (2.487–2.487) | 57668.056 | 57816.000 |
| code | G2 | 26.705 (26.704–26.708) | 0.242 (0.242–0.243) | 2.602 (2.601–2.602) | 57668.056 | 57816.000 |

Every H minimum exceeded its paired G maximum. Median TTFT fell
4.41–4.86%. Peak and reservation were unchanged. This is diagnostic
evidence for one short request. It does not qualify four requests,
MTP, a serving default or the 50 tokens/s milestone.

Both jobs completed with exit 0:0. Image SHA256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Component wheel SHA256 `0447263dab8d88e8ab609b3e96b80de5ad5c4e7049f86735c51fdb0ba8843143`.
Full integration `7eb80b69fb6d8d3aebf5b0eab5eebd60edbc33e7`,
wheel SHA256 `f06c00ffe5437070f01e2a77df2277efe78d75746c379c0c44369dbcfff927a0`, checkpoint
`734979ee6f2e51b194a223139ce58b00f7a6dde2`.
The [study kernel](../../scripts/nano_router_fold.py) and shared
selector match the tested versions. Three targeted runtime CPU tests
also passed after applying the change to main 04df300.
