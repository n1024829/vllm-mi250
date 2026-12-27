# Nano CPU experiments · 20 December 2026

Keep the M2.8 combined 4K qualification build frozen. Each [historical roadmap item](2026-12-27-roadmap-archive.md#nano-cpu-workstreams) can proceed independently on CPU. The proposed experiments have no device results. Leave production on Mini.

## Depth-one speculative decoding

The [CPU draft study](2026-12-19-mistral-5.md) exercised forced recovery at depths one through three. The [eager 4K run](2026-12-20-nano-4k-mi210.md) skipped multi-token prediction (MTP). For M2.2 start with one proposed token and use the existing [greedy replay](../../src/vllm_cdna2/models/mistral5/mistral5_spec.py) and [rollback verifier](../../src/vllm_cdna2/models/mistral5_nano/rollback.py).

The historical `nano/mtp_opportunities.py` at tag `pre-migration-2026-12-19` checks draft state against short teacher-forced histories. Reuse its alignment check. The target state at position *j* and token at *j + 1* predict token *j + 2*. Count only rounds the greedy verifier actually visits, since an accepted proposal changes the next starting position.

1. Regenerate the five 64-decision [CPU histories](../../src/vllm_cdna2/models/mistral5_nano/reference_4k.py) with the locked weights. Retain one final hidden row per input privately. Pair each row with the next token and recheck the full vocabulary argmax, exact IDs, stops and the existing 0.10 nat score bound. Reject shifted or truncated traces. Keep both sealed references intact.
2. Replay the native draft against those histories. Report proposed and accepted counts, corrections, bonuses and emitted tokens per verification round for each prompt. Exclude any final target-only token from the proposal count. Replay must reconstruct the entire greedy continuation. Keep forced outcomes separate from observed matches.
3. Exercise acceptance and rejection followed by another request step. Compare convolution, FP32 recurrent state, sparse KV, index keys, scales, routes and residuals with serial execution. Check the draft cache against a rebuild from committed target rows. Poison rejected suffixes and test cancellation, slot reuse and a short peer before trusting rollback.
4. Estimate the break-even cost. With one proposal and acceptance fraction *a*, a full round emits 1 + *a* tokens on average. Drafting, verification and recovery together must take less than (1 + *a*) times the target-only step time on matched work. Report the threshold for each prompt. CPU replay cannot establish device speed or native scheduler rollback.

Keep graph replay and optimised prefill disabled for the initial MTP comparison. Require a real acceptance, a rejection with a correct continuation and two clean device passes before timing. Compare depth one against its matched eager control and separately against the fastest qualified target-only configuration before pursuing deeper proposals.

## Kernel experiments

| ID | First change | CPU rejection tests |
|---|---|---|
| M2.9 | Reuse one wave per head for decay, three sequential updates and readout. Keep the existing normalisation and cache commit path. | Compare every FP32 state word and BF16 output over consecutive steps, resets and both slots. Check for spills and low wave count. |
| M2.10 | Fuse masking, maximum, exponential, ordered sum and scaling. Reuse the existing exponential coefficients and notices. | Check live lengths 1, 7, 8, 9, 255, 256, 257 and 2,048, padded rows, extreme scores and mixed lengths. Compare probabilities and the final attention output. |
| M2.11 | Fuse convolution and SiLU first. Test gate and RMS normalisation after recurrence as a separate change. | Compare all three retained history rows, BF16 activation, gate and normalised output across a single step, a 512-row chunk and a 504-row tail. Preserve the order of additions and casts. |
| M2.12 | Vary output tiles for single-token expert projection. Separately group prefill rows by expert and restore their original positions before combining results. | Compare packed decoding, scale boundaries, four ordered partial sums, routes, gains and output on repeated, skewed and disjoint routes. Count weight reads and grouping costs separately. |

Use common kernels where possible. Document a measured gap before adding a Nano-specific kernel. Keep each candidate off by default with an independent switch, a dispatch counter and a tested fallback to the unchanged path. Compile offline for gfx90a and record register use, scratch, launch counts and estimated traffic. Check rounding against the CPU oracle where interpreter BF16 stores truncate.

Before requesting GPU time, record remaining uncertainties, estimated minutes, pass criteria and rollback for each candidate. Require parity before timing, then compare fresh off → on and on → off launches with matched inputs. Report medians and ranges separately. Disable the switch, restart with clean caches and verify known outputs on rollback.
