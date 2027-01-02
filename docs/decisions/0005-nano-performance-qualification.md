# ADR 0005 · Qualify Nano matrix reductions by model quality

**Proposed · 2 January 2027 · Nano on one MI210**

Should a change in summation order be eligible for production review when the model preserves answer quality but generates different text? We propose a narrow route for BF16 matrix instructions with FP32 accumulation in single-request 4K prefill. Keep the ordered implementation as the default, independent control and rollback.

**Approval boundary.** This proposal authorises no new numerical tolerance. Before using it, approve a separate, executable protocol and its scope in a follow-up PR. Record acceptance here and update the affected milestone criteria and tests together. Until then [ADR 0002](0002-numerical-qualification.md) and the [registered Nano evaluation](../research/2026-12-28-nano-quality.md) apply unchanged. [ADR 0003](0003-nano-format-quality.md) remains research only. No prior run can be rescored.

## Why consider another route?

On one [512-row key projection](../research/2026-12-28-nano-prefill-mfma.md), matrix instructions took 0.628–0.629 ms against 12.382–12.528 ms for ordered arithmetic. With 17 input tokens, the fourth decision flipped and expert membership changed on 196 of 476 routed rows. A [conservative repair](../research/2026-12-31-nano-key-repair.md) recomputed about 90% of words and increased time to first token by 60–61%. Neither the fast substitution nor that correction qualifies.

The [4K diagnostic](../research/2026-12-31-nano-conv-profile.md) took 12.400 s for 4,088 inputs. Reaching 500 prompt tokens/s requires saving 4.224 s. Experts accounted for 3.752 s of traced time and linear projections for 4.888 s. Test a measured projection family under [#97](https://github.com/n1024829/vllm-mi250/issues/97) alongside the installed prefill work. Do not extrapolate one matrix result to a request.

## What could differ?

Only a named reduction tree on declared shapes may change. Preserve [publisher weights, codes, scales and casts](0001-preserve-publisher-precision.md), including MX operand preparation, activation semantics, FP32 accumulation, cache formats and the official decoder. Exclude new quantisation, approximate indexing, lower-precision state and changes to proposals. Mini, Flash, concurrent requests and multi-GPU profiles need their own evidence.

- **Same inputs and scores.** Require exact masks, indices, routing choices, ordering, ties and gains for identical selection inputs. Verify actual dispatch and combination independently. Check page ownership, committed prefixes, cancellation, refill, invalidation and rollback. Stop on nonfinite output, stale state or a broken invariant.
- **Changed scores.** Compare identical operands at the first differing operation. Bound rounding error independently and locate the first downstream divergence. Record router margins, permutations versus membership changes and recurrent drift through chunk boundaries and the first decode. Only explained near-ties within predeclared limits may pass. Reject high-margin errors, unexplained changes or excess cumulative drift.
- **Fixed target.** A changed target may produce different free-running text under the proposed protocol. Greedy speculative decoding must still reproduce its own target-only IDs and stops. Verify sampling probabilities, rejection, correction and state restoration against that same target.

## What must a protocol prove?

1. **Freeze before evaluation.** Register the revision, exact operations, eligible shapes, strongest matched control, inference settings, independent prompt draws, metrics, thresholds and stop rules. Use calibration data for repeated controls and injected failures. Confirm that exposed prompts actually enter the changed path. Report fallback separately. Exclude previously inspected holdouts.
2. **Compare identical prefixes.** Retain [#105](https://github.com/n1024829/vllm-mi250/issues/105) distribution, perplexity, top-k, score-tail and high-margin limits. Predeclare numerical bounds for near-tie route changes and recurrent drift. The protocol must identify every exact cross-target requirement replaced by a bounded test. An unspecified bound blocks qualification.
3. **Grade independent answers.** Pair prose, code, reasoning and retrieval by prompt. Grade correctness, completion, stops and tool behaviour where supported, using blinded review where needed. Report common failures and coverage. Include both 4K benchmark shapes and representative natural answers within the claimed limit. Use the independent prompt as the sampling unit. Precompute sample size and multiplicity adjustment. Require the simultaneous one-sided 95% lower bound on candidate minus control success to exceed −1 percentage point in every claimed slice, or a stricter existing limit. The earlier 88-prompt slices alone do not demonstrate this. Do not enlarge a draw after inspecting it.
4. **Qualify the combination.** After quality passes, apply [the timing and rollback rules](0002-numerical-qualification.md#when-to-time-a-candidate) to the installed combination. Require the relevant serving, capacity, recovery and milestone checks, two clean passes in both orders, an improvement beyond control noise and a fresh ordered rollback. A failure or inconclusive result leaves the control in place. Any promotion or default change still needs explicit review.

## Decision after review

If this route is declined, retain exact qualification and continue lossless layout, scheduling and fusion work. If supported, the first deliverable is the reviewed protocol with positive and deliberately failing controls. A candidate experiment follows separately. Neither decision changes the runtime lock or grants hardware access.
