# ADR 0003 · Compare Nano against emulated Blackwell formats

**31 December 2026 · Research decision for Mistral 5 Nano only**

## Decision

Use a separate, opt-in offline comparison to learn whether a CDNA2 implementation preserves answer quality relative to the publisher’s numerical formats. Call the result **Nano format comparison** and name the workload. Only a matched run on the specified Blackwell hardware can support a claim about measured Blackwell behaviour.

[Publisher precision](0001-preserve-publisher-precision.md) and [Reference and Performance](0002-numerical-qualification.md) continue to govern existing paths. This decision adds no runtime option. It leaves the [Nano v1 and v2 checks](../research/2026-12-28-nano-quality.md), Flash, Mini and every production gate unchanged. Until [#401](https://github.com/n1024829/vllm-mi250/issues/401) validates the controls, results remain diagnostic.

## What to compare

Pin the checkpoint, tokenizer, publisher fork, vLLM revision, selected kernel, graph, cache recipe and hardware. Derive a per-site cast map from the pinned implementation. Record unknowns, including fused rounding and reduction order. Do not infer a kernel from the GPU name.

| Arm | Purpose |
|---|---|
| Publisher-format control | Preserve supplied weights and scales. Use MXFP4 expert weights and emulate the specified MXFP8 inputs at both routed projections and eligible dense sites. Preserve BF16-only sites and the declared cache casts. Document FP32 accumulation and the reduction tree. |
| Higher-precision diagnostic | Keep the same weights and inputs. Remove only the specified activation rounding at one site. This measures sensitivity and carries no presumption of better answers. |
| Candidate | Change one named operation relative to the control. Pin any multi-site policy after calibration and evaluate the combination separately. |

The [CPU implementation](../../src/vllm_cdna2/models/mistral5/mistral5_cpu.py) rounds groups of 32 to E4M3 using power-of-two scales. The [device code](../../src/vllm_cdna2/models/mistral5/mistral5_ops.py) can store those rounded values in BF16. Inspect the [launches](../../src/vllm_cdna2/models/mistral5/mistral5_launch.py) and [Nano dispatch](../../src/vllm_cdna2/models/mistral5_nano/weights.py) to prove which sites execute. BF16 storage alone does not establish operand precision.

Verify both implementations against independently computed vectors for signed zeros, scale boundaries, ties to even, subnormals, saturation and extreme values. Replay the same operands through several plausible FP32 reduction trees on calibration data. Use this to locate sensitive sites. Never choose the most permissive control after seeing the candidate. If the backend recipe or relevant cache path is unresolved, narrow the claim to the verified operations.

## Scope of exceptions

- Allow isolated activation experiments at eligible dense inputs, expert W1 or W2. Keep the clamped activation in place. For INT8 expert dots, check exact decoding of the MXFP4 significands, signed integer range and INT32 partial sums. Rescale each group in FP32 before combining groups. Preserve all publisher weight codes and scales.
- The sole weight exception is a temporary per-output INT8 view of the final target vocabulary matrix for [#407](https://github.com/n1024829/vllm-mi250/issues/407). Keep the source BF16 tensor unchanged, including any embedding aliases. Leave the MTP head untouched. Measure the current head cost and memory first. Compare against the cached and uncached paths. Count scales, outliers, conversion and every live copy. Discard the view on rollback. No checkpoint export, general loader change or persistent cache.
- Treat approximate index shortlisting, reduced recurrent storage and compressed activation transfers as independent experiments. Preserve masks, final attention arithmetic, cache ownership and rank order. Keep FP32 state updates and collective reductions. Never reuse state across formats. Other weight changes, KV recoding and changes to the official decoder require separate decisions.

## What can pass

1. **Register first.** Use separate calibration data and unseen paired prompts per candidate. Freeze the changes, controls, exposure counts, route margins, slice definitions, error limits, grading rules, confidence procedure and stopping rules before evaluation. Exclude earlier draws. Count a prompt toward a new shape only if it exercised that shape. Verify controls with deliberate faults and a clean rollback.
2. **Protect correctness.** For identical router inputs and scores require the original selection, tie breaks and gains. Check actual dispatch and combination independently. For changed scores, separate order changes from membership changes. Require the first divergence to be explained, record the tenth-to-eleventh margin and enforce preregistered near-tie and cumulative drift bounds. Fail on unexplained changes, high-margin routing errors, invalid masks, nonfinite results, lost state, leakage or broken rollback.
3. **Compare identical prefixes.** Retain the [#105](https://github.com/n1024829/vllm-mi250/issues/105) distribution limits, including per-prompt mean KL at most 0.0001 nat, worst position at most 0.001 nat, absolute relative perplexity change at most 0.5% and no top-1 flip at a reference margin of 0.05 nat or more. Keep the score, overlap and tail checks. Report reference-to-candidate KL, first divergence, recurrent drift across chunks and outcomes by workload. A small average cannot hide a failed slice.
4. **Grade independent generations.** The research comparison may admit different tokens within the registered bounds. Record the first difference, natural stops, raw and visible answers and common failures. Use paired automatic grading or blinded paired assessment on prose, code, reasoning and retrieval. Check distractors and insertion depths per length. Preserve [#389](https://github.com/n1024829/vllm-mi250/issues/389) prerequisites. Reject malformed or invalid stops. Never infer equal quality from equal failures.
5. **Bound uncertainty.** For a one-percentage-point non-inferiority claim, require the simultaneous one-sided 95% lower confidence bound for candidate minus control success to exceed −1 percentage point in every claimed slice. Use the independent prompt as the sampling unit, account for pairing and multiplicity, and size the study prospectively. Use stricter workload limits where applicable. A small sample, inadequate exposure or an interval spanning the limit is inconclusive. Never extend a draw after inspecting results to force a pass.

## Exact sparse selection and research controls

[Query preparation](https://github.com/n1024829/vllm-mi250/issues/469) and [tiled selection](https://github.com/n1024829/vllm-mi250/issues/470) can be tested under ADR 0002 without a precision exception. Reuse the original query codes and scales. Preserve multiplication order, the direct path through 2,048 positions, causal masks, padding and chronological priority for tied scores. For an exact claim compare scores and ordered indices against exhaustive scalar selection across page and tile boundaries. Check the first decode state and retain [the previous failure](https://github.com/n1024829/vllm-mi250/pull/65).

For [shortlisting](https://github.com/n1024829/vllm-mi250/issues/408), fix preparation and merge across arms. Measure missed keys and attention mass before interpreting downstream answers. Exact rescoring cannot recover an omitted key. Neither speculative throughput nor an external reasoning score changes this research verdict.

## Timing and rollback

Use the [ADR 0002 timing procedure](0002-numerical-qualification.md#when-to-time-a-candidate). Measure against the strongest eligible matched graph with speculation off. Record preparation, prefill, time to first token, steady decode, total elapsed, peak memory and capacity separately. Require two clean passes in both orders for a research result. Remove the override, rebuild graph and cache state from the original inputs, then repeat the control.

Report each verdict separately. Deployment still requires the applicable production checks and explicit review. Verify official MTP separately against its fixed target. The [review of earlier experiments](../research/2026-12-31-nano-precision-review.md) records what to reuse and which failures must remain visible.
