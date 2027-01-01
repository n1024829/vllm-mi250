# ADR 0002 · Qualify reference and performance arithmetic separately

**Accepted · 27 December 2026**

Applies to opt-in arithmetic experiments for Mistral 5 Nano, Mistral 5 Flash and Inkling 2 Mini. [ADR 0001](0001-preserve-publisher-precision.md) still governs checkpoint precision. These are test requirements. This decision adds no runtime switch and changes no serving default.

## Why

Nano's [ordered projections](../../src/vllm_cdna2/models/mistral5_nano/ordered_mv.py) reproduce a particular summation order. Matrix instructions and parallel reductions can change rounding with the same operands and FP32 accumulation. The [grouped BF16 expert screen](../research/2026-12-25-nano-mxfp4.md) found differences but did not establish their effect on answers or throughput. Conversely, [Mini reader drift](../research/2026-12-22-mini-untuned-resolution.md) propagated through convolution history. A small local error alone cannot establish model quality.

## Decision

Declare the comparison before running it. Keep the strict path available as the control and fallback.

| Mode | Comparison | Pass condition |
|---|---|---|
| Reference (default) | Existing model fixtures, ordered arithmetic where specified | All existing limits, including exact IDs, stops, routes and state where required. Keep failures in the record. |
| Performance (opt-in) | Same checkpoint and workload, one named arithmetic change | Preserve the invariants below and pass a predeclared model-quality evaluation. Allow different reduction trees with FP32 accumulation. Report intermediate drift and greedy disagreements. |

Use the reference rules for existing qualifications and experiments that promise equivalence. Never relabel a failed reference run. A separately declared performance comparison can reuse its evidence with the original verdict intact.

### Separate Nano research comparison

Use [ADR 0003](0003-nano-format-quality.md) for a prospective comparison against emulated Blackwell formats when an experiment changes a specified cast or permits bounded output divergence. Keep this record’s Reference and Performance verdicts, including the [registered Nano checks](../research/2026-12-28-nano-quality.md), unchanged. A new comparison needs its own controls and fresh inputs. It cannot replace a failed gate, qualify a deployment or change Flash or Mini tolerances.

### Invariants in both modes

- Preserve publisher codes, scales, decoded weights, specified casts, activation semantics and routing rules. Keep FP32 accumulation for these trials. Changing weight or cache precision needs separate justification.
- For identical router scores, require identical selection, tie handling and order. Verify dispatch and combination against the selected routes. For changed scores, record the first divergent layer, expert boundary margin and downstream effect. Only investigated near-ties within the declared bounds may pass.
- Stop on unexpected nonfinite values, invalid indices, incorrect masks, lost updates, stale graph replay or cross-request leakage. Verify cache ownership, cancellation, refill and rollback against the same execution mode. Check recurrent drift across chunks, turns and the first decode step.
- Use only the [official decoder](../../ROADMAP.md#roadmap). Keep the target verifier, acceptance and rejection rules and committed state correct. With a fixed target, compare greedy speculative output and stops with target-only execution. For sampling, verify distribution and rejection recovery against that target using the actual proposal probabilities. Never use draft acceptance alone as evidence of quality.

### When to time a candidate

1. Pin the build, inputs and reference. Verify dispatch, shapes, finite outputs and applicable invariants. For a changed reduction, compare identical operands with the reference and locate the first difference. Stop on an unexplained discrepancy or a failed invariant.
2. **Diagnostic only.** After those checks, a bounded performance screen may precede full quality evaluation. Record failed exact comparisons, errors, workload and timing together. Use this to decide whether to continue. No serving, promotion or end-to-end speedup claim follows from a screen.
3. **Qualification.** Pass the declared mode's checks before collecting claimable timings. Run two clean passes and uninstrumented comparisons in both launch orders. Report medians and ranges for prefill, time to first token, steady decode, memory and relevant concurrency. Compare against the best qualified control on the same workload. Verify rollback by disabling the candidate, rebuilding affected caches and graphs and rerunning the reference. Keep the reference if gains fall within noise or quality is inconclusive.

### Inkling 2 Mini image input

Qualify each [image workload](../../ROADMAP.md#inkling-2-mini-image-input) against an image-conditioned control. Use text-only runs to check regressions and rollback. A successful text run cannot establish that the model used the image.

1. **Check the inputs.** Pin the image bytes, question, expected answers and grading rules. Verify padding, patch order, placeholder positions and token counts exactly. Compare the encoder and projected embeddings with an independent reference under bounds declared before testing. Record which non-causal attention implementation ran.
2. **Check the answers.** Hold the question fixed and swap images whose correct answers differ. Grade both outputs. For multiple images, reverse their order and check an order-sensitive answer. For long histories, vary image position and test a warm follow-up. Repeat with interleaved requests and after cancellation to detect stale image or cache state.
3. **Check the serving mode.** Compare official DSpark with the same image-enabled target without speculation. Apply the greedy and sampling checks above, including the first token after image prefill. Reject malformed and over-budget requests cleanly. Confirm the next valid request succeeds.
4. **Record capacity and rollback.** Count visual tokens in the context budget and include encoder workspace in peak memory. Separate preprocessing and encoding from decoder prefill and decode. Restore the original zero-image profile, verify image rejection and repeat the existing text checks.

## Performance quality evaluation

Before testing a finalist, pin representative held-out inputs, workload slices, sample counts, near-tie margins, acceptable regressions and uncertainty estimates for that model. Calibrate against control variation on separate data. Publish the limits before examining candidate results. Missing limits or insufficient coverage leave the result diagnostic.

- Teacher-force the same prefixes over thousands of token positions. Compare full next-token distributions using KL divergence from reference to candidate, top-k overlap, chosen-token log-probability error including tails, and paired perplexity change. Report high-margin top-1 flips separately from near-ties. Investigate outliers even if averages pass.
- Record free-running disagreements at the first different token and compare natural stops and answer quality on prose, code, reasoning and long-context retrieval. Grade paired answers blind where automatic checks are inadequate. Report results by workload and context length with uncertainty across independent prompts. Require each declared limit to pass.
- Retain Nano's 0.10 nat chosen-token check and Mini's strict teacher gap below 0.02 nat for reference runs. Report both models against their own bounds in performance diagnostics. A new quality comparison cannot waive a stricter deployment or integration requirement.

Reuse the [existing model work](../../ROADMAP.md#numerical-qualification) and dated evidence. Qualify each claimed workload separately. Changing a default still requires review and an explicit decision.

## Production chat API

A model can pass numerical checks and still return an empty answer or an unusable tool call. [Mini's earlier failures](../research/2026-12-17-readiness.md) illustrate both risks. Apply these checks alongside the arithmetic rules to each [production profile](../../ROADMAP.md#tool-calls-and-reasoning-effort).

**Define the contract first.** Pin the installed build, checkpoint, tokenizer, template, parsers, sampling, seed, input fixtures, budgets and expected outcomes. List each publisher-supported mode and its endpoint mapping, including defaults and aliases. Document unsupported combinations with evidence and test their rejection. Silent fallback, broken advertised behaviour or missing coverage blocks the affected claim. Keep the original verdict when a different budget or effort succeeds.

**P0 · Full 4K checks.** Exercise streamed and complete responses through the same OpenAI-compatible endpoint used for deployment.

- Check ordinary answers with no tools and with tool choice disabled. Test automatic selection with prompts that do and do not need a tool. Test required and named choices. Include a distractor so forced selection is observable. Reassemble deltas by call index. Validate names, IDs, JSON arguments against the schema and expected values, and finish reasons. Return a synthetic result tied to the call ID and verify the final answer uses it. Never execute a generated call.
- Check every supported reasoning effort, the omitted default and invalid values. Verify the effective setting in the rendered input or runtime. Check that reasoning stays separate from visible text and tool arguments. Distinguish an expected length stop under a deliberately tight budget from a missing answer on a normal case.
- Reject malformed or over-limit inputs. Cancel mid-stream, reuse the slot and check the next valid request. Interleave different tools and efforts where concurrency is supported. Change one setting at a time on a warm prefix and compare with a cold control. Fail on stale arguments, leaked state or ignored settings.

**Profile regressions.** Repeat a streamed call and simulated follow-up, a complete no-call control, an effort change, warm-prefix isolation and cancellation recovery at each claimed length and concurrency. Include framing and replies in the context budget. Run target-only and supported official DSpark or MTP paths. Verify dispatch and apply the [greedy and sampling rules](#invariants-in-both-modes), including rejection recovery. Compare the same cases across runtime upgrades and rollback. CPU parser tests alone cannot qualify serving.

**P1 · Broader workloads.** Measure selection among larger tool sets, long multi-turn tasks and parallel calls where supported. Verify distinct IDs, argument assembly and result association for parallel calls. Any advertised capability must pass its contract before release.

**Report by effort and profile.** On matched held-out tasks report sample counts, answer accuracy, tool selection and argument accuracy, reasoning and visible token counts, budget exhaustion rate, time to first visible answer and total latency. Count invalid and truncated outcomes. Separate tool-only turns from missing answers and mark unavailable measurements explicitly. Keep raw reasoning private. Assess quality against predeclared limits across prompts. Higher effort need not improve every answer. Keep these latencies separate from benchmark time to first token. Record tested settings, failures, limits and verified rollback.
