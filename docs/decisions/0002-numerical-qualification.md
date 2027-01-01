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

### Nano multi-GPU qualification

For [milestone 11](../../ROADMAP.md#mistral-5-nano-multi-gpu-performance), compare each tested layout with the TP1 control on identical histories. Apply partition checks within each sharded replica and verify request isolation across replicas. Verify rank coverage, local state slices, global logits and tie handling, routes, gains, greedy IDs and stops. Check sampling against the complete distribution. Locate the first divergence on identical layer inputs. Exercise the first decode after prefill, every supported MTP commit length, cancellation, slot reuse, rank failure, restart and rollback.

Prove simultaneous residency, physical rank placement, execution of every required collective and graph replay with changing inputs. Sequential rank replay and two-MI210 tests qualify only what ran. For full-node claims report the slowest rank, maximum per-rank memory and exposed communication time. Overlapping waits must not be added across ranks.

Keep MTP and prefix reuse off for the required measurements. Use fresh workers in both launch orders in each of two clean passes. Report medians and ranges separately by fixture or workload, order and pass. Apply each threshold to the unrounded candidate median in every case. Use the same candidate configuration for every fixture, order and pass of a given target. Different targets may use different layouts.

- **Single module ([#510](https://github.com/n1024829/vllm-mi250/issues/510)).** For both [#104](https://github.com/n1024829/vllm-mi250/issues/104) prompts, take three uninstrumented trials per arm. Divide tokens delivered after the first by the first-to-last delivery interval. Predeclare the noise band from repeated controls. Require the same MI250 TP2 profile to beat the fastest qualified MI210 TP1 graph beyond that band on the same build and checkpoint. Report paired ratios and separate same-module MI250 TP1 measurements. Report TP2 prefill and time to first token (TTFT) on both 4K fixtures as diagnostics.
- **Interactive decode ([#500](https://github.com/n1024829/vllm-mi250/issues/500)).** After #510 passes, use the same decode clock and both short prompts with one request on one qualified replica, including TP1. Require ≥100 delivered tokens/s on each prompt. Compare qualified widths against the fastest matched TP1 control.
- **Concurrent decode ([#501](https://github.com/n1024829/vllm-mi250/issues/501)).** Validate concurrency, isolation and recovery at each layout’s actual load under [#494](https://github.com/n1024829/vllm-mi250/issues/494). Fix arrivals, prompt mix and budgets across layouts. Sum tokens delivered after each client’s first token and divide by the interval from the earliest first token to the latest finish on one clock. Require eight valid completions and ≥400 delivered tokens/s in aggregate. Never add isolated worker rates. Report the per-user rate distribution, stalls, latency, worst TTFT and full elapsed throughput. Measure eight-request 4K prefill and individual TTFTs separately without a per-user prefill threshold.
- **Single-request 4K prefill ([#535](https://github.com/n1024829/vllm-mi250/issues/535)).** Adapt the [pinned protocol](../research/2026-12-31-nano-prefill-benchmark.md) to one replica on the node. Keep the fixture IDs, output budgets and host clock. Declare any other experimental variable separately. In each pass run control, candidate, candidate, control (A1, B1, B2, A2) with three uninstrumented, capture-free trials per arm and fixture. Divide actual prompt tokens by host seconds from immediately before `engine.add_request` through the first `engine.step()` returning a token. Require ≥1,500 prompt tokens/s independently on `boundary-4088` and `natural-3968`. Report TTFT and decode separately.
- **Official MTP.** Compare each supported mode with its matched target and exclude discarded lookahead. Stretch results cannot replace target-only evidence. Reuse [#472](https://github.com/n1024829/vllm-mi250/issues/472) and [#484](https://github.com/n1024829/vllm-mi250/issues/484) before advertising an endpoint.

**Resource efficiency.** For every comparison record the TP width, replica grouping, occupied and unused GCD counts and peak memory on each GCD. Divide the measured workload rate by occupied GCDs only, using delivered tokens/s for decode and prompt tokens/s for prefill. For each measured TP doubling at matched load, report the wider rate divided by the narrower rate and record any change in replica count. Use same-module TP1 for MI250 TP2 scaling. Keep the cross-device ratio separate. These diagnostics add no pass threshold or obligation to test a wider layout.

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
