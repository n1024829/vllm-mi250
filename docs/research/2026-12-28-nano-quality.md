# Nano arithmetic evaluation v1 · 28 December 2026

This is a prospective, offline gate for #105 under [ADR 0002](../decisions/0002-numerical-qualification.md).
It does not change the strict path or serving. A pass assesses one fixed
candidate and workload. Keep performance diagnostic until all independent
implementation, quality and rollback requirements also pass.

## Evidence and failure boundaries

[PR #42](https://github.com/n1024829/vllm-mi250/pull/42) was never merged.
Its tiled FP64 head calculation is already in [history_audit](../../src/vllm_cdna2/models/mistral5_nano/history_audit.py).
Use that code on BF16 hidden rows, retaining the first ID on ties.
[12217](2026-12-25-nano-timings.md) matched 320/320 decisions within
0.000282 nat given GPU hidden states. It cannot certify the preceding
layers. Independent CPU regeneration in 12209 first disagreed at English
62, French 34 and JSON 47. Those failures stand. The historical minimum
winning margins in those three histories were 0.024743–0.031868 nat.
Keep all five sealed histories out of the statistical comparison.

The [decay table repair](2026-12-20-nano-4k-mi210.md) localized 34,962
finite differences to scalar softplus tails. Before attributing a new
failure to reduction order, preserve the BF16 input word and head, compare
the table entry on identical inputs, then convolution, beta, FP32 state,
readout, residual and next-layer input. Check prefill chunk ends and the
first decode input separately. Recompute disputed projections in FP64 on
identical BF16 operands and round through FP32. Keep exact failures even
if the alternate tree is closer. Stop on any unexplained drift.

For every examined router row check the stable descending top ten of the
actual sigmoid scores plus bias with `route_check`. Normalize unbiased
scores in the original order. Compare expert IDs, actual dispatch, gains
and combined output. Record the first divergent layer, both tenth to
eleventh gaps and downstream decisions. Version 1 accepts **zero** route
changes, even on tied scores. Require correct masks, finite values,
no stale state, and matching rollback after disabling the switch and
rebuilding graphs and caches. Keep speculation off. The fixed target's
official MTP checks remain separate.

## Frozen comparison

Use checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and the locked
Tekken tokenizer. [Generate the fixtures](../../scripts/nano_quality.py)
using the versioned SHA-256 seed per split, task and index. Before use
record ordered fixture digests including prompt and teacher IDs. Keep
actual histories, answers and captures private. Never reuse calibration
rows for evaluation. Materialize both inventories and reject duplicates.
Retire this holdout for tuning once a candidate has been scored.

| Slice | Question | Teacher | Natural check |
| --- | --- | --- | --- |
| Prose | Workshop notice | Edited notice | Identical text tokens and stop |
| Code | Python function | Printed result and explanation | Leading integer |
| Reasoning | Inventory problem | Count and arithmetic | Leading integer |
| Retrieval | 3,968 input tokens, variable insertion depth | Lighthouse entry | Leading integer |

Use the same tokenizer and 512-token chunk profile as #55. The retrieval
filler follows #92's station survey protocol. Its 4K context cannot
qualify longer contexts. Numbers and insertion points vary within fixed
templates. This probes sensitivity within these templates. It does not
estimate general coding, writing or reasoning ability.

1. For each slice run four calibration prompts twice on an unchanged
   reference with fresh resets. Require zero changes in all tokens,
   scores, stops and logits. Stop on noise. Test corrupted scores, a late
   high-margin flip, a changed stop, invalid routes and nonfinite input.
   The limits below are fixed budgets. If controls fail, invalidate this
   run and diagnose before any holdout access.
2. Run 88 distinct held-out prompts per slice. Teacher-force 32 known
   continuation tokens per prompt (11,264 positions total). Capture the
   full 262,144 FP32 logits before forcing the sampler copy. Verify every
   actual prefix ID and absolute position. Reset and generate freely with
   greedy sampling, natural EOS and cap 64. Use unmodified masks in the
   free pass. Alternate which arm goes first between prompts. Verify the
   requested kernel executed independently in each arm.
3. [Compare in FP64](../../src/vllm_cdna2/models/mistral5_nano/quality.py)
   using reference-to-trial KL in nats, stable ID tie breaks and the same
   teacher labels. Per prompt require mean KL ≤ 0.0001, worst KL ≤ 0.001,
   mean top-ten overlap ≥ 98%, at least eight shared IDs on every row,
   and absolute log probability errors ≤ 0.10 nat for teacher and reference
   winner. Limit absolute relative perplexity change to 0.5%, computed as
   exp(mean paired change in negative log likelihood) minus one. This
   bounds systematic loss changes separately from isolated errors.
   Require zero top-1 flips at reference margin ≥ 0.05 nat. Per slice
   allow at most 0.1% lower-margin flips and nearest-rank p99 absolute
   teacher error ≤ 0.05 nat. Report all outliers and investigate every flip.
4. Require identical free tokens, finishes and grades per pair. Require
   natural stop coverage. Record first disagreements and keep changed
   pairs for blind assessment of relevance, correctness and completeness.
   Blind assessment cannot reverse a failed gate. Report reference and
   candidate integer accuracy counts separately, including common errors.
   A reference failure on the task is never evidence of correct retrieval.

The independent unit is a prompt draw, never an individual token.
A failure of any prompt budget is a single composite event. With zero
failures in 88 independent draws, the exact one-sided upper failure
probability is 1 − (0.05/4)^(1/88), under 5% per slice simultaneously
by Bonferroni. This uncertainty statement assumes independent draws from
the specified synthetic generators. No such coverage is asserted across
templates, devices, repeated candidate selection or real requests.
Reject on any failure, missing observations or inconclusive controls.
The pooled p99 and near-tie counts are additional empirical vetoes.

Only the paired protocol transfers to other models. Their vocabularies,
fixtures, reference tolerances, state probes and performance budgets
require separate decisions. Omit the offline probes and restore the
unmodified ordered reference to roll back.
