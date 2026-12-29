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

### Paired CPU replay on 28 December 2026

Slurm 12624 completed 0:0 in 29m47s on six CPU cores in the MI210 partition
with device execution disabled. It used `f935d2e61e20428de997cca0aa206dd485f15d88`,
the image with SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel `e73a4216523f35b31c37a440aeb8300d49900eb7d1c2ed01684b69d4cb4fa472`.
Checkpoint revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` and the
original five histories were locked. All 15 preliminary tests passed.

The independent regeneration matched **320/320 decisions, every stored
score exactly and all five length finishes** after changing just the
scalar tail of the CPU softplus. For heads 16–23, reuse the CPU table
builder's scalar expf, FP64 log1p and FP32 rounding. Keep the first
16 heads, clamping, accumulation and publisher weights unchanged.
The output reference SHA-256 was
`da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317` and
the hidden-state SHA-256 was
`06813e5e791d037f364e680bc87d0c905b0ff9eca4ad21f64d2ec46285c6e980`.
Both match the prior seals. An independent FP64 head projection on
those states chose the same 320 winners with maximum score error
0.000281794 nat.

A second CPU trajectory consumed exactly the same input IDs with the
original arithmetic and separate mutable state. In every case the first
decay factor differed by at most 4.471e-8 on input 1 in layer 9. The
first FP32 memory difference followed on input 2. Each pair below gives
the one-based input position including prompt and the checkpoint layer
index. A changed route counts one layer and position where the ordered
top ten differed, including permutations. The final column is the
original independent **free** generation in 12209.

| Case | First memory | First residual | First route | Changed routes | First wrong token in 12209 |
| --- | --- | --- | --- | ---: | ---: |
| English | 2, 2 | 44, 43 | 44, 50 | 101 / 1,932 | 62 |
| Code | 2, 25 | 43, 36 | 43, 41 | 216 / 1,960 | None |
| French | 2, 16 | 26, 25 | 26, 30 | 468 / 1,960 | 34 |
| JSON | 2, 25 | 10, 61 | 13, 66 | 17 / 1,876 | 47 |
| Maths | 2, 16 | 7, 41 | 7, 52 | 1,115 / 1,932 | None |

The original English and French common-prefix score errors exceeded
0.10 nat at decisions 47 and 33. Those failures stand. Code and maths
show why matching greedy IDs alone cannot certify routing. The scalar
intervention suffices to restore these sealed histories on this image.
This experiment does not qualify different reduction orders or change
the default CPU reference.

For [reproduction](2026-12-28-nano-decay-audit.py), run in the pinned
offline CPU environment with AVX2, one OpenBLAS thread per worker, the
locked Nano checkpoint and the Nano 4K kit. Use a fresh private output
directory. The script packages the paired probe with additional receipt
checks. It restores the original functions before running the FP64 audit.

```sh
ATEN_CPU_CAPABILITY=avx2 OPENBLAS_NUM_THREADS=1 python \
  docs/research/2026-12-28-nano-decay-audit.py "$MODEL" "$KIT" "$OUTPUT"
```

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

## Independent regeneration fails before the greedy divergence

On 28 December I rechecked the [12209 capture](2026-12-25-nano-timings.md)
at `40c0dd73df595ba916f52a77a373145f5c54c954` against the
[sealed reference](../../tests/fixtures/nano-4k/reference.json). The
checkpoint, generator hash, input identities, Torch version and worker
count match. Compare scores only through the longest common token prefix.
The first mismatching token already picks a different event, and all later
positions use different histories. Decision numbers are one-based.

| Task | Common decisions | First score difference | Largest common gap (nat) | Decision | First wrong ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 61 | 39 | 0.291323 | 47 | 62 |
| French | 33 | 20 | 0.108488 | 33 | 34 |
| JSON | 46 | 7 | 0.057480 | 8 | 47 |
| Code | 64 | 37 | 0.094511 | 53 | None |
| Maths | 64 | 2 | 0.056040 | 12 | None |

English and French each violate 0.10 nat **before** the wrong token.
Investigate English 39–47 and French 20–33 on identical histories before
attributing the later disagreements to near ties. Neither the FP64 head
agreement nor the top-two margin explains these earlier errors. The
capture has no layer tensors, so it cannot identify the first changed
decay or router score. Do not treat it as a new passing control.

SHA-256 for the private CPU receipt is
`4961f1a838a7a12e13cf3a9e58b21a467de4e8fbac59f355370fc68056a8fe6f`.
The sealed receipt is
`da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317`.

Before a paired run, save `quality.inventory(cases, split)` with the
build receipt. Supply that digest as `expected_inventory` to
`quality.evaluate`. The reviewer checks the complete manifest before
calling the first worker. Report the standard error of prompt means for
KL, overlap and the log perplexity ratio. Use the zero-failure bound
for the statistical decision. Report worst positions as absolute value,
zero-based prompt index and one-based token offset. The raw first
differences stay private.

Apply the existing 0.10 nat chosen-token bound on free outputs as well
as teacher histories. Record the maximum over common prefixes even
when a later token disagrees. For reference repeats require exact free
scores and identical unnormalized teacher logits, including offsets that
cancel in softmax. This check is prospective and leaves both historic
score failures intact.

## Router localization on eager TP1

Wrap a single untimed generation with `audited_request(target.model, generate)`.
The probe pairs the actual gate weight and projection with the dispatch
to `Bank.partial` and copies its combined BF16 output. The pinned AVX2
CPU independently computes sigmoid, stable biased ranking and unbiased
normalized gains. Reject a missing gate, wrong layer, changed tie order,
incorrect gain or nonfinite mixture. For each pass, provide
`route_comparison` with both traces and the input count (prompt length
plus number of decisions minus one). Demand all 28 layers, independent
of prefill chunk boundaries. Inspect the first changed row by one-based
input position, checkpoint layer and both boundary gaps for each of
expert order, gains and output. A routing change blocks the candidate.
Trace earlier arithmetic for changes in gains or output. For A/A repeats
require all three counts to be zero. Do not retain traces across pairs.
Graph replay requires separate device-side evidence.

For a complete eager pair call `capture(..., audit=True)` in both arms
and retain the `check_dispatch(case, control, trial)` summary before
discarding the captures. Require complete traces through the end of
each request. For free answers, attribute differences only through the
last identical input, including the input that produced the first
different decision. A later change may simply reflect different text.
A distribution and generation pass alone cannot qualify dispatch.

## Held-out coverage and receipts

Before any held-out captures, require at least one natural reference
stop **in every slice**. In each integer task at least one correctly
answered reference case must also stop naturally. This is a minimum
coverage check for paired behavior. Report the full accuracy counts
and each shared error even on an otherwise unchanged pair. No absolute
task-quality or long-context claim follows from a paired pass.

For a run spanning allocations, keep the same build, kernel pair,
checkpoint and ordered manifest. Record the arm order and dispatch
evidence alongside each private prompt result. Save the output of
`quality.compare` with `dispatch=check_dispatch(case, control, trial)`.
Discard both traces after comparison. Retain the first failed attempt
and reject duplicate prompt keys when assembling the receipts.
Use `review_eager` for the final exact positive control. It requires
both trajectories, rechecks all prompt budgets and reports reference
and trial perplexities separately. Even an identical distribution fails
the joint check if the expert order, gains or combined outputs changed.
For arithmetic experiments localize any gain or mixture drift separately.
A changed expert order remains a veto. Device dispatch of the proposed
optimization, isolated state checks and rollback still require separate
evidence. The calibration run at `5a032a8` tests repeatability only.

## Reference repeat and task coverage · 28 December 2026

Job 12645 completed in 35m24s with peak allocation 58,152,810,496 bytes.
It ran the v1 calibration twice per prompt on one MI210 at
`2239ba9c0eb21111f0eaf1ed541c6c4da92a329b` with wheel SHA-256
`b56218ab20e1edde25ec14be892d6396bdee992f3c5ea44105d374c2c3d81c09`
and the pinned runtime image
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Use the 4K ordered TP1 target with one active sequence, 512-token chunks,
eager execution, scalar indexing, AVX2 CPU controls and greedy sampling.
Disable prefix reuse, prefill experiments, graph replay and MTP. Reset all
72 target cache entries before each teacher and free request.

The tokenizer materialized both disjoint v1 inventories before capture.
Only calibration requests were sampled. The fixture digests are

- Calibration `607756ac601bf7e4e3e898883f06298151d3153cddbc53a39fceab184852bbfb`
- Held out `a6e3cb81cf4f950adf8fd5c76f4759ec420421727445af51d29f0a8a340d698b`

| Workload | Teacher rows | Perplexity in both runs | Stops | Leading integer correct |
| --- | ---: | ---: | ---: | ---: |
| Prose | 128 | 30.899 | 0/4 | — |
| Code | 128 | 47.940 | 0/4 | 0/4 |
| Reasoning | 128 | 86.610 | 0/4 | 0/4 |
| Retrieval | 128 | 51.846 | 0/4 | 0/4 |

All 512 paired teacher distributions were identical. KL, teacher and
winner log-probability errors, perplexity change and flip counts were
zero. Every top ten matched. The paired standard errors were zero
for these repeats. Both arms agreed on all 1,024 free token IDs, scores,
expert orders, gains and mixture results. Five sealed short controls
passed. Swapping the first two selected experts at layer 5 was detected
at the first input. Perturbing the final teacher logit by 10 failed the
repeatability check. After removing the probes and resetting, the
original English control passed again.

**Coverage failed.** Every free request reached the cap. No graded
workload produced a correct leading integer. This establishes repeatability
only. The paired errors say nothing about the correctness of shared
answers. Keep the original grades, caps and thresholds. Hold out the
candidate comparison until the reference can exercise natural stopping
and correct answers.

## Independent answer protocol v2

The v1 calibration failed its task coverage gate. Do not rescore it,
change its receipts or consume its held-out outputs. The v1 fixtures and
64-token comparisons remain the default. The following separate protocol
is registered before v2 generation. Its purpose is to test full natural
answers. It cannot certify the original v1 workload.

Use `fixtures(tokenizer, answers=True)` with the same locked checkpoint,
tokenizer, 512-token chunk profile and four task templates. Select the
publisher's low reasoning effort through the chat template, with no
inserted assistant prefix, early forced stop or special sampling rules.
The new independent seed is the digest of
`["nano-quality-v2", [split, slice, index]]`. Check the prompt inventories
against each other and v1. Record both v2 inventory digests before
running the first pair and require them again before evaluation.

| Workload | Prompt | Maximum free decisions | Reference coverage |
| --- | --- | ---: | --- |
| Prose | Workshop | 1,024 | Nonempty visible answer and EOS |
| Code | Python | 1,024 | Correct leading integer and EOS |
| Reasoning | Inventory | 1,024 | Correct leading integer and EOS |
| Retrieval | 3,584 tokens | 512 | Correct leading integer and EOS |

Keep the full 4,096-token allocation. The shorter retrieval history
reserves room for the answer and is a distinct capacity claim from
3,968 or longer histories. Retain all 32 original-style teacher labels
for each independent prompt. This is a fixed continuation test of the
model distributions. The labels do not model a sampled reasoning trace.

Compare every raw greedy decision, including any reasoning span, all
selected log probabilities, the first disagreement, the full stop and
the grades. Preserve the same budgets for every position and prompt as
in v1, including the first 64 positions when present. Only the answer
grade uses visible text. For a stopped response, accept either direct
text or a single leading Tekken reasoning span delimited by IDs 34 and
35 before that text. Reject unpaired, misplaced or repeated delimiters
and empty responses. Exclude EOS from the text. Require the same leading
integer rule for all three graded tasks. A capped response cannot earn
credit even if the answer appears earlier. Retain only aggregate results
and hashes publicly.

Require identical A/A controls, deliberate fault rejection and rollback.
Each slice must cover at least three of four independent calibration
prompts before held-out access. Require coverage on at least 55 of 88
held-out prompts in **each** slice, in addition to every v1 numerical
and paired agreement limit. For independent draws with coverage
probability at most one half, the upper binomial tail from 55 is
0.01231142, below 0.05/4. The tail from 54 is 0.02110531. This gives
a separate simultaneous coverage check over the four generators. The
zero-paired-failure bound remains as in v1. Each statement uses its own
95% family and applies only to its specified event. Report common errors
and capped requests. Identical failures cannot earn coverage. Keep the
held-out set closed if any calibration control or coverage check fails.

### Free-history accounting

At `5c2cff6`, MI210 job 12659 passed 19 CPU checks, 20 distribution
tests and five sealed model controls. It reproduced the v1 manifests and
verified 736 unique prompt histories across both protocols and splits.
The [registered v2 digests](https://github.com/n1024829/vllm-mi250/issues/105#issuecomment-8148563622)
are required on retry. The first paired prose capture failed the expert
trace length check. The failure did not save actual input IDs or count
the extra or missing rows. No prompt pair passed, no rollback was
established and no held-out outputs were examined.

The [async timing study](2026-12-25-nano-timings.md) observed an
additional forward consuming EOS after a natural stop. Verify this
hypothesis from the actual free input IDs and absolute positions. The
only permissible input beyond the full prompt and committed prefix is
one final EOS at the next position after an early natural stop. Require
the same consumption on matching trajectories. Check every expert
row including that terminal input on both arms. Never count that
forward as another output decision. Reject a missing, repeated, wrong
or mispositioned input, an unexplained trace length or a changed
dispatch. The input inventories and all numerical limits stay frozen.

### Fresh inputs for a new arithmetic candidate

Reserve the original v2 draw for the #125 positive control. For each
subsequent arithmetic trial, freeze the full lowercase Git revision that
introduced the candidate before looking at responses. Pass it to
`fixtures(tokenizer, answers=True, candidate=revision)`. The seed hashes
the ordered list of protocol, revision and case key. Both split inventories
bind the revision. Omitting it preserves the original control seeds and
receipt format.

Reproduce the prior inventory hashes and check prompt hashes across all
draws and both splits before evaluating any prompt. Stop on a duplicate.
Publish the candidate, integration commit and both new inventory hashes
before collecting calibration results. Repeat the reference, fault and
rollback controls on the new calibration set. Keep the same v2 thresholds
and sample sizes. Do not select among seeds based on outcomes. A failed
draw remains evidence even if implementation changes justify a new trial.

### Reference calibration on the original v2 draw

Job 12666 on 28 December 2026 completed in 47m24s on one MI210 at
`d6c6b74d31cc70f9ac4cd3d21fbc3a5db8bd7eaa`, ordered eager TP1,
512-row chunks, graph off, grouped prefill off and no proposals.
The runtime and wheel SHA-256 digests were
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and `a2ca16571c4d5a05470ef0405110d9df857d60905021c7151757462eab7bfaf5`.
Peak allocation was 58,152,810,496 bytes. The two CPU checks each passed
20 tests. The worker verified the original draw, 736 distinct histories
across the two versions, five sealed controls and the registered v2
inventories. Adding ten to a teacher label logit failed the reference
check as intended. A fresh English request passed after the study.

Two runs per prompt gave exact teacher distributions and free
sequences. KL divergence and chosen score differences were zero.
All ten top entries overlapped at all 512 teacher positions. Both
repeats matched on expert IDs, gains and mixed outputs. Totals below
are per pass. The EOS column counts additional verified forwards
after stopping, excluded from generated length. Coverage requires
a natural stop and, for the three graded slices, a correct answer.

| Slice | Teacher positions | Perplexity | Free decisions | Stops | EOS | Covered |
| --- | --- | --- | --- | --- | --- | --- |
| prose | 128 | 21.1039 | 1310 | 4 | 4 | 4/4 |
| code | 128 | 34.4129 | 458 | 4 | 4 | 4/4 |
| reasoning | 128 | 49.6853 | 331 | 4 | 4 | 4/4 |
| retrieval | 128 | 19.6316 | 506 | 4 | 4 | 3/4 |

Both repetitions failed the answer check on retrieval prompt 1 (zero-based).

Each slice cleared the fixed three-of-four requirement. This checks the
reference calibration only. The paired prefill control still has a
separate four-prompt screen before the held-out study.

### Paired prefill calibration on the original v2 draw

Job 12686 exited 1 in 38 s before startup because the outer script
checked the argument positions of the inner command. Correcting the
wrapper left the model, fixtures and budgets unchanged. Job 12688
completed in 17m02s on one MI210. The private integration
`14700d3937640996f8678bb69d9deb4ea52e2dea` used `406af9b` with the
Nano prefill implementation from `b8cc593` and quality code from
`d6c6b74`. Runtime and wheel SHA-256 digests were
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and `cbf70c8d81c3a73b60804d2c7272dd153c10dc98141fa301196db8384ba506b0`.

Use the same locked 4K TP1 kit, scalar index, one slot and 512-token
chunks. Disable graph replay, prefix caching and speculation. Enable
ordered prefill with `wide16_expert128`. Pass the five sealed controls.
Change only `ordered.mv_tile` between 1 and 16 within each reset pair.
Keep the streamed expert implementation in both arms. Run the first
calibration case per workload, then alternate which arm starts by
within-workload index for the held-out draw. Always store the launch
records in one-row, 16-row order and record execution order separately.

For each `capture(..., audit=True)`, count actual calls of
`ordered_mv`, `ordered_mv_tiled` and `_expert_stream`. Count ordinary
and tiled projection rows above 16 input rows and at least 128 outputs.
Require equal totals. The 16-row tile must execute in the second
implementation only. Each eligible chunk must call both streamed
expert projections at all 28 layers, once in each of the teacher and
free passes. Check the terminal forward separately from generated tokens.
Store `torch.equal` on all logits as `exact_logits` and equality of free
IDs, scores, finish and grade as `exact_free`. Run
[`check_prefill_control`](../../scripts/nano_quality.py) on each paired
receipt before combining a full inventory with `review_eager`. This is
the exact positive control. The arithmetic budgets above remain separate.

| Slice | Teacher positions | Free decisions | Eligible rows per arm | Tiled calls |
| --- | --- | --- | --- | --- |
| Prose | 32 | 379 | 21,952 | 448 |
| Code | 32 | 120 | 24,640 | 448 |
| Reasoning | 32 | 75 | 23,744 | 448 |
| Retrieval | 32 | 149 | 1,605,632 | 3,136 |

All 128 full distributions and 723 generated decisions agreed exactly.
The reference grades and scores matched 12666. All four stopped, all
three graded answers were correct and all four terminal forwards were
verified. Expert IDs, gains and mixtures agreed on both histories.
Peak allocation was 58,152,810,496 bytes. A new process with prefill
disabled passed the sealed controls. The paired receipt digest was
`c66603224494133699fb8a6dcd37f7c7952165bd623dc70cb874234d8591fca2`.
This establishes calibration only. A later tokenizer-only process
for a separate candidate aborted at LLVM startup before drawing any
new inputs. It produced no candidate measurements.

### Checking the number of positive-control launches

Two receipts can agree while omitting the same projections. For the
locked v2 comparison above, derive counts from the
[layer layout](../../src/vllm_cdna2/models/mistral5_nano/layout.py)
and each prompt's length. Apply this check only to the ordered
positive control. Keep the one-row comparison and all quality gates.

| Ordered BF16 products per forward | Total | Eligible for the 16-row tile |
| --- | ---: | ---: |
| 32 recurrent layers, seven matrices each | 224 | 160 |
| Eight sparse layers, two index matrices each | 16 | 8 |
| 28 routed layers, down and up | 56 | 56 |
| Total | 296 | 224 |

Beta, decay and sparse index weighting have fewer than 128 outputs and
stay on the ordinary path. The MXFP4 banks have separate counters.
Count each prompt twice, once per teacher and free request. A chunk
longer than 16 contributes 296 ordinary launches in the control arm,
or 72 ordinary and 224 tiled launches in the other arm. Multiply 224
by the actual chunk length for eligible rows per arm. Expect 28 W1 and
28 W2 streamed calls per such chunk.

A tail of at most 16 rows costs 296 ordinary launches per row in both
arms. Add 31 post-prompt teacher rows and the free token count minus one,
plus one only for an observed terminal EOS forward. For example, the
55-token code calibration prompt in job 12688 produced 120 decisions
with the terminal forward. Its two requests used 45,288 ordinary
launches in one arm and 44,840 ordinary plus 448 tiled launches in the
other. Both arms covered 24,640 eligible rows.

The independent count check reproduced all four 12688 calibration
receipts and rejected each of 88 single-counter changes by one.
Both the original checker and this stricter audit accepted the
consecutive 40 positive-control pairs in 12690 and 12693. This is a
dispatch check. The complete held-out inventory remains required
before computing a quality result.

### Held-out ordered prefill control · 29 December 2026

**Passed the predeclared v2 positive control.** The one-row and
16-row ordered BF16 paths agreed over all 352 independent prompt
pairs. The measured mean and maximum KL were zero in every workload.
Every teacher row shared all ten top IDs. There were no near-tie or
high-margin winner changes. The p99 and maximum absolute teacher
log-probability errors, maximum winner error and relative perplexity
change were zero. Across the four workloads, the prompt-level standard
errors for mean KL, top-ten overlap and log perplexity ratio were zero.

All 57,028 free decisions per arm agreed, including selected scores
and stops. There were no changed expert IDs, gains or mixtures in
either history. All 352 responses per arm stopped naturally. Both
arms answered the same seven retrieval cases incorrectly. Those are
retrieval failures. They contribute no coverage credit. Prose checks
a nonempty visible response and a natural stop, without judging prose
quality. For code, reasoning and retrieval the two arms earned the
same integer grades.

| Workload | Paired prompts | Teacher positions | Perplexity on both arms | Natural stops | Capped | Covered | Shared misses including caps | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prose | 88 | 2,816 | 19.9774 | 88 | 0 | 88 | — | pass |
| Code | 88 | 2,816 | 30.9411 | 88 | 0 | 88 | 0 | pass |
| Reasoning | 88 | 2,816 | 37.7142 | 88 | 0 | 88 | 0 | pass |
| Retrieval | 88 | 2,816 | 19.0185 | 88 | 0 | 81 | 7 | pass |

Each workload exceeded the registered floor of 55 covered pairs.
Under the specified independent synthetic draws, zero paired failures
in 88 prompts per workload gives a one-sided simultaneous 95% upper
bound of 4.858% per workload. The unit is a prompt, even for the
11,264 teacher positions combined. The coverage test is a separate
family. Neither statement generalizes beyond these templates. In
particular, the 3,584-token retrieval histories leave room for 512
output tokens. They do not establish longer-context capacity.

#### Reproduce the comparison

Use the paired prefill calibration procedure above, including the same
integration `14700d3937640996f8678bb69d9deb4ea52e2dea`, image
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and unchanged streamed experts. Use the original v2 draw with no
candidate seed. Verify the held-out inventory SHA-256
`9712f0c744c9ab8540cf9127b1b781208c6c0704f19cc2a607ad99c0649eba94`.
Run all 88 indices for each of the four workloads in registered
order, alternating the starting arm as above. Verify the calibration,
actual input histories, dispatch counts, receipt hashes, Slurm
accounting and fresh rollback for each range. Before aggregation,
check that every index occurs once and that the ranges are contiguous.

Use the frozen [receipt checks](https://github.com/n1024829/vllm-mi250/blob/579693c/scripts/nano_quality.py)
and the [independent launch checks](https://github.com/n1024829/vllm-mi250/blob/47e6cce/scripts/nano_quality.py)
on the same records. Only after both passed on all 352 pairs did we
run `review_eager` on the complete draw. A second aggregation from the
original receipts reproduced SHA-256
`446970d88d39aea56f11091cd65258b4a7d2a505a0f90ebde5ebe50a607ee0a8`.
Keep the inputs, token histories and individual answers private.

One extra forward consumed EOS for every completed response. The
ordinary and tiled columns count actual projection launches across
both teacher and free requests in the respective arm. The streamed
column counts W1 and W2 combined, separately from those projections.

| Workload | Free decisions | Extra EOS forwards | Eligible rows | Control ordinary | Trial ordinary | Trial tiled | Streamed per arm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 27,758 | 88 | 1,945,216 | 9,075,952 | 9,036,528 | 39,424 | 9,856 |
| Code | 10,518 | 88 | 2,168,320 | 3,972,912 | 3,933,488 | 39,424 | 9,856 |
| Reasoning | 6,876 | 88 | 2,089,472 | 2,894,880 | 2,855,456 | 39,424 | 9,856 |
| Retrieval | 11,876 | 88 | 141,295,616 | 4,687,456 | 4,411,488 | 275,968 | 68,992 |

Each worker used one MI210 at TP1. Jobs through 12756 used a single
device. Starting with 12810 each allocation ran two independent steps,
one per card. Job 12704 ended with signal 9 after 7m54s before a
held-out receipt. Its replacement 12730 reran the missing range.
The twelve accepted ranges in eight allocations all completed with
exit code zero. Peak allocation was 58,152,810,496 bytes for the
comparison and for fresh rollback in every range.

| Job | Paired prompts | Wheel SHA-256 |
| --- | ---: | --- |
| 12690 | 1–8 | `38a439ec6799490d492fe034d32c57e826c3d0e8870079d45c6c822d3d84de32` |
| 12693 | 9–40 | `c5f5f4107ba13fa9a30c521f5efd85bf087e4584b11a94d912adb81faafef6d1` |
| 12730 | 41–72 | `a0d52c36b1e4a22712b7ab93afaa417fae91ae09652bb2efe09555bb00a4e0f1` |
| 12756 | 73–104 | `10cb2f3acb118e9cf0cd3211a8cc59459a5151c841ed6965d36a85f0bfaaf415` |
| 12810 | 105–168 | `bb0263e217cad632de111133c319c60ad72112b975492c6cc88fa6c75756f788` |
| 12847 | 169–232 | `1f93642f2263c8abfdf75554198226eacb6ac66432c33d9ce8f98d9f08656441` |
| 12856 | 233–296 | `38a645e5bb941cb32283839c0d0fb044450e15ade93d58bf483af2e83c49a836` |
| 12860 | 297–352 | `855fa00defcb645e53ff4acdb3f2bd17f4ea4c3d96606577b78ed0f8ea65fb13` |

The final two steps in job 12860 covered 28 pairs each, completing in
1h00m31s including rollback. These concurrent runs provide numerical
evidence only. This control establishes sensitivity to the declared
faults and agreement for ordered tiling. Keep the v1 coverage failure
and all earlier arithmetic disagreements. Retire this draw. Use new
registered histories for each changed-arithmetic candidate, including
the grouped expert and matrix-core experiments. No serving behavior,
model limits or default arithmetic change here.
