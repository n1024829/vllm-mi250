# Follow-up prompts for vllm-mi250

[Read the findings and evidence](README.md) · Based on `948da96` on 12 December 2026

Copy one block into a new Codex task from the project root. Each prompt stands alone. The references beside each title map back to the original review. The numbering below is a suggested work order within each group.

**Start with P01, P05 and P06.** They address the failed numerical check, original recall and independent accuracy evidence. P02–P04 isolate other possible causes. P07 precedes a multi-die run. P08 should precede any decision to redistribute the backend. P15–P17 and P22 need profiling evidence before kernel work.

**Mini correctness**

- [P01 · Mini decode versus prefill](#p01-mini-decode-versus-prefill)
- [P02 · Chunked prefill and batch isolation](#p02-chunked-prefill-and-batch-isolation)
- [P03 · Split-KV batch independence](#p03-split-kv-batch-independence)
- [P04 · The active gfx90a router](#p04-the-active-gfx90a-router)
- [P05 · Original recall failure](#p05-original-recall-failure)
- [P06 · Independent Mini reference](#p06-independent-mini-reference)

**Runtime, packaging and tracking**

- [P07 · RCCL transport fallback](#p07-rccl-transport-fallback)
- [P08 · Licence and provenance](#p08-licence-and-provenance)
- [P09 · Offline backend and maintainability](#p09-offline-backend-and-maintainability)
- [P10 · Open work register](#p10-open-work-register)

**Serving and qualification**

- [P11 · DSpark and DFlash2 acceptance](#p11-dspark-and-dflash2-acceptance)
- [P12 · Serving concurrency curve](#p12-serving-concurrency-curve)
- [P13 · KV capacity and mixed traffic](#p13-kv-capacity-and-mixed-traffic)
- [P14 · Qualification and default selection](#p14-qualification-and-default-selection)

**Performance experiments**

- [P15 · Grouped expert optimisation](#p15-grouped-expert-optimisation)
- [P16 · Prefill and first-token latency](#p16-prefill-and-first-token-latency)
- [P17 · Attention memory access](#p17-attention-memory-access)

**Hardware, model coverage and upstream behaviour**

- [P18 · MI250 bring-up](#p18-mi250-bring-up)
- [P19 · Small TP8 and memory](#p19-small-tp8-and-memory)
- [P20 · Ergo precision and components](#p20-ergo-precision-and-components)
- [P21 · Required and named tool choices](#p21-required-and-named-tool-choices)
- [P22 · TP collective fusion feasibility](#p22-tp-collective-fusion-feasibility)

## P01 Mini decode versus prefill

Finding 5 · backlog 4

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Reproduce the Mini teacher-forcing mismatch in tests/tiers/model/test_serving.py using
list(range(2, 130)) and all 16 greedy outputs. Preserve the streaming check, teacher top
choices and strict absolute delta below 0.02. This is a 128-token prompt and a 144-token
teacher call.

Extend cdna2/layer_probe.py and cdna2/mini.py to compare ordinary execution with the
existing --unsplit diagnostic on the same build. At layer 0 pass 0, compare attention
inputs, cache reads, split reductions and the output gate. Under --unsplit, isolate the
layer 5 attention convolution at position 6. Capture the history rows, slot mapping, taps,
intermediate dtypes and rounding. Verify the earliest unequal inputs before attributing a
cause. Keep trace collection out of timed runs.

Add offline tests with injected first differences, missing tags and reordered visits. Fix
one verified cause at a time. Report all 16 before/after deltas in eager and decode-graph
modes, IDs, isolation results and any unresolved position. A diagnostic override alone
cannot clear this test.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P02 Chunked prefill and batch isolation

Finding 5 · backlog 4 · R28

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Add a separate eager diagnostic to cdna2/layer_probe.py for the seven existing
test_chunked_prefill_single_vs_batch prompts. Retain the short decode probe. Compare each
prompt alone and in the original mixed order, then vary only the chunk budget for
attribution. Record real scheduler boundaries and which attention path ran. Prioritise
lengths 1027, 2049 and 2051.

Extend the slot probe in cdna2/mini.py with request identity. Align unequal chunks using
absolute positions, sequence offsets and slots. Cross-check embed_tokens rows. Repeated pairs make
token or embedding matches alone ambiguous. Report gaps, padding, duplicate matches and
missing visits explicitly. Compare cloned rows by layer, loop pass and module. Record the
first unequal stage, coordinates, bit counts, maximum error, selected token and score
delta.

Test split, merged, reordered and ambiguous synthetic schedules offline. As a separate
diagnostic, compare fresh eager processes with VLLM_BATCH_INVARIANT unset and set to 1.
Verify worker settings, effective kernels and any runtime changes. Preserve the original
token equality and strict 0.10-nat gate. Report below-threshold drift separately. If a
specific arithmetic or state error is demonstrated, add a regression, fix that stage alone
and rerun all seven cases with the original scheduler settings.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P03 Split-KV batch independence

Finding 6 · backlog 5

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Extend tests/tiers/architecture/test_attention.py and test_m_independent.py for the staged
cdna2_inkling attention planner. Read ops/attention.py and attention.py from the actual
build. Derive cases where the planner changes num_splits using the device compute units,
request count, head geometry, local window and maximum query length. Include the
return-zero prefill route as a separate comparison.

Keep one request's Q, K, V, positions and cache contents identical. Change neighbours or
padding to cross a real split boundary. Compare that row bitwise, then compare each arm
against the existing independent reference. Use fixed split counts as controls. Include
local and full attention and smaller batches replayed through a graph. Record the planner
decision, executed kernel and first changed reduction.

Only change the maintained backend source or staging adapter if the effect is reproduced.
Prove the fix with a failing-before regression, then recheck scores, isolation, graph
replay and latency. Preserve valid fast paths when the test finds no effect.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P04 The active gfx90a router

Finding 6 · backlog 5

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Guard the actual Mini routing path. Trace the staged model selection through cdna2/mini.py
and cdna2_inkling.model into Cdna2MoE.forward. Verify that a test exercises that
implementation. The base Inkling2MoE route function has a fused threshold of 16, while the
gfx90a override selects experts independently.

Add a regression beside tests/tiers/architecture/test_m_independent.py. Keep a target row
fixed at 1, 15, 16, 17 and larger row counts. Vary its slot, partners, ties, padding and
local expert ownership. Compare router logits, stable expert IDs, route weights and final
target output after aligning logical rows. Cover NVFP4 and MXFP8. Distinguish the aligner's
16-row tile from a routing algorithm switch.

Include an offline dispatch check and a negative test that detects the wrong router. Report
observed differences and evidence of execution. Leave the generic threshold alone unless a
supported serving path actually reaches it and fails.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P05 Original recall failure

Finding 5 · backlog 8

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Investigate screening-6 in cdna2/recall.py, cdna2/serve.py and the model tier. Freeze the
original low-effort request, rendered 1710-token input, expected key, 256-token completion
limit and stop policy. Record a prompt ID digest, completion and reasoning counts, finish
reason and visible answer. Check whether tokenisation, stopping, parsing or generation
explains the empty answer.

Reproduce the baseline with cache off in eager and decode-graph modes. Run larger budgets,
alternative chunk sizes and effort none as separately labelled controls. Compare the
identical low-effort input on a trusted independent runtime if available. If the
independent model also fails, report the possibility of a model limitation and retain the
failed case. If the comparison identifies an implementation error, fix it at its source
and replay the unchanged request. Never special-case the expected key.

Add offline tests that reject empty or truncated answers and prevent a changed prompt or
budget from clearing the original gate. Require the unchanged case and the complete
11-prompt suite to pass before claiming resolution. Keep the application count separate
from model-tier test counts.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P06 Independent Mini reference

Finding 7 · backlog 6

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Audit the Transformers 5.25.1 packed-expert diagnostic against the publisher recipe. Use
cdna2/oracle.py, configs/oracle.example.json and the Q0–Q3 rules. Preserve the two
historical disagreement cases by exact token IDs, since case names alone may refer to
different inputs. Check revision, tokenizer, three loop passes, activation quantisation,
scaling, rounding, unpadded vocabulary, head precision and EOS handling. Use independent
stage fixtures and held-out sequences to localise the NLL and first-token differences.

Build or validate an independent producer that never invokes candidate kernels. Use
oracle.private.json for reviewed origin metadata, raw.private.jsonl for ordered prefixes
and 200058 finite logits per position, and runs/reference.json for validated scores.
Include exact greedy continuations. Verify the output hash through reference_scores and
reference_sha256. Never mark an uncalibrated producer independent.

Add rejection tests for bad provenance, missing targets, changed prefixes and diagnostic
data. Report NLL deltas, top margins and first greedy mismatch. If trusted inputs are
unavailable, deliver the tested validation path, list what is missing and keep Q3 open.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P07 RCCL transport fallback

Finding 2 · backlog 2 · patch 0015

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Add a per-run NCCL_P2P_DISABLE override for the two-rank collective and corresponding TP2
launches. Preserve the unset default and explicit 0 or 1. Apply it before communicator
creation in cdna2/campaign.py and the relevant Docker test wrapper. Validate conflicts and
invalid values. Include the effective setting in trial identity, redacted evidence and A/B
matching. Avoid global environment changes or architecture-wide defaults.

Document the older PCIe MI210 hipIpcGetMemHandle failure, driver and RCCL versions, and the
limits of that evidence. Capture actual topology and versions. Provide a bounded diagnostic
comparing the default with P2P disabled on a matching failed host. Keep SHM available. Test
a real vLLM TP2 startup after the PyTorch all-reduce, because those checks cover different
code.

Test unset, explicit values, TP1, unknown topology, XGMI, propagation to both ranks and
failure blocking offline. Keep independent TP1 work available when TP2 fails. Report
correctness and timing separately.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P08 Licence and provenance

Finding 3 · backlog 3

~~~text
Work locally in vllm-mi250. Preserve user changes and the pinned runtime.

Audit licensing for the repository's original code, imported tests, the seven pinned AMD
patches and the generated wheel. Inventory existing SPDX headers, copyright notices,
upstream terms and modification records. Separate code from checkpoints and third-party
data. Locate any explicit project-wide licence decision by the rights holder.

If Apache-2.0 is confirmed for the project's own files, add the unmodified official licence
text at the root, compatible packaging metadata and any required third-party attributions
or notices. Verify both a controller distribution and a staged plugin wheel. cdna2/stage.py
assembles a temporary project, so check the actual archive contents as well as the
checkout. Test that clean builds include required files.

If the project-wide grant is unconfirmed, provide the inventory, precise owner decision
needed and a proposed patch for review. Do not assert new rights, change third-party terms
or infer the project licence from test headers.

Keep the work local. Report changes, checks and unresolved decisions. Do not publish or
start paid work.
~~~

## P09 Offline backend and maintainability

Finding 1 · backlog 1

~~~text
Work locally in vllm-mi250. Preserve user changes and the pinned runtime.

Harden cdna2/stage.py while preserving the current patch policy. Identify fragile
replacement anchors in adapt_dspark, adapt_packed, adapt_single, adapt_linear, tuning and
import rewrites. Follow the existing AST checks where suitable. Require exact match counts,
fail clearly on drift and compare the generated source with reviewed fixtures. Keep source
hashes and provenance verifiable. Test missing, duplicated, altered and reordered inputs.

Make the offline build reproducible from a documented cache of the seven verified inputs
and build tools. Separate acquisition from assembly in CI. Test two fresh builds per
profile for the default and the measured two-warp LUT, linear-plan and waves configuration.
Compare wheel and site hashes within each profile. Run inspect_site and cdna2.compat
against the pinned source, including DSpark and DFlash2.

Document a separate option to vendor the 22 reviewed modules if provenance permits. Include
update cost, how to replace text transforms with explicit configuration, parity tests and
rollback. Preserve current source ownership and behaviour unless that migration is
separately chosen.

Keep the work local. Report changes, checks and unresolved decisions. Do not publish or
start paid work.
~~~

## P10 Open work register

Finding 4

~~~text
Work locally in vllm-mi250. Preserve user changes and the pinned runtime.

Create a short TASKS.md and link it from README.md. Reconcile the existing A1–A8 plan,
ranked candidates, TESTING.md, READINESS.md and current prompts. Use one row per unresolved
outcome, with priority, dependency, hardware or external input, current evidence, next
action and a measurable completion test. Link to the canonical procedure instead of
duplicating commands.

Separate short decode scores, long recall, chunk drift and the independent reference.
Include DSpark and DFlash2, concurrent load, TP2, MI250, Small TP8 and Ergo components.
Label release blockers, diagnostic experiments and optional scope separately. Retain
negative results, distinguish CPU, simulation and hardware evidence, and mark unverified
hypotheses explicitly.

Check all links and eliminate conflicting statuses. Keep machine-specific paths, private
config and rental details out of the register. Make this a documentation-only change.

Keep the work local. Report changes, checks and unresolved decisions. Do not publish or
start paid work.
~~~

## P11 DSpark and DFlash2 acceptance

Backlog 7 · updated for 948da96

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Review scripts/dspark-mi210.sh, cdna2/spec_bench.py and TESTING.md. Run the local dry run
and available CPU checks. Use the existing sequence for a matched three-way Mini comparison
of none, dspark and dflash2 on one MI210. Keep ordinary decoding as control, greedy TP1,
BF16 KV, prefix caching off and seven proposals. Verify the installed pinned runtime,
plugin, target and both draft bindings before device comparisons.

On authorised hardware, follow the documented smoke, recovery and eager checks. Continue to
decode graphs only after validating eager evidence. Require exact committed IDs including
warmups, rejection recovery, slot order and held-out prompts. Check real draft execution,
positive acceptance and per-position counters. Prove target and draft replay separately.

Add negative tests for any uncovered failure modes. Save the first divergence with replay
instructions. Report per-method acceptance, paired speed, first-token latency, total
latency and peak HBM. Suppress invalid speed ratios. Passing speculative tests cannot
settle the original Mini accuracy failures.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P12 Serving concurrency curve

Finding 8 · backlog 9

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Reconcile cdna2/serve.py's existing full campaign matrix with cdna2/bench.py's single
4-user screen. Reuse the existing queue. Extend cohort checks in
cdna2/report.py so a failed, duplicated, short, incomplete or serialised batch cannot be
presented as a successful concurrent result. Keep failed counts and partial throughput
labelled separately. Add offline tests for each failure and a valid overlapping cohort.

Measure 1024 input and 128 output tokens at concurrency 1, 2, 4 and 16 within capacity
on the same build and device. Use reproducible distinct prompts, prefix caching off and
fixed sampling. Screen with three trials per load, confirm interesting points with at least
five, and include the 128/1024/3840 context checks at 1 and 4. Record first-use overhead
separately.

Report per-request decode rates, aggregate output tokens per elapsed second, TTFT, TPOT,
success fraction, per-shape replay evidence and memory. Preserve the full campaign's
existing early stops. Keep any separate diagnostic runs out of qualification.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P13 KV capacity and mixed traffic

Finding 8 · backlog 9 · old items 5 and 24

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Add a bounded mixed-traffic experiment to the existing Mini benchmark. First measure
available KV blocks by cache group, block sizes, usable lengths, scheduler token and
sequence limits, memory reserved per die and peak memory under load. Distinguish calculated
capacity from observed capacity and preserve the baseline server settings.

Start long-running greedy decodes, wait for observed streaming progress, then introduce
staggered short and long prefills. Compare with decode-only controls using identical
prompts, seeds, outputs and cache policy. Record request-level time gaps, TTFT, TPOT,
preemptions, cache evictions, recomputation, completions and output parity. Confirm overlap
using actual scheduling evidence where available.

Add deterministic replay tests for starvation, timeout, insufficient capacity, missing
telemetry, no overlap and an interrupted run. Bound time, memory and retries. Never
classify a skipped load or a restarted request as successful uninterrupted service. Keep
this separate from the simultaneous-request curve.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P14 Qualification and default selection

Finding 8 · backlog 10

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Make the measured Mini settings reproducible as a named, opt-in profile. Use two expert
warps, lut-32x128+lut-32x64, scripts/mini-mi210-linear.json and three decode waves. Keep
both the stock configuration and the historical two-warp graph control. Verify manifests
and command lines. Keep speculation off.

Trace the real verdict flow from cdna2/serve.py through cdna2/report.py. Successful HTTP
runs currently return provisional and eligibility requires pass. Implement a separate
evidence review that lists missing prerequisites and cannot promote by changing a verdict
string. Require Q0–Q5, independent scores and greedy IDs, original recall, all short
scores, isolation, observed scheduling and graph replay, memory and held-out confirmation.
Test missing and contradictory evidence.

Apply existing matched-run criteria including at least ten pairs, two fresh starts, gain of
at least 5%, confidence interval above parity, and at most 5% TTFT and peak-memory
increases. Provide a promotion recommendation and rollback procedure. Leave existing
defaults unchanged while evidence is incomplete.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P15 Grouped expert optimisation

Finding 8 · backlog 11 · old items 13, 16 and 17

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Profile the current two-warp LUT, linear-plan and three-wave Mini build with
cdna2/profile.py and cdna2/expert_timing.py. Separate prefill and FULL decode. The
historical optimised trace measured 23.06% grouped decode kernel time. Verify that W13
already uses r // REPEAT to index input rows before proposing another expansion change.

Rank opportunities by measured time and bytes. First screen the 16x128 versus 32x128
one-token NVFP4 tiles with the same three-wave setting, holding MXFP8 fixed, if supported.
If intermediate traffic dominates, test one opt-in SwiGLU epilogue. If scheduling
dominates, test a persistent grouped kernel in its own experiment. Implement one justified
change per comparison.

Preserve ordered FP32 accumulation, division rounding, BF16 boundaries, raw gate sigmoid,
factor caps, route weighting, expert order and stock fallback. Check exact projection bits,
both formats, ties, mixed rows and graph replay before timing. Reject numerical regressions
and compare matched untraced runs. Record negative results as well as gains.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P16 Prefill and first-token latency

Finding 8 · backlog 12 · old item 4

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Measure first-token latency on the current Mini profile in eager prefill with verified
decode replay. Separate queueing, CPU preparation, JIT or capture, GPU prefill and
emission. Use the historical 0.665 s optimised result only as context. Confirm present
bottlenecks at 128, 1024 and 3840 input tokens, plus boundaries around the 512-token chunk
size.

If capture overhead or repeated launches justify it, implement one opt-in experiment using
supported piecewise capture or compilation in the pinned runtime. Keep the eager fallback.
Identify graph breaks, unsupported shapes and which sections actually replay. Keep prefill
evidence distinct from FULL decode graph counts. Test cache ownership, loop visits, chunk
drift, mixed batches, score consistency and output IDs.

Report cold setup cost and steady-state TTFT, prefill throughput, decode speed and memory
against a matched control. Add offline tests rejecting capture-only logs as replay
evidence. Retain the original defaults and report a measured no-go if the candidate adds
cost or changes results.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P17 Attention memory access

Finding 8 · backlog 13 · old item 12

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Profile the active relative attention, split combine and prologue kernels separately on the
current optimised build. First establish a correct reference for the shape under test and
check whether memory traffic or page-table access materially limits it. Estimate the
maximum end-to-end gain before changing code.

If justified, test one opt-in change at a time, starting with aligned 128-bit loads or
page-ID reuse. Keep the reduction and split plan identical. Preserve masking, strides,
local windows, padding, loop-specific cache ownership, short tails and a scalar fallback
for unaligned addresses. Avoid any change that hides the outstanding decode-versus-prefill
error.

Extend the existing attention tests at 16- and 64-token pages, page boundaries, local/full
attention, mixed lengths and graph replay. Compare output bits against the unchanged path,
then the independent arithmetic reference. Report measured kernel and end-to-end deltas,
memory and regressions. If profiling gives little headroom, deliver the evidence and defer
the optimisation.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P18 MI250 bring-up

Finding 9 · backlog 16

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Prepare a separate MI250 qualification plan using the existing gfx90a plugin and smoke
tests. Identify each visible die and its physical package, memory, ROCr index, NUMA
placement and actual interconnect. Verify which two dies share an MI250. Capture driver,
ROCm and RCCL versions. Ensure device and report labels cannot mix MI210 and MI250 results.

Provide a dry run and offline topology fixtures for correct same-card pairing, different
cards, missing topology, only one visible die and a failing collective. On an authorised
host, start with per-die TP1 and plugin checks. Run a bounded two-rank RCCL smoke and real
vLLM startup before TP2. Record the observed transport. Do not force P2P settings from the
product name.

Compare TP2 across dies with two independent TP1 replicas under matched load. Recheck Mini
scores, isolation, graph replay, first-token latency, per-die HBM, KV capacity and total
throughput. Keep results explicitly unqualified until the necessary hardware and accuracy
evidence exists.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P19 Small TP8 and memory

Backlog 15 · R3 and old item 23

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Extend the native Small preflight and tests/tiers/small_model/test_small_checkpoint.py.
Base estimates on the pinned 393480084520 weight bytes. Treat the publisher's 500 GB
aggregate VRAM minimum separately. Estimate each rank's packed tensors, scales, replicated
weights, transient loading copies, KV, workspace, communication and fragmentation. Flag the
worst rank.

Add synthetic TP8 loader tests for all 40 NVFP4 and 8 MXFP8 expert layers. Check global and
local indices, boundary experts, replicated projections and scales. Reject wrong TP
metadata, missing shards, duplicates and out-of-range ownership. Validate checkpoint
identity and actual shard contents as far as trusted digests or metadata allow. Document
any remaining integrity gap.

Keep the optional eight-die tier separate from the one/two-device campaign. Only with an
already authorised local snapshot and hardware, capture per-rank load peaks, dispatch and
collectives, then compare single and mixed token IDs and log probabilities. Report measured
headroom separately from estimates and limit conclusions to the exercised cases.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P20 Ergo precision and components

Findings 10 and 11a · backlog 14

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Strengthen Q0–Q2 Amazon Ergo component coverage. Inspect cdna2/data/models.lock.json,
cdna2/data/headers.lock.json, cdna2/expert_fixture.py, cdna2/expert_gpu.py and
cdna2/triton_ops.py. Add a validator for the pinned Ergo config and observed MXFP4
tensor layout. Verify names, shapes, packing, scale blocks and dtypes. Reject unverified
formats, altered scales and incompatible metadata. Leave Inkling's precision.FORMATS
restricted to its own sidecar.

Reuse the existing GPU router, shared branch and ergo_merge diagnostic. Check 256 experts,
top eight, ties, shard boundaries, squared ReLU, per-expert RMS, BF16 weighting, FP32
accumulation, routed rounding and shared-branch addition order against independent stage
fixtures. Separate actual samples, synthetic cases and unverified activation precision.

Report gaps to full-model support and verify the upstream registry warning. Keep Ergo
target and draft serving disabled. Add regression tests that reject treating component
passes or DSpark metadata as full-model qualification. No full checkpoint download.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P21 Required and named tool choices

Finding 11b · R22

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Review the pinned vLLM parser/inkling.py adjust_request path, cdna2/compat.py,
tests/inkling_helpers/inkling_api_contract.py and tests/tiers/model. Add explicit coverage
for required and named tool choices, with auto and none as controls. Compare returned token
frames, parsed call count, selected name, argument schema and finish reason. Never execute
generated tools.

Preserve today's documented raw-frame contract. Include negative fixtures for missing
calls, multiple calls when disabled, the wrong function, malformed JSON, invalid arguments
and text after EOS. Verify that surrounding prose is handled according to the pinned
contract. Distinguish a successful generated call from a guarantee that decoding is
constrained.

Add a compatibility warning for relevant upstream parser changes and a behavioural test for
a future stricter contract. Tighten expectations only after verifying the supported
runtime's behaviour. Report which results are synthetic, tokenizer-only or live. Keep
installed vLLM untouched.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~

## P22 TP collective fusion feasibility

Old item 14 · conditional

~~~text
Work in vllm-mi250 with stock vLLM 0.35.0 and ROCm 10.1. Preserve user changes and existing
accuracy thresholds.

Evaluate custom all-reduce and RMS normalisation fusion only after the stock TP2 path
passes. Inspect cdna2/serve.py, the staged model's reduction and residual order, and the
exact pinned runtime hooks. The current campaign explicitly disables custom all-reduce.
Check that the operation pair is actually adjacent and that a supported implementation
exists on the measured fabric.

Profile communication and normalisation separately for the actual TP configuration. If the
path is unavailable, non-adjacent or too small to matter, document the evidence and stop
the experiment. Otherwise prepare an isolated opt-in comparison that retains the stock
fallback, rank-local reduction order, dtype boundaries, residual semantics and graph
safety. Keep the transport setting fixed.

Test mismatched ranks, errors and missing evidence. Compare stage outputs, mixed-batch
isolation, total throughput, per-rank memory and latency with a fresh stock control. Do not
infer that a successful RCCL smoke also validates a custom collective.

Run applicable offline tests. Use hardware only with explicit authorisation and staged
assets. No rentals, large downloads or publishing. If blocked, supply tested preparation
and exact next commands. Label measured, simulated and pending results separately.
~~~
