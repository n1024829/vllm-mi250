# Mini MI210 operator handover · 28 December 2026

**Start with a component-only Q8/KQ16 comparison. No candidate is ready for
a serving trial.** This is an offline plan from e317681, dry run 21eccf3.
All proposed commands and budgets below are hypothetical. Nothing was
submitted. The [paired evaluator](https://github.com/n1024829/vllm-mi250/pull/143),
[historical audit](https://github.com/n1024829/vllm-mi250/pull/145),
[reader](https://github.com/n1024829/vllm-mi250/pull/146) and
[verifier analysis](https://github.com/n1024829/vllm-mi250/pull/148)
are independent PRs. Check their reviewed revisions before integration.

## What to spend time on

All budgets are estimates in one-die GPU minutes excluding queue and image
build. Screen budgets are separate from qualification. Do not add the gains.

| Priority | Next discriminating test | Conditional effect and uncertainty | Screen budget and reversal |
| --- | --- | --- | --- |
| 1 | Original, same-orientation Q8, then KQ16 on identical captured full-reader pages. Capture pre-division sum and PV separately. | Largest addressable long-decode cost. A 10–30% reader saving at earlier 29.6/48.8% shares implies about 3–10% solo or 5–17% C4 **if** work is fixed. High uncertainty, the historical comparison failed exact parity. | 15–25. Stop on unexplained drift, spills or a tie with spill-free Q8. Disable the probe and restore original dispatch. |
| 2 | Profile one-chunk vs split prefill under competing decode around 512, then separately trace a cold 4096 chunk. | [Existing boundary evidence](2026-12-23-mini-profiling.md) suggests about 20–34 ms first-token opportunity for 513–769 only. Unknown at 256K. Moderate confidence locally, low for cold fill. | 25–40 for boundary, plus 10–20 for one cold diagnostic. Discard if decode stalls or the short boundary regresses. Restore 512 at 4K and both original 256K profiles. |
| 3 | Seven-proposal baseline only, profile verifier padding, Markov intermediates, sampler and launch gaps during refill. | Unknown. [Width replay](https://github.com/n1024829/vllm-mi250/pull/148) shows an extra scan can erase a row saving. A removable full draft write/read would be about 43 MiB at C4. | 15–25. If no removable materialisation or launch gap, stop. Clear instrumentation and rebuild the same graphs. |

Hold KQ32 until KQ16 has explained parity and KQ32 can justify its higher
aligned VGPR count. Retire the width-16 expert bank and old split/lag paths.
Do not retry direct-four, adaptive trimming, probabilistic drafting at 4K,
INT8 KV or stacked fusions without a new mechanism and independent evidence.
Keep the existing sampled history runner intact. None of the stretch goals
is a pass threshold. A 467–480 s cold fill needs roughly 36–38% less time
for 300 s. A decode-only reader cannot supply that evidence.

## Rehearse here without hardware

Use Python 3.11+ from the root. The dry run prints strings only. The example
has 40 synthetic summaries, two passes of AB and BA and a restored control
per pass for each workload. All example rates, identities, counters and
times are invented to test the decision. They never qualify a build.

~~~sh
python -m scripts.mini_validation
python -m pytest --tier cpu tests/cpu/test_mini_validation.py tests/cpu/test_mini_reader_gate.py tests/cpu/test_mini_sampler.py tests/cpu/test_mini_fusion.py
python -m scripts.mini_validation --show-fixture > ../mini-example.json
python -m scripts.mini_validation --review-example ../mini-example.json
~~~

The valid example gives 0% at 4K and 6% in each long slice in both orders.
Removing the last restoration gives incomplete, subtracting one verified
proposal gives mismatched and setting gap to 0.02 gives failed. The tests
also reject wrong dispatch, NaN, a slow fourth user and failed restoration.
The rehearsal compares decimal rates before rounding the summary. For
an 18 tokens/s control, exactly 17.64 at 4K and 18.9 in a claimed long
slice meet the inclusive rate limits. Lower values fail. The teacher
gap limit remains strict.
The example reviewer is deliberately restricted to the mock manifest.
Real evidence requires the original runners and human review of individual
requests, state and allocation, not a conversion to this example.

## Preconditions for a separate operator

Use only one allocated MI210 gfx90a with 64 GiB visible, TP1 and no competing
allocation. Require clean, published source plus exact SIF, wheel, installed
site, toolchain and generated code hashes. Use the same build with an opt-in
dispatch for both arms. [Runtime lock](../../src/vllm_cdna2/data/runtime.lock.json)
pins vLLM 0.35.0 at 4cc0dd4cb95e7cbe783e2532778520cfda95b914 and ROCm 10.1.
Verify [Mini](../../src/vllm_cdna2/data/models.lock.json) fcd43a4241eb71e9f56f5f4d4bb125438cc613d9,
all lock hashes and matching original mtp.safetensors SHA-256
7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2.
Preserve publisher casts, route order, BF16 KV and official proposal and
target verification. [Historical jobs 12025 and 12026](2026-12-23-mini-histories.md)
used 8663815d0902ea4fbba8342f843484cc7f113df1, SIF
ed0b77652d68b0220999e0e351dfb83476cadad24b7992cae3090e965a634a62
and wheel 2b38facc8688600839cde9e4d7eb93439be0d6161fc0e9f41b6df56dd29f7223.
These identify past controls only. Obtain new hashes before any run.
Historical peak about 66.43 GB of 68.72 GB leaves about 2.14 GiB. Use
allocated-device telemetry, enforce the original scratch limit and reject
a >256 MiB increase, preemption or missing allocation evidence.

**Missing today** are a pinned candidate image/wheel, an isolated MI210
driver for the reconstructed arms, actual operand captures, sealed long
quality data and independent review. The existing
[gate](../../tests/helpers/mini_reader_gate.py) handles original/q8local
only. Its selection helper calls scripts.mini_reader_gate, whose device
entry point did not survive migration. A probe error falls back to the
original reader and counts as **missing evidence**. Do not relabel q8local
as KQ16. A future component driver must load
the reviewed sources, run full target BF16 shapes only with eight query
rows, three heads per KV head, D=128, 32-token pages and at least 4096
logical tiles, and retain fallback everywhere else. Require actual dispatch
and disabled-probe restoration before any end-to-end use. No KQ command or
production switch exists yet.

## Worker commands and stage gates

These commands are for fresh pinned compute workers only. No scheduling
commands are needed for the rehearsal. Follow the existing
[qualification wrapper](../../scripts/mini-slurm.sh) for its isolated wheel,
[history](../../scripts/mini-histories.sh), [sampler](../../scripts/mini-sampler.sh)
and [fusion](../../scripts/mini-fusion.sh) wrappers for their respective mounts,
device checks and prerequisites. The operator supplies HEAD_SHA, SIF_SHA256,
allocated job ID, WHEEL, locked vLLM source UPSTREAM, a fresh writable
/evidence or /scratch and read-only /model and /mtp. Start each line in
a separate workspace except profile review which reads the preceding study.
Clear VLLM_CDNA2_FUSION, VLLM_CDNA2_DSPARK_FUSION and VLLM_CDNA2_MINI_WIDTH.
Start with VLLM_CDNA2_PROFILE=default. Never spoof device visibility or job
identity. Render the twelve applications once and mount for the two 4K
studies. Expected digest 21369893aa602862d89115e559178623db46f30e15b7887dca2c796e88ac9fa1.

~~~sh
python -m vllm_cdna2.models.inkling2_mini.dspark_workloads src/vllm_cdna2/data/dspark-workloads.json "$UPSTREAM" /model /scratch/applications.json
python -m pytest -q --tier gpu tests/gpu/test_device.py tests/gpu/test_attention.py
python -u -m scripts.mini_qualification target "$HEAD_SHA" "$SIF_SHA256" "$SLURM_JOB_ID" "$WHEEL"
python -u -m scripts.mini_qualification full "$HEAD_SHA" "$SIF_SHA256" "$SLURM_JOB_ID" "$WHEEL"
python -m scripts.mini_fusion /scratch/applications.json /scratch/evidence
python -m scripts.mini_profile run --checkpoint /model --output /scratch/study
python -m scripts.mini_profile review /scratch/study
python -m scripts.mini_sampler /scratch/applications.json /scratch/evidence
python -m scripts.mini_histories shared /scratch/evidence
python -m scripts.mini_histories chats /scratch/evidence
~~~

1. **Component and dispatch.** Use #140 PCG64 cases and the six existing
   gate shapes, add shared C4 and private negative controls. Include
   remapped second pages, a stale owner, empty lanes and poisoned tails.
   Stop on unexplained score, max, denominator, partial, mass, LSE or gate
   differences. Verify unchanged target IDs 2..129, all 16 winners with
   finite absolute gaps strictly below 0.02 nat, routes, switches, layers,
   lag history and isolation. Allow 20–60 minutes for target qualification
   after the component gate. The full scope includes target checks.
2. **4K solo.** Run full only with one visible device at the required index,
   budget 50–110 minutes. Require target-only vs seven-proposal greedy
   streams and rejection recovery in eager and graph mode. The fusion runner
   compares unfused/A, seed 7, C1/C2/C4, 50–75 minutes. Use identical arms
   across reader builds. The profiling runner uses tokens 151–153 repeated
   at 511/512/513/767/768/769, eight outputs, 512/1024 budgets. Its current
   target-only result cannot establish mixed-scheduler or graph performance.
   Sampler controls use 181211/181212, temperature 1, top-p 1, top-k off,
   35–55 minutes if needed. Keep generated IDs, stops, answer grades and
   counter histories separate by order, seed, cap and natural completion.
3. **256K.** Measure cold producer (262656, seed 1400, zero hits) then
   warm solo and four readers (262144 hits, three groups each, seeds
   1500–1502, 256 outputs). Separate two independent fills (1200/1201)
   and warm turns (1300–1302, 64/64/512 outputs). Run both directions.
   Check full replay at widths 8/16/24/32 as applicable, overlap, no
   cross-request recall, truncation, stale replay or failed refill.
   Keep bounded recall retries outside timing. Per full invocation allow
   35–65 minutes shared and 60–100 chats. Internal forward/reverse **load**
   order does not replace **build** order. Two complete AB/BA cycles with
   one restoration per cycle mean ten invocations per profile, potentially
   950–1650 minutes for both long profiles. Stop at the first failed stage.

## Decision before unblinding

Diagnostic component timing only after invariant checks. Alternate 12
warmed pairs, five graph replays per arm per pair. Require at least nine
wins and median candidate/control time <=0.95 at each claimed width against
the best valid control. No selection on a single launch. Hold sampler, seeds,
live widths, verifier work and graph shapes fixed for reader comparisons.
For DSpark controls freeze kernels and explicitly account for changed
acceptance, correction position, rounds, rows and traffic per emitted token.

Before timing for qualification, require [ADR 0002](../decisions/0002-numerical-qualification.md),
#137 and real disjoint calibration and held-out coverage on the sealed build.
Keep reference exact. For a changed FP32 order, predeclare a separate
performance comparison with frozen real-model limits, blind answers and
prompt uncertainty. Unavailable or inconclusive evidence stops advancement.
Record exact input/output digests, per-owner status, acceptance by position,
proposed/verified counts, stops, rollback, dispatch, graph and memory proof.
Reject any mismatch for an exact reader. Report medians and min–max per
pass and order, prefill tokens/s, cold and warm TTFT, per-user steady
decode excluding first token and wall-clock aggregate throughput.

For the long-reader study require >=5% per user and aggregate in every
claimed long slice, <=2% 4K decode or aggregate loss, <=2% prefill loss,
<=5% TTFT increase and no overlap with measured control noise. The dry
run demonstrates numerical thresholds only. Check ranges separately.
If either order fails, keep the control. Disable candidate flags, discard
modified workers, graphs, scratch and KV, rebuild the original caches
and recheck the exact reference. Require restored metrics within 5% and
identical outputs/work before reporting. Never enable defaults from a dry
run. Reverting this note, the printer and tests leaves all runners intact.
