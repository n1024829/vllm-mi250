# Nano prefill comparison on MI210

**Owner: Mobocop.** This protocol defines the next comparison. The aim is to reduce elapsed time to the first correct token while preserving the state used by decode.

## Isolate the cost

Use the [paired MI210 measurements](2026-12-21-mi210-qualification-results.md) to reproduce the ordered prefill control. Compare each candidate against that control on the same revision. Keep TP1, one active request for timing, 512 scheduled tokens, prefix reuse off and speculation off. Freeze the decode path and expert layout. Log exact graph and prefill flags. Do not use old timings from another die as the control.

| Workload | Why it matters | Evidence before timing |
|---|---|---|
| 256 and 257 live keys together | Peer padding changes attention width | Repeat [isolation checks](2026-12-22-nano-prefill-boundary.md) with each request alone and both orders |
| 511, 512 and 513 input tokens | A one-token final chunk can resemble decode | Check chunk dispatch, cache positions and final recurrent state |
| 2,048 and 2,049 live keys | Sparse selection starts above the shortlist width | Check causal masks, stable ties and the selected positions |
| 4,088 + 8 | Seven full chunks and a 504-token tail | Compare all generated tokens and the first decode state |
| 3,968 + 128 | Separate prompt savings from steady-state decode | Use matched repeated and natural text fixtures, reporting them separately |

## Experiments

1. M2.5 and M2.47. Profile the [ordered path](2026-12-20-nano-prefill-4k.md). Separate prompt kernels, host gaps, graph capture and the first decode step.
2. M2.50. Change only GDP prefill to chunked FP32 WY updates. Compare readout and recurrent state at every chunk boundary. Record the extra workspace per layer.
3. M2.51 and M2.60. Test tiled multi-query attention with bounded scratch. Change index selection independently. Check cache bytes and masks, including the short last tile.
4. Combine only passing paths, then measure again without profiling. Require two clean parity passes with exact greedy IDs and stops, unchanged routes and a 0.10 nat chosen-token bound. Run both launch orders in fresh processes through MI210 Slurm.

Record cold and warm TTFT, device prefill time, prompt rate, output rate, total elapsed time and peak allocation. Give medians and ranges across repeated trials. Check that the shorter prompt phase does not shift a regression into decode. Restore the ordered baseline and verify dispatch after reload. Report inconclusive or negative results with the tested revision and remove rejected paths.

## MI210 qualification · 26 December 2026

**Decision: negative; retain `main` defaults.** Both PR65 prefill
candidates were tested on the `electra019` partition (AMD Instinct MI210
`gfx90a:sramecc+:xnack-`, one GPU and four CPUs per job) at candidate head
`8bd642e5dd9f65540613c9c25888c2ddb221b387`. Neither is promoted:
tile-128/scalar was rejected by review (`retain-default`) for decode-rate
regressions despite small warm-TTFT gains, and index `mfma`/tile64 was
rejected because review failed closed on first-decode parity drift. The
cleanup commit `2e52c0ddc4e8c8e4543afbe23578478502ecb8b2` (rebased onto
`main` `4e4bfa3b5013dc39558a83b97e1153658317c234`) removes the rejected
PR65-only tile path, and the evidence is recorded in docs-only commit
`72499166bda9c0be9c8833858492c5015833503e`; no new GPU result is claimed
for either commit, and docs-only edits after `7249916` do not change code
or evidence claims. Final default ordered prefill uses the existing ordered
attention path with default query tile 64 and scalar index, equivalent to
`main`.

### Identity, jobs and hashes

- Runtime: torch `2.13.0+rocm10.1.0`, vLLM `0.35.0+rocm101`, HIP
  `7.16.26385`, Triton `3.8.0` / `3.8.0+git669b31ac.rocm10.1.0`.
- Checkpoint revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`; files
  `c51846cb549fbfe78103434dd5c9849c953f19e37b31d64aa87a10043961a5d1`,
  reference `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317`,
  plan `3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d`,
  prompts `076bef3d5b2b8e8dc4bdea0069ae5fcda92d8182fcd36ae2df133698b5b64b63`,
  identity `9b870f722a7716b46a7fc4bb697b90d5ab3c346c057f071f24adcb929ee6e7a2`.
- Candidate jobs at `8bd642e` used SIF
  `5ad0720015ed17c609136134eb8caf12c7cf35278810e2c8a38660a4df418df1`
  (removed after cleanup, recorded in `runs/pr65/hash-8bd642e.txt`),
  build-log/kit wheel
  `11e6945d7e72466355bc7821983e22f06bef8447922f43e2295ab33ba18e7d1f`,
  and manifest
  `7aa6de90f17ca87a77a01addb783a7b0c11d9250caed47f6b416a12fb11edc96`.
- Job `12319` (tile-128/scalar): COMPLETED `0:0`, 1h34m16s, submitted
  `01:22:33`, started `01:34:56`, ended `03:09:12`. Fresh arms
  `control-1`, `candidate-1`, `candidate-2`, `control-2`; 60 clears per arm
  (72 tensors per clear); graph `1`.
- Job `12320` (index-mfma/tile64): COMPLETED `0:0`, 1h33m25s, submitted
  `01:22:33`, started `03:11:56`, ended `04:45:21`. Same fresh arms and
  clears; graph `1`.
- Raw artifacts remain outside Git under `runs/pr65/`: the two scratch study
  directories, `attempts/`, Slurm logs, build/kit/wheel records and
  `hash-8bd642e.txt`. The tile-128 review JSON is
  `review-tile128-8bd642e.json` (SHA256
  `05fc1c61ac398a94bda79503740ed312a228562f4d2fb3de93f750461942989d`);
  the index-MFMA review error log is `review-indexmfma-8bd642e.err`.

### Tile-128/scalar result (job 12319)

Review action: `retain-default`. All four arms had the exact parity signature
`064e92b8145ba66c8a0cd7803919182e30bb2a119a5dc2263dcb94ec3532d62e`,
sealed short/long parity max error `0.05749177932739258` nat, route signature
`ab1cbf824dcbfc9e0c53e235e6d58cd786cfeb134dd278bb9aca0e06a47cbbe5`,
identical boundary output/prompt/first-decode digests and identical peak
allocation `58238894592` bytes. Boundary chosen-token scores also matched
exactly across arms. Warm medians with `[minimum, maximum]` TTFT
ranges (seconds) across three trials per workload and arm are below; prompt
and decode rates are median tokens/s.

Control-first order (`control-1` then `candidate-1`):

| Workload | Control TTFT s | Candidate TTFT s | TTFT ratio | Control prompt tok/s | Candidate prompt tok/s | Control decode tok/s | Candidate decode tok/s |
|---|---|---|---|---|---|---|---|
| boundary-4088 | 48.0434 [48.0171, 48.0440] | 47.9618 [47.9352, 48.0276] | 0.9983 | 85.0897 | 85.2345 | 11.2394 | 11.2169 |
| natural-3968 | 46.9248 [46.9177, 46.9390] | 46.8482 [46.8480, 46.8615] | 0.9984 | 84.5608 | 84.6992 | 11.2206 | 11.1600 |
| p2048 | 23.7107 [23.7092, 23.7243] | 23.6506 [23.6495, 23.6795] | 0.9975 | 86.3744 | 86.5939 | 11.2523 | 11.2641 |
| p2049 | 23.8308 [23.8100, 23.8312] | 23.7626 [23.7486, 23.8010] | 0.9971 | 85.9812 | 86.2280 | 11.2556 | 11.2082 |
| p511 | 5.8159 [5.8134, 5.8249] | 5.8149 [5.8022, 5.8150] | 0.9998 | 87.8622 | 87.8784 | 11.3837 | 11.4176 |
| p512 | 5.8238 [5.8224, 5.8262] | 5.8152 [5.8114, 5.8220] | 0.9985 | 87.9157 | 88.0458 | 11.3803 | 11.4196 |
| p513 | 5.9140 [5.9092, 5.9145] | 5.9035 [5.8996, 5.9040] | 0.9982 | 86.7432 | 86.8975 | 11.3756 | 11.4138 |
| repeat-3968 | 46.4562 [46.4473, 46.4957] | 46.3214 [46.3122, 46.3281] | 0.9971 | 85.4138 | 85.6623 | 11.2191 | 11.1631 |

Candidate-first order (`candidate-2` then `control-2`):

| Workload | Control TTFT s | Candidate TTFT s | TTFT ratio | Control prompt tok/s | Candidate prompt tok/s | Control decode tok/s | Candidate decode tok/s |
|---|---|---|---|---|---|---|---|
| boundary-4088 | 48.1279 [48.0254, 48.1337] | 47.8410 [47.8047, 47.9585] | 0.9940 | 84.9403 | 85.4498 | 11.2596 | 11.2511 |
| natural-3968 | 46.9647 [46.9212, 46.9652] | 46.7976 [46.7850, 46.8177] | 0.9964 | 84.4891 | 84.7907 | 11.1542 | 11.1960 |
| p2048 | 23.7369 [23.7300, 23.7419] | 23.6355 [23.6331, 23.6534] | 0.9957 | 86.2790 | 86.6493 | 11.2506 | 11.2523 |
| p2049 | 23.8331 [23.8173, 23.8439] | 23.7210 [23.7186, 23.7303] | 0.9953 | 85.9728 | 86.3793 | 11.2475 | 11.2479 |
| p511 | 5.8332 [5.8214, 5.8422] | 5.8133 [5.7980, 5.8204] | 0.9966 | 87.6013 | 87.9019 | 11.3963 | 11.4011 |
| p512 | 5.8368 [5.8364, 5.8417] | 5.8122 [5.8023, 5.8146] | 0.9958 | 87.7197 | 88.0906 | 11.4012 | 11.3982 |
| p513 | 5.9231 [5.9216, 5.9262] | 5.8976 [5.8970, 5.8980] | 0.9957 | 86.6101 | 86.9846 | 11.3883 | 11.4054 |
| repeat-3968 | 46.4963 [46.4590, 46.4994] | 46.3581 [46.3320, 46.3590] | 0.9970 | 85.3402 | 85.5946 | 11.2119 | 11.2065 |

`boundary-4088` warm TTFT was only about `0.17%` / `0.60%` lower
(`47.9618` vs `48.0434` s, ratio `0.9983`; `47.8410` vs `48.1279` s, ratio
`0.9940`), matching prompt-rate gains of `+0.17%` / `+0.60%`, but review
reported seven decode-rate regression warnings: control-first `p2049`,
`boundary-4088`, `repeat-3968`, `natural-3968`; candidate-first `p512`,
`boundary-4088`, `repeat-3968`. Peak allocation was equal in every arm.
The candidate is rejected, default tile 64 is retained, and the new tile
switch was removed.

### Index-MFMA/tile64 result (job 12320)

Offline review failed closed with `Mismatched first decode state:
boundary-4088` (saved in `review-indexmfma-8bd642e.err` and
`attempts/12320/`). Greedy token digests, finish reasons and lengths matched
controls across all eight boundary cases, and route digests matched
(`ab1cbf824dcbfc9e0c53e235e6d58cd786cfeb134dd278bb9aca0e06a47cbbe5`). The
recorded sealed short/long parity max error remained
`0.05749177932739258` nat with repeatable signature
`064e92b8145ba66c8a0cd7803919182e30bb2a119a5dc2263dcb94ec3532d62e`; that
recorded `parity.max_error` covers only the short/long sealed cases, not
the boundary workloads.

Boundary chosen-token scores were repeatable across arms and orders, matched
exactly on `p2048`, `p2049`, `p511`, `p512` and `p513`, and drifted on
`boundary-4088`, `natural-3968` and `repeat-3968`. The exact `first_decode`
digest covers the first two tokens and their scores, so initial differences
of order `1e-5` nat failed the digest gate while later chosen tokens drifted
further. Absolute first-two score differences, maximum absolute chosen-token
score drift and positions above `0.10` nat (zero-based score-list indices)
were:

- `boundary-4088`: control `68a9dcfa7d05741c493c6c2a7fe8c6b76c4bfc2922e047b8e253e2478a3240b3`
  vs candidate `c4fcb8c00b6499a611e25aa170df3a6ea76555201ff5b9537adb91506f48a980`;
  first-two differences `2.86e-6` and `4.65e-6` nat; maximum
  `8.00833513494581e-5` nat at index 5; 0 of 8 positions above `0.10` nat.
- `natural-3968`: control `b69193c4023a9c57b6b01472c8b18716b517bd79db5df74d43f44a62e6a6e415`
  vs candidate `c99c7b3f64c8943c9c64947b54bf2717e6f4c467ac15d35f1ef672cc64b2733b`;
  first-two differences `2.38e-7` and `8.34e-7` nat; maximum
  `0.18269646167755127` nat at index 67; 5 of 128 positions above `0.10`
  nat at indices 23, 66, 67, 74 and 107.
- `repeat-3968`: control `3ad9526e6487e86f0383e71d122cb4267d9e91c2baf1b7a8a7314f13e1aea4da`
  vs candidate `2438e03634420cc70631bf2d39bc50ea23f1f14e1a4e94089f7853c5001b15d8`;
  first-two differences `2.26e-5` and `3.93e-6` nat; maximum
  `0.0008320244960486889` nat at index 49; 0 of 128 positions above `0.10`
  nat.
- `p2048`, `p2049`, `p511`, `p512` and `p513` matched first-decode digests
  and scores exactly (zero drift).

`natural-3968` therefore also exceeds the `0.10` nat chosen-token boundary
score gate on five later tokens; the saved review stopped first at the exact
first-decode digest check. The candidate is rejected, default scalar index is
retained, and no timing review result is claimed from the fail-closed run.

### Failed non-result attempts

Preserved under `runs/pr65/attempts/`; none is a result:

- Job `12284` (tile-128/scalar, old head `13ccf8d`): FAILED `1:0`, 6m56s.
  The observer layer range check failed on a valid Nano layer
  (`Unexpected observer layer`); fixed in `3e75344` by validating the route
  observer inventory/prefix against the Nano layer layout.
- Job `12285` (index-mfma): canceled.
- Job `12307` (tile-128/scalar, head `3e75344`): FAILED `1:0`, 7m48s.
  Dispatch check failed on a one-row prefill tail replay (`Wrong graph replay
  delta 8 for length 8`); fixed in `8bd642e` by accounting for one-row
  prefill tail graph replays.
- Job `12308` (index-mfma): canceled.

The final reviewer rejects the legacy tile schema by design, failing closed
on removed `candidate_tile` config, `tile_env` evidence and legacy tile
dispatch/snapshot fields. Preserved raw attempt/evidence files, including
the raw tile-128 scratch study JSON and the saved
`review-tile128-8bd642e.json` from tested code `8bd642e`, remain readable on
disk as historical artifacts, but are not accepted as current review
results.

### Cleanup, rollback and follow-ups

- Cleanup commit `2e52c0d` (rebased onto `main` `4e4bfa3`) removes the rejected
  PR65-only `PREFILL_TILE` production switch/plumbing and restores `main`
  candidate/integration/prefill-attention/sparse default behavior, while
  retaining `prefill_profile.py`, extended `prefill_boundary.py`, and the
  runner/reviewer adapted to the removed tile schema and
  scalar-vs-existing-`mfma` negative tooling.
- Default ordered prefill uses the existing ordered attention path with
  default query tile 64 and scalar index, equivalent to `main`; default
  scalar index and default tile 64 were restored in `control-2` and final
  cleanup. No new serving default is enabled.
- `M2.50` WY Householder chunked GDP remains deferred with no production
  path. `M2.47`/`M2.5` profiling/boundary helpers and tests are retained; no
  full-step profile summary is claimed from these runs (`profiled` flags are
  false and the runner excludes profiles). Follow-up profiling must still
  attribute prompt time before any WY implementation, and any future tile or
  index candidate needs its own opt-in change and fresh MI210 qualification.

## Implementation status (26 December 2026)

This branch retains the comparison runner/reviewer, bounded profiling helper
and extended synthetic boundaries. No production default is changed: decode
kernels, expert layout, serving profiles and the default ordered prefill path
remain those of `main`. Both candidates were rejected on MI210 review and
their PR-specific production paths were removed as recorded in the dated
qualification section above; raw trial artifacts remain outside Git under
`runs/pr65/attempts/` and the scratch study directories.

### M2.47 / M2.5 profiling and boundaries

`prefill_profile.py` is a small diagnostic helper, not part of timing. It
defines expected chunk geometry for prompt lengths 511, 512, 513, 2048, 2049,
3968 and 4088 at the 512-token budget, including optimized chunk counts, and
labels prompt spans `nano/prefill/chunk-<i>/<phase>` for phases `target`,
`gdp` (GDP recurrence), `attention` (sparse attention), `conv_rms`
(convolution/gated RMS) and `routed_ffn` (routed/shared FFN). Its analyzer
validates that the observed chunk indices match the expected chunk count,
requires one target span per chunk and attributes asynchronous kernel launches
to the innermost labelled host span, reporting per-chunk/per-phase host and
busy time, top kernels, uncovered gaps and unattributed outside kernels. The
context helper records one prompt request only, validates the observed row
sizes against the expected chunk list and marks its output
`excluded_from_timing=True`; callers must keep profiled requests out of
timing, and the comparison runner checks `profiled=False` on every timed
record. For kernel attribution use `--graph 0` when desired; the paired
runner keeps the graph flag configurable and records it.

`prefill_boundary.py` retains the full 256/257 peer-isolation suite and adds
targeted 511/512/513 and 2048/2049 live-key, page-cache, causal-mask,
selection and stable-tie cases. The 513 case exercises the one-token tail
attention over 513 live keys. At 2048/2049 the tests use a single-row
reference and a deterministic late-key tie case (position 2048 wins; the
earliest chronological tied positions fill the remaining 2047 shortlist slots
and drop 2047) rather than expanding a large default pytest workload. The
256/257 ordered product reference remains the full arithmetic/tie/order
witness.

### M2.50 chunked FP32 WY GDP

No production WY kernel is added in this PR. The ordered control remains the
sequential wave64 `prefill.recurrent_chunk`. Profiling has not yet established
that GDP recurrence (rather than projections, sparse attention or host gaps)
dominates elapsed prompt time; a parallel WY prototype would add per-layer
workspace and an unqualified numerical path before that attribution exists.
If M2.47 attribution shows GDP recurrence is material, the next bounded step is
an exact component prototype compared at every chunk boundary against the
existing control with measured workspace and spill evidence; until then the
WY path is deliberately deferred and no untested production path exists.

### Paired MI210 runner and offline review

`python -m scripts.nano_prefill_compare run MODEL KIT MANIFEST_SHA256 OUTDIR
[--candidate-index scalar|mfma] [--graph 0|1]` spawns fresh arms in ABBA order
`control-1`, `candidate-1`, `candidate-2`, `control-2`, each with a per-arm
timeout, private new evidence directory and fail-closed stops. The removed
`PREFILL_TILE` switch is not configurable: the `--candidate-tile` CLI option,
the `candidate_tile` config key, `tile_env` evidence fields, tile environment
flags and legacy tile snapshot/dispatch fields are rejected. Both control and
candidate arms run the single default attention path; control arms use scalar
index and candidate arms get the requested `--candidate-index` (`scalar` or
existing `mfma`) explicitly. The runner rewrites the child environment from
`run_4k.ENV` with `NANO_4K=1`, `PREFILL_4K=1`, fixed `GRAPH_4K` (default `1`
to make 3968/4088 affordable; `0` allowed for attribution), both fusion flags
`0`, default Petit/single/expert layout, speculation off, prefix caching off,
`max_num_batched_tokens=512`, one active request at a time, no removed tile
flag, and preserves a host-set `ROCR_VISIBLE_DEVICES` (default `0` only when
absent). Each arm verifies the kit manifest, wheel, checkpoint identity,
compiler/environment and exactly one MI210 gfx90a device, and requires
72-tensor cache clears before every request.

Parity runs before timing: the five sealed prompts at 8 decisions and two
clean 64-decision passes with exact greedy IDs/stops, chosen-token score error
<=0.10 nat and repeatable signatures; route-observer hashes across all arms
and both orders; boundary requests for 511, 512 and 513 prompts, 2048 and 2049
prompts, the sealed 4088+8 fixture (prompt/output digests equal
`performance.BOUNDARY_INPUT/OUTPUT`), and two 3968+128 fixtures (fixed repeated
prompt and fixed natural-text-derived prompt encoded with the locked
tokenizer, prompt digests recorded and reported separately). Boundary requests
are capped with `ignore_eos=True` so exact tokens/stops are deterministic;
review requires exact token digests/finish/length across all arms, chosen-token
score gaps <=0.10 nat, identical first-decode digests, and exact per-request
`prefill_count` deltas (40 per >16-row chunk), graph replay deltas and capture
rules. Dispatch snapshots must be continuous and every request records its
prefill counter, graph replay count, ordered attributes and index mode.

Timing records one cold first-use request per workload (with a fresh decode
graph capture when graph replay is on) and three warm repeats per workload per
arm, in both orders. Metrics are TTFT, prompt tokens/s, device/prefill CUDA
event span, decode tokens/s, output tokens/s, total elapsed, arm peak
allocation and graph capture times; profiled requests are excluded
(`profiled=False` is gated). `python -m scripts.nano_prefill_compare review
OUTDIR` is offline and fails closed on missing/duplicate arms, removed
`PREFILL_TILE` config/evidence, config/flags/index, identity/hardware/compiler/
wheel/checkpoint mismatch, parity, route, boundary digest/score/first-decode
drift, clear/capture/dispatch drift, non-repeatable passes and score bounds.
It reports medians/ranges, deltas, ratios and warnings, and returns `accept`
only when the candidate median warm TTFT improves on the sealed
`boundary-4088` workload in both orders with no median decode-rate regression
on any timed workload and no peak-allocation regression; otherwise it returns
`retain-default` (negative/inconclusive). Rollback is checked through
`control-2` starting in a fresh process with no tile flag/attribute or extra
counter and `VLLM_CDNA2_NANO_INDEX=scalar`; the runner's environment/review
tests cover that default path. The full matrix is bounded but long (four fresh
engine loads plus long-prompt parity and timing); with the historical ~48 s
warm 4088 prefill estimate and graph replay it is expected to take roughly one
to two hours on one MI210, so run it inside a fresh private directory with an
outer wall-clock allowance and record only measured results, hashes and job
metadata after the job completes.

### Rollback and scope

There is no `PREFILL_TILE` switch to roll back: the default ordered path is
the only prefill attention path, with unchanged `min(64, len(q))` slicing. To
roll back any remaining experiment, keep `VLLM_CDNA2_NANO_INDEX=scalar`
(default) and restart the target with clean caches, then verify the control
output, `prefill_count` deltas and that no tile/fusion attribute or extra
counter exists; for full deployment rollback also clear the Nano optimisation
flags/profile and restore the approved serving route. Scope remains one MI210
gfx90a die, TP1, BF16, greedy, one timing request, 512 scheduled tokens and the
frozen Nano checkpoint; no MI250, TP2, serving capacity or production-default
claim is made here.
