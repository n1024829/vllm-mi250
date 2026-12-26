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

## Implementation status (25 December 2026, CPU-only)

This branch retains the comparison runner/reviewer, bounded profiling helper
and extended synthetic boundaries. No production default is changed: decode
kernels, expert layout, serving profiles and the default ordered prefill path
remain those of `main`. The raw trial artifacts for both candidate attempts are
preserved outside Git under `runs/pr65/attempts/` and the scratch study
directories; no final evidence tables are recorded here. The documentation
owner will append full dated results later.

Both proposed prefill candidates were rejected on review and their
PR-specific production paths were removed:

- **Tile-128 candidate (`job 12319`, revision `8bd642e`): rejected and
  removed.** Review returned `retain-default`: exact parity, routes and
  boundary outputs, equal peak allocation, but boundary TTFT regressed
  `+0.17%` / `+0.60%` across the two orders and there were seven decode-rate
  regression warnings. `VLLM_CDNA2_NANO_PREFILL_TILE`, its validation in
  `integration.Nano` and `candidate.Ordered`, the `Ordered.prefill_tile`
  attribute and the `attention_chunk(..., tile=...)` keyword are removed.
  `prefill_attention.attention_chunk` again uses the `main` slicing rule
  `size = min(64, len(q))` with no tile override.
- **Index MFMA candidate (`job 12320`, revision `8bd642e`): rejected; default
  scalar retained.** The existing `VLLM_CDNA2_NANO_INDEX` switch predates this
  PR and remains `main`'s opt-in path, defaulting to `scalar`. Review failed
  closed with `Mismatched first decode state: boundary-4088`: candidate scores
  drifted about `1e-5` on `boundary-4088`, `natural-3968` and `repeat-3968`
  even though greedy tokens matched, with parity `max_error` `0.05749`.
  PR65's early-validation `index_mode()` refactor is reverted to `main`'s
  inline `Paged` validation, and no new index path is enabled by default.
  This is a documented negative result, not a promotion of `mfma`.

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
outer wall-clock allowance and append only measured results, hashes and job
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
