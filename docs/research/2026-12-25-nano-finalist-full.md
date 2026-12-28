# M2.26 · Nano finalist kernels in the ordered full model · 26 December 2026

**Status: qualified on one MI210 for the opt-in C1 ordered full-model scope
below (decision `accept`; default remains off).** Slurm job `12378` on
`electra025` (MI210, 4 CPUs/1 GPU) completed `2026-12-26T15:22:23` with exit
`0:0` and state `COMPLETED` on tested head
`a661b9d37f02d985a178bae6b40d38fc5a3a6dfe`; the offline review action is
`accept` with no warnings. This change implements the C1 initial scope for
[#80](https://github.com/n1024829/vllm-mi250/issues/80) based on main
`632a74c` (#64/#65/#68/#86/#88–#90 merged). Current main is `4cd0b1c` (#82
merged); this branch was not rebased and review verified that it merges cleanly
with `4cd0b1c` (the #82 overlap integration resolves), with no new GPU result
claimed for docs-only edits. C1 remains opt-in; no default or serving
configuration changed. C4 remains blocked/gated on
[#69](https://github.com/n1024829/vllm-mi250/pull/69) and is not qualified.
Earlier non-results preserved under `runs/pr83/attempts/`: job `12362` failed
before model load because the sbatch working directory was not a git repository;
jobs `12364` and `12372` loaded the model and failed in the first parity-off arm
during evidence capture and extended-reference comparison respectively; and job
`12377` was canceled while pending before model load. All four non-results are
preserved below and under `runs/pr83/attempts/`. Subsequent cleanup and
documentation-only commits after the tested head do not change code or results
and claim no new GPU result.

## Scope and fixed geometry

Use the C1 finalist selected by the original [M2.23 component
screen](2026-12-21-nano-finalists.md):

| Option | Rows | GDP waves | Score waves | Mix waves | W1 waves / tile | W2 waves / tile |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| off | 1 | 1 | 1 | 1 | 1 / 16 | 1 / 16 |
| c1 | 1 | 1 | 8 | 4 | 2 / 32 | 2 / 8 |

`gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` changes only the two sparse launch
geometries and the serial ordered four-way expert launch geometry. Weights stay
in the publisher's row-major MXFP4 banks with the same codes, scales, routing,
activation rounding and ordered reduction. No repacking, arithmetic rewrite,
weight or precision change, prefill-kernel change, writer fusion or proposal-logic
change is included. Sparse gather, causal mask, live lengths and the intervening
ordered softmax are the existing ordered implementation.

The `632a74c` base already contains the retained #64 decode experiment
(`VLLM_CDNA2_NANO_FUSED_ROUTER`, `decode_experiments.py`, `decode_profile.py`
and `nano_evidence.py`), #65's restored prefill defaults and #68's
`VLLM_CDNA2_NANO_MXFP4_STREAM`. This change does not alter those defaults,
serving configuration, fusion, arithmetic, prefill or decode experiment paths
when `VLLM_CDNA2_NANO_FINALIST` is unset/`off`. Current main is `4cd0b1c` (#82
merged); the branch remains based on `632a74c` without rebase, and review
verified it merges cleanly with `4cd0b1c` (the #82 overlap integration resolves)
without changing the tested head or claiming a new GPU result.

Issue #80 asks for the ordered full model **with graph replay and speculation
off**. The parked M2.26 implementation was graph-gated and could not run in that
setting. This branch therefore makes C1 reachable in eager ordered decode and
rejects graph replay explicitly rather than silently falling back to the
control. It keeps `VLLM_CDNA2_NANO_GRAPH_4K=0` required for C1 and
`num_speculative_tokens=0` required for target-only operation. The runner fixes
`VLLM_CDNA2_NANO_PREFILL_4K=0` as well; the dispatch itself safely falls back to
the ordered control for prefill chunks, multi-row/partial batches, padding,
drafts, unsupported metadata and any active `target.model.observer`.

Prefill, sparse, prefill-attention and decode-graph modules are unchanged. The
only model integration is the opt-in plan check, the ordered subclass choice and
the eager forward guard. Tested head `a661b9d37f02d985a178bae6b40d38fc5a3a6dfe`
also carries the evidence prefill exclusion, strict single-case comparison and
async empty-batch repairs recorded in the non-result sections below. Cleanup and
documentation-only commits after this head do not change this implementation or
its results and claim no new GPU result.

## Opt-in contract and conflict guards

`VLLM_CDNA2_NANO_FINALIST` defaults to unset/`off`. The admitted value is `c1`;
`off` is the existing ordered control. `c4`, `c4-wide` and `c4-narrow` are
rejected with a `#69` message and no C4 path or admission is added here.

Enabling `c1` requires all of the following before `Bank` allocation/weight load:

- `VLLM_CDNA2_NANO_4K=1`, an ordered target (not draft), TP1 and
  `num_speculative_tokens=0`.
- `VLLM_CDNA2_NANO_GRAPH_4K=0`/unset, i.e. the required eager ordered full model
  with graph replay off.
- Default row-major layout: `PETIT_W1=0`, `PETIT_W2=0`, `SINGLE` unset,
  `EXPERT_TILE=16`, `EXPERT_REUSE=0`; no tiled or single-width expert bank.
- Decode fusion off (`CONV_SILU=0`, `GATED_RMS=0`), MXFP4 arithmetic switches off
  (`MXFP4_FP16=0`, `MXFP4_INT8=0`), and no conflict with the merged decode
  experiment option (`FUSED_ROUTER` from #64), its legacy switch names
  (`STACK_GDP`, `FUSED_WRITER`, `OVERLAP_EXPERTS`), the MXFP4 streaming path
  (`MXFP4_STREAM` in the `632a74c` base from #68) or four-request flags (`C4`,
  `C4_EAGER`, `C4_GRAPH` from #69). These guards read only environment variables
  and import
  no decode experiment, fusion or #64 module; C1 fails closed when
  `MXFP4_STREAM` is enabled instead of composing with it. Main's existing
  `fusion_options()`/`experiment_options()` checks can reject an incompatible
  graph-gated switch before the finalist guard runs, still before `Bank`
  allocation.

The control and candidate arms must keep all other settings fixed. The default
off path does not import `finalist_model`, allocate a dispatch object or receipt,
add counters, or change any model/kernel default. The C1 path attaches one
`Dispatch` to an `Ordered` subclass only after admission.

## Bounded dispatch and receipt

`finalist_model.metadata_eligible` admits only one live serial target decode row:
no prefill metadata, no draft/speculation, one sparse request/row, consistent
maximum length within 4096 and one recurrent decode slot. `Dispatch.run` calls
the supplied forward unchanged whenever the input or metadata is ineligible.

Inside an eligible forward, `Dispatch.forward` activates one bounded body,
requires exactly `{"gdp": 32, "score": 8, "mix": 8, "w1": 28, "w2": 28}` calls
and records a receipt with plan identity, expected count, cumulative `steps`,
last calls, `active=false` and `failed=false`. Nested activation or any missing
count fails closed; an exception poisons the dispatch permanently, so later
decode steps raise `restart the engine` instead of retrying after partial cache
writes. Graph capture is not supported (`capture=True` is rejected) because the
issue's C1 setting has graph replay off. Outside an active body, the ordered
subclass delegates projection, GDP window and sparse attention to the unchanged
control path.

## Regenerated offline screen

The old runner pinned source hashes from the parked branch, which no longer
match the `632a74c` base. A new verified offline screen was generated on this
branch after rebasing onto the `632a74c` base (#64/#65/#68/#86/#88–#90), with
the pinned CPU interpreter/compiler environment and
`--verify --radeon --limit 12`. The report remains outside Git at private path
`runs/pr80/screen-pr83-632a74c.json`. Its SHA-256 file digest is
`35dac61d06998c0ec8b03327e1652294efda2072f4a067f9e1e4a85675c56277` and its
canonical JSON digest is
`a7c4ff723f03e2c86200e1482a849336931be2e8ee544bd67b0b8898bd1625c0`. The
previously pinned `runs/pr80/screen-pr83-cd84468.json` (file
`4b3e59aeeb2a61771ce7e95e8e3bb449c314b6bfaf97ef6d5dabf4ecbedf70b0`, canonical
`660983835ef302d98d1c4147b064ed572abf7db3313c6affe31f518c73c3a6ed`), the
earlier `screen-main.json` and the original M2.23 report are untouched.

The new screen records `compile_and_interpret`, `gfx90a`, 6,912 plans, 12 source
hashes and the unchanged C1 plan settings above. The pinned source map is:

```text
models/mistral5_nano/kernel_search.py     90f653aca87420bbfefbd7b4e40602662e624e45bc7fa9ac197c752ea4d50f5d
models/mistral5_nano/search_compile.py   6dc6ddbab6d4185498bdf222685536b688ea11d1594770e3dd02c055f95f05e8
models/mistral5_nano/search_oracle.py    2f54f500f9959e6b6af66055f2108bfe6156cff01f635f010ef367ce5a76202c
models/mistral5_nano/ordered_device.py   2830d1ecaa374d8f3f46b0600c16157d41ed6652fe716d479bad18cfb6f6cf11
models/mistral5_nano/ordered_attention.py ba3ee987009a74ab93541fc59aa96b54e09126b9091678fa42caa8f52a0488db
models/mistral5_nano/ordered_mx.py       04521c933d568461dee801fee2f54987499b23cada47d5110238bd4948b0496a
models/mistral5_nano/candidate.py        749ef50f702675cc1859f9f323dda9572295764a9a32573672b99066fbe1bab1
models/mistral5_nano/nano_study.py       c3e51ff1f1eb869c87e6d2b93ca119b940f4076ec7637afc241cbf974e09a599
kernels/common/mxfp4/weights.py          e4ca811668681378b685fabb1cf54a75747c3f9d54b9bbdf6ea31d710cbb841e
kernels/common/nvfp4/packed_ops.py       2d6e009325fb1a1c2f5a7c0bd0ad30dfc73af48492be569494c144346c8d702e
models/mistral5/mistral5_fast.py         80a9003433cce09033a7dfe214d3e0125305269c3664dc20a80825332bd8f968
models/mistral5/mistral5_ops.py          3f5e39987aebcb297886cf7428f742aa1564dea0fc3e0c1e24feab576a5b6e17
```

`candidate.py` changed in the `632a74c` base from `4fe3db98...` in `cd84468`;
`ordered_mx.py`
remains the #68 version (`04521c93...`) and did not change between `cd84468` and
`632a74c`. `run_finalist_model` pins the new canonical digest and rechecks every
screened source hash before admission. The previous
[22 December](https://github.com/n1024829/vllm-mi250/blob/0b5f4ee884bb2c2ff0f1b7005e290265cb1804b3/docs/research/2026-12-22-nano-finalist-model.md)
and [23 December](https://github.com/n1024829/vllm-mi250/blob/0b5f4ee884bb2c2ff0f1b7005e290265cb1804b3/docs/research/2026-12-23-nano-finalist-screen.md)
notes stay on the parked branch/history. The offline screen alone does not
establish live compilation, memory fit, token parity or throughput on a device;
the MI210 qualification below records those device results for tested head
`a661b9d`.

The pinned screen environment was Python 3.14.10 with torch `2.13.0+rocm10.1.0`
and Triton distribution `3.8.0+git669b31ac.rocm10.1.0`, run on the login host
with at most four logical CPUs at nice 15 and temporary caches outside Git:

```sh
PYTHONPATH=src VLLM_TARGET_DEVICE=cpu VLLM_CDNA2_ENABLE=0 \
ATEN_CPU_CAPABILITY=avx2 \
python -m vllm_cdna2.models.mistral5_nano.kernel_search \
  --verify --radeon --limit 12 \
  > runs/pr80/screen-pr83-632a74c.json
```

The pinned environment first reproduced the superseded `cd84468` report
byte-for-byte (same file and canonical digests above) before generating the
new report.

## C4 handoff and boundaries

C4 stays blocked on [#69](https://github.com/n1024829/vllm-mi250/pull/69)
four-request support. The latest #69 four-slot control handoff is job `12350`
at `10a8f76`/`329e6358` (short four-request controls on one MI210). It is
recorded here only as handoff evidence, not as a C4 finalist result. C4
admission, tests, flags, C4 geometry and C4 claims remain disabled until #69 is
merged/accepted and a separate C4 change rebases on it.

#64, #65, #68, #86 and #88–#90 are merged on the `632a74c` base (current main
is `4cd0b1c` with #82). This C1 change
depends on none of #64's decode experiment modules (`decode_profile.py`,
`nano_evidence.py`, `decode_experiments.py`): the default off path leaves them
untouched, and its flag guards reject the retained `FUSED_ROUTER` switch and
legacy #64 names while enabled so a later composition can be explicit.
`VLLM_CDNA2_NANO_MXFP4_STREAM` from #68 remains mutually exclusive with C1, and
#65's restored prefill defaults remain unchanged (`PREFILL_4K` off by default
and fixed off by the qualification runner).

## Local offline check record · d0372e0 snapshot (26 December 2026)

This section is the `d0372e0` offline-check snapshot, not the latest branch test
count. It used no GPU, Slurm job, Apptainer/SIF build, network build or device
wheel. The offline screen was generated with the pinned CPU interpreter/compiler
environment and `--verify --radeon --limit 12` as recorded above, after
rebasing onto the `632a74c` base. On the login host, with at most four logical
CPUs at nice 15: repo Ruff check and format passed, `.github/hygiene.py`,
`.github/whitespace.py` (pre-commit exclusion for the hash-locked `original.json`)
and `.github/check_imports.py` passed, and `git diff --check` was clean. The
whole CPU tier passed 1,140 tests using an exec wrapper that keeps
`libpython3.11` visible to spawned child tests (invoking the venv interpreter
directly fails the new registry-bootstrap child with a loader error because the
test clears `LD_LIBRARY_PATH`). The whole draft CPU tier passed 555 tests; the
focused new CPU test files passed 68 tests, the focused draft file passed 8
tests and the focused runtime file passed 21 tests. The complete pinned
`runtime_cpu` tier passed 385 tests with `ATEN_CPU_CAPABILITY=avx2`; the host
reports AVX512, and the existing `test_nano_petit` interpreter helper expects
AVX2 otherwise. Draft/runtime checks used preinstalled CPU runtime site packages;
no device compilation, graph capture or MI210 run was performed. Temporary
rootfs and tool caches were kept outside the worktree and removed.

Later repair checks are recorded with the non-result and qualification sections
below: 77 focused runner/model plus 8 draft tests after job `12364`, 91 focused
and 1,163 whole-CPU tests after job `12372`, and 102 focused runner/model tests
after job `12377`; the latest focused runner/model count is 102.

## Failed pre-load attempt · job 12362 (26 December 2026)

**FAILED before model load, non-result.** Slurm job `12362` (the preserved
Slurm files retain the `d0372e0` commit label) failed before model load because
the sbatch working directory was not a git repository:

```text
fatal: not a git repository (or any parent up to mount point /)
Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).
```

No engine or model weights were loaded and no parity, timing or GPU result was
produced. The preserved files remain outside Git at `runs/pr83/attempts/12362/`
(`README.txt`, `slurm-d0372e0-12362.out`, `slurm-d0372e0-12362.err`).

## Failed MI210 attempt · job 12364 (26 December 2026)

**FAILED, non-result.** The first C1 job to load the model, Slurm job `12364`
at commit `d0372e0b227227ac51fb4f1125f3d1ae8ae85178`, ran the `parity-off` arm
first. The
engine started and loaded the four checkpoint shards (53.08 GiB) with the
intended arm flags, then failed on the first short-prompt prefill in
`run_finalist_model.py`:

```text
ValueError: Incomplete finalist evidence step
```

The failure was raised by `Evidence.step` and surfaced by the arm wrapper as
`ValueError: Incomplete arm parity-off`. The summary stopped at `status=failed`,
`stage=parity-off`, with `attempted_order=[parity-off]`, `order=[]` and no
hardware/compiler or arm result. No qualification result, parity result or
timing result was produced.

Cause: in eager async-scheduled prefill, serial `routed` splitting exposed
packed projections with ids shape `(1, 10)` and `Evidence.project` recorded
route rows during prefill (for example 28×6 for a six-token prompt), while
`Evidence.attend` intentionally skipped attention capture when
`batch.is_prefilling` was true. The prefill step therefore contained routes but
no attention and wrongly hit the decode-step completeness check. Async engine
steps can also return no request outputs while model execution occurs.

The evidence wrapper now tracks observed prefill metadata
(`batch.is_prefilling` and GDP `meta.num_prefills`/`num_decodes`) and excludes
prefill steps from route/attention hashing and the evidence step count. Empty
async queue-fill steps that execute no model code are ignored, while any
observed decode step (including partial or empty capture after decode metadata)
still fail-closes unless it has exactly 28 route rows and eight attention
captures. The failed logs and summary remain outside Git at
`runs/pr83/attempts/12364/` (`slurm-d0372e0-12364.out`,
`slurm-d0372e0-12364.err`, `scratch/out/summary.json`, `README.txt`). The
screen digest/source pin is unchanged (the runner is not a screened source),
and earlier reports/digests are preserved. This failed attempt produced no
qualification result; the successful qualification is job `12378` recorded
below.

## Failed MI210 attempt · job 12372 (26 December 2026)

**FAILED, non-result.** The second C1 job to load the model, Slurm job `12372`
at commit `e9935b0b7248861e32bfc286c1d8be9eb25d645e`, ran on `electra025`.
`sacct`
records it started `2026-12-26T12:57:15` and ended `2026-12-26T13:20:57` with
state `FAILED` and exit `1:0`. It again ran `parity-off` first. The engine
started and loaded all four checkpoint shards (53.08 GiB) with the intended
arm flags, passed the five short evidence requests, then failed in the first
long-history comparison at `run_finalist_model.py` line 514:

```text
Traceback (most recent call last):
  File ".../vllm_cdna2/models/mistral5_nano/run_finalist_model.py", line 667, in child
    report = run_engine(
  ...
  File ".../vllm_cdna2/models/mistral5_nano/run_finalist_model.py", line 514, in run_engine
    error = nf.compare({name: row}, {name: reference[name]}, cap=DECISIONS)[name]
  File ".../vllm_cdna2/models/mistral5_nano/nano_full.py", line 42, in compare
    require(set(observed) == set(expected) == set(CASES), "Missing case")
  File ".../vllm_cdna2/models/mistral5_nano/nano_full.py", line 24, in require
    raise ValueError(reason)
ValueError: Missing case
```

The arm wrapper surfaced that failure as `ValueError: Incomplete arm
parity-off` from `spawn_arm`'s `require`. The summary stopped at
`status=failed`, `stage=parity-off`, with
`attempted_order=[parity-off]`, `order=[]`, null hardware/compiler and no arm
result. No qualification result, parity result or timing result was produced.

Cause: `nano_full.compare` requires all five `CASES`, but the runner called it
with a one-case mapping at line 514. The same subset-call defect existed in
the warm timing comparison at line 594. The runner now uses a strict
single-case helper, `compare_case(name, row, ref, cap=DECISIONS)`, that keeps
the exact acceptance checks from `nano_full.compare` for that case: valid
reference token IDs, length and stop/finish rules, exact greedy tokens,
score-list lengths and order, and finite score gaps at or below `ATOL`; it
returns the maximum error. No check was relaxed and no other case is faked.
Regression tests cover acceptance of a valid single case and rejection of
greedy-token, finish, missing/extra/reordered-score and
non-finite/over-limit-score mismatches. No other subset `nf.compare` call
remains. The failed logs and summary remain outside Git at
`runs/pr83/attempts/12372/` (`slurm-e9935b0-12372.out`,
`slurm-e9935b0-12372.err`, `scratch/out/summary.json`, `README.txt`). The
screen digest/source pin is unchanged (the runner is not a screened source),
and earlier reports/digests are preserved. This failed attempt produced no
qualification result; the successful qualification is job `12378` recorded
below.

## Canceled pending C1 submission · job 12377 (26 December 2026)

**CANCELED, non-result.** Slurm job `12377` at commit
`3d1d63df98e510f0ed82b7880c238ce390edba58` was submitted and then canceled
while still pending, before model load and before any arm executed. No engine
or model weights were loaded and no parity, timing, cutoff or GPU result was
produced. The cancel was proactive: `run_finalist_model.py::timed` still
required a nonempty single-row batch from every `engine.step()` call, but vLLM
0.35 default async scheduling's `step_with_batch_queue` can return an empty
batch while filling the queue, and parity/timing arms are not wrapped by
`Evidence` (the same empty-step behavior was already handled in `Evidence` and
`nf.generate`). `timed()` now ignores empty batches while requiring every
nonempty batch to contain exactly one matching row and one output with the
expected prompt and committed prefix, then requiring complete expected tokens,
finish and valid timing samples. No other direct `engine.step()` call in the
runner has the per-step nonempty assumption. The canceled submission's scratch
directory remains outside Git at `runs/pr83/attempts/12377/` (`README.txt`).
The private screen digest/source pin is unchanged
(`runs/pr80/screen-pr83-632a74c.json` file SHA-256
`35dac61d06998c0ec8b03327e1652294efda2072f4a067f9e1e4a85675c56277`, canonical
`a7c4ff723f03e2c86200e1482a849336931be2e8ee544bd67b0b8898bd1625c0`), and
earlier reports/digests are preserved. This canceled submission produced no
qualification result; the successful qualification is job `12378` recorded
below.

After canceled job `12377`, the timed async-batch repair passed repository
Ruff check/format, hygiene, whitespace (with the existing `original.json`
exclusion), import checks and `git diff --check`, plus the focused CPU
runner/model files (102 tests). The private screen report file digest remained
`35dac61d06998c0ec8b03327e1652294efda2072f4a067f9e1e4a85675c56277` with
canonical digest unchanged, and the offline `check` command accepted it.
Temporary caches stayed outside the worktree and were removed. This repair
check is not a device result; job `12378` below qualified this repaired head.

## Qualification inputs and procedure

The qualification needs the private screen report
`runs/pr80/screen-pr83-632a74c.json` (digest above), the staged Nano model
checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision
`734979ee6f2e51b194a223139ce58b00f7a6dde2` with the seven regular files and
generated config described by `tests/fixtures/nano-4k/nano-plan.json`, and a
fresh kit prepared from the tested wheel, plan/original/reference fixtures and
`docs/research/2026-12-19-mi210-records/nano.json`. Keep the checkpoint, kit,
raw evidence and report outside Git.

Run everything offline on the desktop first. Set `REPORT` to the private fresh
screen path and `KIT`/`OUT` to new private directories; no driver, GPU or Slurm
operation is in these commands:

~~~sh
M=vllm_cdna2.models.mistral5_nano
python -m "$M.run_finalist_model" c1 "$REPORT" check
python -m "$M.run_finalist_model" c1 "$REPORT" run "$MODEL" "$KIT" "$MANIFEST_SHA256" "$OUT"
python -m "$M.run_finalist_model" c1 "$REPORT" review "$OUT"
~~~

The runner uses six fresh spawned processes in fixed order `parity-off`,
`parity-c1`, `off-1`, `c1-1`, `c1-2`, `off-2` (AB/BA reversed), each with a
2,400 s per-arm timeout. Each child verifies the kit/manifest, checkpoint and
sealed 64-decision histories, checks one MI210 gfx90a device and the runtime
compiler, loads `q.settings(model, 0)`, requires no decode graph, no observer,
an ordered TP1 candidate target and the arm's exact flags, then resets the
finalist dispatch to fresh state. The fixed arm flags are `4K=1`, `GRAPH_4K=0`,
`PREFILL_4K=0`, `FINALIST=c1`/`off`, fusion/arithmetic/layout/experiment/C4
switches off, with `SINGLE` absent; the host-set `ROCR_VISIBLE_DEVICES` is
preserved.

Parity arms run all five sealed prompts at eight decisions and two clean
64-decision passes, then the 4,088-input/eight-output 4K boundary probe. Every
request resets all 72 caches, checks exact greedy IDs/stops and the 0.10 nat
chosen-token bound against the sealed original/extended references, checks
repeatable long signatures, and requires the selected arm's receipt to add
exactly `length - 1` bounded steps with the fixed call counts while the off arm
has no dispatch receipt. A non-observer evidence wrapper records the exact
28×10 expert route IDs per decode step, the attention-selected IDs, and a
recurrent state digest per request (convolution and 24×64×128 memory slots).
Observed prefill metadata (`batch.is_prefilling` or GDP
`meta.num_prefills`/`num_decodes`) excludes entire prefill steps from route and
attention hashing and from the evidence step count, and async queue-fill steps
with no model execution are ignored. Any observed decode step must still
present exactly 28 route rows and eight attention captures (including when an
async step defers its request outputs); missing or partial decode evidence
fails closed with `Incomplete finalist evidence step`. Parity arms must agree
on all route, attention and recurrent digests. No observer flag is set, so
finalist eligibility is unchanged during timed paths.

Timing arms run a scored parity warm-up for `english` and `code` followed by
three unscored 64-token timing trials per prompt. Each timing request must again
add exactly 63 dispatch steps with exact call counts, and every timed digest,
finish and length must match the sealed long reference. Each arm records its
hardware/compiler/wheel/checkpoint/manifest/identity, tokenizer/input digests,
16 cache clears per parity arm and 8 per timing arm, peak allocated bytes and
the full evidence JSON; `summary.json` records the arm order and `rollback=true`.

`review` is offline and fails closed on missing/duplicate/unknown arm files,
changed summary/order/rollback, mismatched hardware/compiler/wheel/checkpoint/
identity, wrong flags, parity error above 0.10 nat, non-repeatable passes, route/
attention/recurrent drift, wrong 4K boundary, tampered timed outputs, wrong
dispatch chain/calls/steps/failure/active/plan fields, wrong clear counts and
missing trials. It reports medians/ranges for decode tokens/s, TTFT, p95 token
interval, elapsed and batch tokens/s in both orders, per-arm peak memory,
regression warnings and the paired `accept`/`retain-default` decision. On MI210
reserve roughly 180 minutes and one allocation for the six fresh processes.
Job `12378` below ran this procedure with two clean device arms, both launch
orders, reviewed evidence and rollback.

After failed job `12364`, the evidence-wrapper repair passed repository Ruff
check/format, hygiene, whitespace (with the existing `original.json` exclusion),
import checks and `git diff --check`, plus the focused CPU runner/model files
(77 tests) and focused draft CPU model file (8 tests). On host Python 3.11 only
four pure focused runtime cases ran; the remaining focused runtime cases need
the pinned vLLM/Transformers runtime that is not installed on the host
(`ModuleNotFoundError: transformers`). Temporary caches stayed outside the
worktree and were removed. This repair check is not a device result; job
`12378` below qualified this repaired head.

After failed job `12372`, the single-case comparison repair passed repository
Ruff check/format, `.github/hygiene.py`, `.github/whitespace.py` (pre-commit
exclusion for the hash-locked `original.json`) and `.github/check_imports.py`,
plus `git diff --check`. The focused CPU runner/model files passed 91 tests and
the whole CPU tier passed 1,163 tests on host Python 3.11 using an exec wrapper
that restores `libpython3.11` visibility for spawned children. The focused
lazy-import runtime helper case passed; `draft_cpu` and the remaining runtime
cases could not be collected on this host because CPU PyTorch and the pinned
vLLM/Transformers runtime are not installed (`ModuleNotFoundError: torch`).
The private screen report file digest remained
`35dac61d06998c0ec8b03327e1652294efda2072f4a067f9e1e4a85675c56277` with
canonical digest unchanged, and the offline `check` command accepted it.
Temporary caches stayed outside the worktree and were removed. This repair
check is not a device result; job `12378` below qualified this repaired head.

## MI210 qualification · 26 December 2026

**Decision: `accept` C1 as opt-in (`VLLM_CDNA2_NANO_FINALIST=c1`), default
off.** Slurm job `12378` ran on `electra025` (partition MI210, 4 CPUs/1 GPU),
submitted `2026-12-26T13:47:08`, started `14:36:46`, ended `15:22:23`,
`COMPLETED`, exit `0:0`, elapsed `45m37s`. Tested head:
`a661b9d37f02d985a178bae6b40d38fc5a3a6dfe`; cleanup and documentation-only
edits after this head do not change code or results and claim no new GPU result.

Hardware/compiler: one MI210 `gfx90a:sramecc+:xnack-`, torch
`2.13.0+rocm10.1.0`, vLLM `0.35.0+rocm101`, HIP `7.16.26385`, Triton `3.8.0`
(distribution `3.8.0+git669b31ac.rocm10.1.0`).

Identity and inputs:

- Checkpoint revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`; files
  `c51846cb549fbfe78103434dd5c9849c953f19e37b31d64aa87a10043961a5d1`;
  reference `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317`;
  plan `3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d`;
  prompts `076bef3d5b2b8e8dc4bdea0069ae5fcda92d8182fcd36ae2df133698b5b64b63`;
  tokenizer `68ed8d416ebe4318bfa92e258ece5e0167053153f34599ee684d97250a7e5f88`;
  inputs `85ae65aebc68b22179c875924791f67eeeafb767f49925ef91fe975ee9b2ae50`;
  identity `9b870f722a7716b46a7fc4bb697b90d5ab3c346c057f071f24adcb929ee6e7a2`.
- Kit manifest `18dcce8c79b0ff9730c85e3761be7f9a589a3d1119660a7ef84e560e46aa2321`;
  kit wheel `0b5e7275f2bea8887e1519bc603d21172de0070b78e843da8c75eb9194f269bb`;
  SIF build-log wheel `4f8757291d108c7c0a9e83d85111c35d2a73a983932eb46ddbe2a22321549ff0`
  (inside the SIF); SIF SHA-256
  `f39ec14aa19ddc58863bdcaddd85a7b669bae3521ca399c5f0bb93cfa74e2035`
  (removed after recording).
- Screen report `runs/pr80/screen-pr83-632a74c.json`: file SHA-256
  `35dac61d06998c0ec8b03327e1652294efda2072f4a067f9e1e4a85675c56277`,
  canonical digest
  `a7c4ff723f03e2c86200e1482a849336931be2e8ee544bd67b0b8898bd1625c0`.
- Clean review `runs/pr83/review-a661b9d.json` SHA-256
  `7a25acefbc8315a5090de5331f7f4da9a96cdc8c1ef1f8f19aaf36e87a9082af`
  (raw CLI console saved separately).
- Raw arm evidence under
  `runs/pr83/scratch-a661b9d/out/{summary,parity-off,parity-c1,off-1,c1-1,c1-2,off-2}.json`
  with SHA-256: summary
  `ea976303c4aa381c6201edc6bacedc11fc315cc14a923ea7b081a82b09a541be`,
  parity-off `0b6858b5fcf17702997b075411e63ffc2fe325c9325de6c4302ccd592563e579`,
  parity-c1 `c573247f05f728e3c46e409461b36bfd2645a4aa8857c37e8b39dcae3c001745`,
  off-1 `2e5dfd58ed27e75cfa5977c89e5c902898a94f9360120d558223f46ed5903553`,
  c1-1 `cdc16f87da5c03a4f19cedc78cca4497e9448d39e28e95a796e7e9f71390ba21`,
  c1-2 `fcb72d962bc73ea9f6c7fce3b353f320bd40c93ab463185242ecb6e84ed443d0`,
  off-2 `859a8ae5578098c8fc53e608494aa92853125bff03f3312659fc38d356965146`.

Six fresh arms ran in fixed order `parity-off`, `parity-c1`, `off-1`, `c1-1`,
`c1-2`, `off-2`; each parity arm cleared all caches 16 times and each timing arm
8 times. The offline review returned `action=accept` and `warnings=[]`. Parity
covered 640 decisions with maximum error `0.05749177932739258` (below the 0.10
nat bound), long signature
`064e92b8145ba66c8a0cd7803919182e30bb2a119a5dc2263dcb94ec3532d62e` on both
passes, short signature
`717dc0d11bb7e00c1b9fc8a7638780bc9b9c23c4f27cae80decd84fc1baec969` and 4K
boundary digest `670fab971ea71237baf9b2cc39b03eab472cf9f2ee9b42b2e17ced60ce31c853`
with finish `length`, length 8. Evidence routes digest
`3360a493f425e77f21dbc270f55d99db8b40db6ab2d72fb3c6c9ca5a0bc745a6`,
attention digest
`b1eacc0536fc65a9801c9ea61c953b02cd024c48e7fee41c54b4c7adda882f0e`,
672 steps, and all 16 recurrent digests equal between `parity-off` and
`parity-c1` (listed in the raw JSON). Warm parity errors were english
`0.0002472400665283203` and code `0.00021848082542419434`; warm and timed output
digests were english
`d3d193d60b96e500329227d08d6e460eca63b517ca68d9038c6088164b2425f9` and code
`7b7262117374a373b7718374fc84827fe49c88aa171bd9dcd44e29c745cf0f27`, all with
finish `length`, over three timing trials per prompt per arm. C1 dispatch receipt
calls `{gdp: 32, mix: 8, score: 8, w1: 28, w2: 28}` equaled expected, with 672
steps in parity arms and 504 in timing arms, `active=false` and `failed=false`;
off arms recorded no dispatch. Peak allocated bytes were `58,154,992,128` in all
six arms (`delta=0`, `ratio=1.0`).

Timing medians with `[min–max]` over three trials per prompt per arm; ratio is
`c1/off`. For decode and batch tokens/s a ratio above 1 is faster; for TTFT,
p95 token interval and elapsed a ratio below 1 is faster.

**Off-first (`off-1` vs `c1-1`), english:**

| Metric | off median [min–max] | c1 median [min–max] | c1/off |
| --- | --- | --- | ---: |
| Decode tokens/s | 5.769910 [5.765073–5.786283] | 6.094638 [6.062053–6.115849] | 1.056280 |
| TTFT (s) | 0.938369 [0.936566–0.939446] | 0.893098 [0.886642–0.894508] | 0.951756 |
| p95 token interval (s) | 0.177192 [0.177031–0.177707] | 0.167643 [0.167553–0.168228] | 0.946110 |
| Elapsed (s) | 11.857153 [11.824447–11.867389] | 11.231503 [11.187787–11.285661] | 0.947234 |
| Batch tokens/s | 5.397586 [5.392930–5.412515] | 5.698258 [5.670913–5.720523] | 1.055705 |

**Off-first (`off-1` vs `c1-1`), code:**

| Metric | off median [min–max] | c1 median [min–max] | c1/off |
| --- | --- | --- | ---: |
| Decode tokens/s | 5.184807 [5.182628–5.267656] | 6.101752 [6.097853–6.142465] | 1.176852 |
| TTFT (s) | 1.185325 [1.052632–1.191609] | 1.000032 [0.981818–1.000433] | 0.843678 |
| p95 token interval (s) | 0.198287 [0.198067–0.198977] | 0.167837 [0.167645–0.167979] | 0.846432 |
| Elapsed (s) | 13.341385 [13.012488–13.342569] | 11.324977 [11.238328–11.331979] | 0.848861 |
| Batch tokens/s | 4.797103 [4.796678–4.918352] | 5.651225 [5.647734–5.694797] | 1.178050 |

**C1-first (`off-2` vs `c1-2`), english:**

| Metric | off median [min–max] | c1 median [min–max] | c1/off |
| --- | --- | --- | ---: |
| Decode tokens/s | 5.430853 [5.425791–5.431157] | 6.261310 [6.234369–6.313761] | 1.152915 |
| TTFT (s) | 1.002330 [1.001808–1.003164] | 0.854843 [0.853302–0.882968] | 0.852856 |
| p95 token interval (s) | 0.189208 [0.188950–0.189249] | 0.165667 [0.161470–0.166156] | 0.875585 |
| Elapsed (s) | 12.602977 [12.602267–12.613608] | 10.915136 [10.833091–10.988281] | 0.866076 |
| Batch tokens/s | 5.078165 [5.073885–5.078451] | 5.863418 [5.824387–5.907825] | 1.154633 |

**C1-first (`off-2` vs `c1-2`), code:**

| Metric | off median [min–max] | c1 median [min–max] | c1/off |
| --- | --- | --- | ---: |
| Decode tokens/s | 5.422865 [5.421986–5.426576] | 6.219869 [6.140165–6.241745] | 1.146971 |
| TTFT (s) | 1.132942 [1.131539–1.133626] | 0.979728 [0.960687–0.992333] | 0.864765 |
| p95 token interval (s) | 0.189408 [0.189209–0.189803] | 0.166290 [0.165743–0.166368] | 0.877944 |
| Elapsed (s) | 12.749083 [12.743227–12.752369] | 11.121202 [11.054057–11.240081] | 0.872314 |
| Batch tokens/s | 5.019969 [5.018676–5.022276] | 5.754773 [5.693909–5.789730] | 1.146376 |

The closing `off-2` arm reloaded the off control after both candidate orders;
its parity/warm/timed outputs matched the sealed references and it recorded no
dispatch receipt, confirming rollback. The SIF was removed after recording its
digest, and temporary Apptainer sandboxes and run/build caches were removed
outside the worktree; logs, build records, raw evidence and digests remain under
`runs/pr83/`. Non-result attempts `12362` (failed before model load), `12364`,
`12372` and `12377` remain preserved under `runs/pr83/attempts/`.

**Scope and limits.** This qualifies only opt-in C1 on one MI210 with one live
serial ordered target decode row, eager execution (graph off), prefill off, TP1,
speculation off, maximum length 4096 (including the 4,088-input/eight-output
boundary probe), and the recorded english/code warm-up and timing prompts. It
does not change any default or serving configuration; C1 remains mutually
exclusive with decode fusion, the retained router/decode experiment, the MXFP4
stream path and C4 switches. C4 remains blocked/gated on
[#69](https://github.com/n1024829/vllm-mi250/pull/69); the short four-request
control handoff is job `12350` on one MI210 and is handoff evidence only, not a
C4 result. C4 is not qualified. No MTP, TP2, MI250, long-context or
serving-capacity claim is made. This documentation update is docs-only and
claims no new GPU result.

## Rollback

The default is already off. To roll back an isolated experiment, unset
`VLLM_CDNA2_NANO_FINALIST` or set it to `off`, restart the engine with empty
caches and confirm the ordered control outputs and that no finalist dispatch
object/receipt/counter exists. In job `12378` the campaign's closing `off-2` arm
reloaded the off control after both candidate orders; its parity, long and timed
outputs matched the sealed references and it recorded no dispatch receipt,
confirming rollback. No serving configuration, model registration, weight,
precision or proposal logic is changed by this opt-in change.
