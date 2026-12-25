# M2.26 · Nano finalist kernels in the ordered full model · 25 December 2026

**Status: implementation and offline protocol only. No GPU, MI210, Slurm or
full-model result is claimed here.** This draft implements the C1 initial scope
for [#80](https://github.com/n1024829/vllm-mi250/issues/80). The final C1
qualification run and the C4 comparison remain for main after review.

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
the eager forward guard.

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
  (`MXFP4_FP16=0`, `MXFP4_INT8=0`), and no conflict with the unmerged decode
  experiment switches (`STACK_GDP`, `FUSED_ROUTER`, `FUSED_WRITER`,
  `OVERLAP_EXPERTS` from #64), the MXFP4 streaming path (`MXFP4_STREAM`, now on
  main from #68) or four-request flags (`C4`, `C4_EAGER`, `C4_GRAPH` from #69).
  These guards read only environment variables and import no unmerged module;
  C1 fails closed when `MXFP4_STREAM` is enabled instead of composing with it.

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
match current `main`. A new verified offline screen was generated on this branch
after rebasing onto main `cd84468` (#68), with the pinned interpreter/compiler
environment and `--verify --radeon --limit 12`. The report remains outside Git
at private path `runs/pr80/screen-pr83-cd84468.json`. Its SHA-256 file digest is
`4b3e59aeeb2a61771ce7e95e8e3bb449c314b6bfaf97ef6d5dabf4ecbedf70b0` and its
canonical JSON digest is
`660983835ef302d98d1c4147b064ed572abf7db3313c6affe31f518c73c3a6ed`. The
pre-rebase screen digest is superseded because #68 changed the screened
`candidate.py` and `ordered_mx.py` sources.
It records `compile_and_interpret`, `gfx90a`, 6,912 plans, 12 source hashes and
the unchanged C1 plan settings above. `run_finalist_model` pins this new digest
and rechecks every screened source hash before admission; the original M2.23
report and this branch's predecessor reports remain untouched. The previous
[22 December](https://github.com/n1024829/vllm-mi250/blob/0b5f4ee884bb2c2ff0f1b7005e290265cb1804b3/docs/research/2026-12-22-nano-finalist-model.md)
and [23 December](https://github.com/n1024829/vllm-mi250/blob/0b5f4ee884bb2c2ff0f1b7005e290265cb1804b3/docs/research/2026-12-23-nano-finalist-screen.md)
notes stay on the parked branch/history. The new screen does not establish live
compilation, memory fit, token parity or throughput on a device.

## C4 handoff and boundaries

C4 stays blocked on [#69](https://github.com/n1024829/vllm-mi250/pull/69)
four-request support. The controller handoff now includes short four-request
graph-replay controls in the [four-request protocol and
controls](https://github.com/n1024829/vllm-mi250/blob/963ba8762a/docs/research/2026-12-25-nano-concurrency.md):
PR #69 comment `8076490952`, job `12272` at commit `9498a5d`/`963ba87`, with
`VLLM_CDNA2_NANO_C4_EAGER=1`, `VLLM_CDNA2_NANO_C4_GRAPH=1` and
`VLLM_CDNA2_NANO_GRAPH_4K=1`. Each measured burst replayed all 63 decode steps;
forward/reverse aggregates were 13.9494/13.9409 output tokens/s, per-user
3.8548/3.8883 tokens/s, host TTFT 2.0099/2.1610 s and peak allocated memory
54.321 GiB. These are short 4K controls; simultaneous full-length 4K histories
remain pending. They are recorded here only as handoff evidence, not as a C4
finalist result. C4 admission, tests, flags, C4 geometry and C4 claims remain
disabled until #69 is merged/accepted and a separate C4 change rebases on it.

#64/#65 remain separate branches; #68 is now on main and its `MXFP4_STREAM`
switch remains mutually exclusive with C1. This C1 change depends on none of
#64's unmerged files (`decode_profile.py`, `nano_evidence.py`,
`decode_experiments.py` and helper modules included), and its flag guards reject
their switches while they are enabled so a later rebase can compose the
dispatch guard/receipt pattern explicitly.

## Local offline check record · 25 December 2026

No GPU, Slurm job, Apptainer/SIF build or device wheel was used. The offline
screen was generated with the pinned CPU interpreter/compiler environment and
`--verify --radeon --limit 12` as recorded above, and regenerated after rebasing onto main `cd84468` (#68). On
the login host, with at most four logical CPUs at nice 15: repo Ruff check and
format passed, `.github/hygiene.py`, `.github/whitespace.py` (pre-commit
exclusion for the hash-locked `original.json`) and `.github/check_imports.py`
passed. The CPU tier passed 1043 tests; the draft CPU tier passed 540 tests.
The focused new `runtime_cpu` file passed 21 tests. The complete pinned
`runtime_cpu` tier passed 371 tests and had two failures in
`test_nano_experts.py::test_layout_conflict_before_bank_construction`
(`flags4-default Petit`, `flags9-fusion`) with `ATEN_CPU_CAPABILITY=avx2`;
both failures reproduce unchanged on clean `origin/main` `cd84468` because
`expert_layout`/the graph replay gate raise before #68's stream check in those
two cases. The local host reports AVX512, so without that variable the existing
`test_nano_petit` interpreter helper rejects the non-AVX2 capability; the new
finalist tests do not depend on that host capability. Draft/runtime checks used
preinstalled CPU runtime site packages; no device compilation, graph capture or
MI210 run was performed.

## Qualification procedure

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
recurrent state digest per request (convolution and 24×64×128 memory slots);
parity arms must agree on all route, attention and recurrent digests. No
observer flag is set, so finalist eligibility is unchanged during timed paths.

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
Do not call this qualified until two clean device arms, both launch orders,
reviewed evidence and rollback are recorded by main.

## Rollback

The default is already off. To roll back an isolated experiment, unset
`VLLM_CDNA2_NANO_FINALIST` or set it to `off`, restart the engine with empty caches and confirm the ordered control outputs and
that no finalist dispatch object/receipt/counter exists. The campaign's closing
`off-2` arm reloads the off control after both candidate orders; reviewer
requires its parity/long outputs and no dispatch before reporting rollback. No
serving configuration, model registration, weight, precision or proposal logic
is changed by this draft.
