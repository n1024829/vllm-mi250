# Nano single-request graph-decode throughput path · 25 December 2026

**Draft, CPU integration only.** No GPU result, job ID, commit SHA or wheel hash
is recorded here yet. The main operator appends the paired MI210 result after
qualification.

## Provenance and scope

This path ports the M2.11 ordered GDP fusion from
`origin/perf/m2.11-nano-conv-silu` (commit `5313847`) to the current ordered
target rather than reopening the C1 finalist search. The kernels keep the M2.11
SLEEF coefficients and licence, the ordered four-tap convolution plus vector
SiLU, the independently gated ordered 64-wide RMS, and the existing
`ordered_device.OPTS` / `_sum_lanes` contracts. The C1 finalist candidates are
not included.

Scope is limited to one MI210 gfx90a, TP1, single-request graph decode on the
English and code timing prompts. There is no MI250 claim, no serving or default
model change, and no prefill or speculative speedup claim.

## Opt-in contract

Both switches default to unset/`0` and accept only `0` or `1`:

- `VLLM_CDNA2_NANO_CONV_SILU`: fuse the ordered four-tap convolution and SiLU
  into one Triton launch.
- `VLLM_CDNA2_NANO_GATED_RMS`: fuse the BF16 gate lookup, readout product,
  ordered hidden RMS and norm weight into one Triton launch.

Setting either switch to `1` requires `VLLM_CDNA2_NANO_4K=1`,
`VLLM_CDNA2_NANO_GRAPH_4K=1`, and the default Petit, single-row and expert
layout (`Petit=0/0`, no `VLLM_CDNA2_NANO_SINGLE`, expert tile `16`, reuse off).
Invalid values or incompatible combinations fail before/at ordered target
construction. Flags off preserves the existing control arithmetic, prefill,
eager and speculation paths.

## Graph-only dispatch

The fused kernels are reached only inside a bounded `FusionDispatch` attached to
`Ordered` when at least one switch is enabled. During single-row target-only
graph body warmup and capture, `DecodeGraph` binds the body forward to the
dispatch. Each activation requires exactly 32 convolution and 32 RMS calls (or
zero for a disabled switch), rejects nested activation, clears `active` in
`finally`, and marks the dispatch and graph failed on any count or runtime
failure so a partial capture cannot fall back to eager or retry. Replays are
counted from `Replay` call deltas and composed with the dispatch receipt
(`warmups`, `captures`, `replays`, last-bound `calls`, expected flags).

Prefill, multi-row, eager, observer, draft and unsupported-metadata paths never
activate the dispatch and stay on the control path. Off arms create no dispatch
object or fusion counters and never import or launch the fused kernels. No
global model or kernel replacement is added.

## Qualification procedure

`python -m scripts.nano_decode_throughput run MODEL KIT MANIFEST_SHA256 OUTDIR`
is a bounded controller that starts a fresh process per arm in ABBA order
`off-1`, `fusion-1`, `fusion-2`, `off-2` (per-arm timeout 1200 s). Each child
verifies the kit and manifest with `run_4k.verify`, checkpoint and inputs with
`q.worker_inputs`, one MI210 gfx90a device (`worker.check_environment` plus
name/device count), loads `LLM(**q.settings(model, 0))` with graph-only flags
(`4K=1`, `GRAPH_4K=1`, `PREFILL_4K=0`, both fusion flags `0` or `1`, and
`run_4k.ENV` bases), and checks the target is the ordered TP1 candidate with a
single-row decode graph, no observer, no prefill and no draft. Before `ready` and
parity, the arm process invalidates the decode graph, zeroes its replay counter,
and replaces any loaded fusion dispatch with a fresh `FusionDispatch` (or
verifies off arms have none), so vLLM engine-startup warmup/capture state is
excluded from dispatch evidence and the graph is recreated cleanly in the same
arm process.

Parity runs first. Every case resets the cache first: all five cases at eight
decisions are compared with the sealed original baseline; all five at 64
decisions are run twice and compared with the extended reference and the
original prefixes. Greedy tokens/finish must match, every chosen-token score
error must be at most 0.10 nat, and both 64-decision passes must have identical
signatures. Each request records graph replay count and fusion receipt before
and after. Before the first decode request, fusion warmup/capture state may be
`(0,0)`, `(1,0)` or `(1,1)` with calls zero only when not yet warmed; after the
first request warmups and captures must both be `1` with 32 calls for each
enabled kernel. The first request may add `length - 2` graph replays (warmup
occurs within the request) or `length - 1` (already pre-warmed/captured), and
fusion replay deltas always match graph deltas and compose to the absolute
graph replay count. Every later request and timed trial must add exactly
`length - 1` graph replays and fusion replays with no new warmup or capture.
Off arms must show no fusion dispatch.

After parity, three unscored 64-token trials each for `english` and `code`
(reset before each) record `ttft`, `prompt_tps`, `elapsed`, `decode_tps`,
dispatch before/after, exact output digest/finish, and per-arm peak allocated
bytes. Each arm result and `summary.json` are saved incrementally; missing
evidence, mismatch, crash or timeout stops the run. Child environments preserve a
host-set `ROCR_VISIBLE_DEVICES` (defaulting to `0` only when absent) so Slurm
GPU allocation visibility is retained while `worker.check_environment` still
requires exactly one gfx90a device.

`python -m scripts.nano_decode_throughput review OUTDIR` is offline and imports
no GPU/vLLM runtime. It fails closed on missing/duplicate arms, mismatched
identity/hardware/compiler/wheel/checkpoint, wrong flags or dispatch, parity
errors above 0.10 nat, non-repeatable passes, mismatched/tampered timed outputs,
or missing timings/clears. It recomputes per-order medians and min-max ranges
from raw trials and reports fusion/off speedups, deltas, per-arm and per-order
peak memory, and warnings for TTFT, prompt-rate, elapsed or peak-memory
regressions. The action is `accept` when the fusion `decode_tps` median is
strictly higher in both launch orders for both prompts and all hard validation
gates pass; regression warnings are still reported but do not override a
repeatable decode gain. It is `retain-default` when the repeatable decode-gain
condition does not hold.

## Rollback

Unset both fusion flags (or set them to `0`), restart with clean caches, and
confirm the control output and that no fusion dispatch object or counters exist
and no fused kernels run. No serving configuration or model default is changed
by this experiment; qualification results and the exact tested wheel/checkpoint
identity are appended privately by the operator after the paired MI210 run.
