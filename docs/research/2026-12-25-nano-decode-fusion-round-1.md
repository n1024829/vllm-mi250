# Nano decode fusion, round one

**Owner: Mobocop.** This is the protocol and implementation record for the
next MI210 comparison. No GPU timing, hashes or job result is claimed here yet.
The question remains which reductions in kernel launches actually shorten one
generated token.

## Controls

Start from [job 12200](2026-12-25-nano-decode-throughput.md) and its paired
runner. That result covers the two switches together on short English and code
prompts. Retain the same TP1 ordered graph, default expert layout, single live
request, speculation off and cleared caches. Reproduce the combined result on
the current build before attributing any effect to one switch.

| Comparison | Change in the candidate | What to inspect |
|---|---|---|
| Both off vs both on | Existing convolution/SiLU and gated RMS | Dispatch counts and repeatability of the combined result |
| Both off vs convolution only | Set only `VLLM_CDNA2_NANO_CONV_SILU` | Convolution history, BF16 rounding and launch count |
| Both off vs RMS only | Set only `VLLM_CDNA2_NANO_GATED_RMS` | Recurrent readout and gated normalisation |
| Best passing control vs one new experiment | Projection stacking, shortcut overlap or router fusion, one per comparison | Device time saved, serial gaps, stream joins and scratch lifetime |

The runner now accepts arbitrary config lists beginning with the `off` control.
The declared order runs in the first fresh-process half; the reverse order runs
in the second half. Every config therefore has one arm in each order and each
arm is compared with the `off` arm in its own order. The legacy no-option
command remains the paired `off-1, fusion-1, fusion-2, off-2` campaign.

Dispatch checks accept partial fusion receipts: `conv` expects
`{conv: 32, rms: 0}`, `rms` expects `{conv: 0, rms: 32}`, and the combined
config expects both. A disabled kernel must stay at zero calls in every
snapshot. Off arms must have no fusion or experiment object, receipt, counter
or kernel. The first request may include warmup/capture inside its replay
window; later requests add `length - 1` graph replays only. Every enabled
feature must compose its replay delta with the graph replay count.

## New opt-in experiments

All switches below default to unset/`0`, accept only `0` or `1`, require
`VLLM_CDNA2_NANO_4K=1` and `VLLM_CDNA2_NANO_GRAPH_4K=1`, and require the
default Petit/single/expert layout (`Petit=0/0`, no `VLLM_CDNA2_NANO_SINGLE`,
tile 16, reuse off). They are validated before `Bank.load`. They require fusion
off and only one experiment flag enabled at a time; combinations are rejected
until individual qualification. Disabled paths do not import the experiment
kernels, allocate their buffers or create their guards.

- `VLLM_CDNA2_NANO_STACK_GDP` (M2.48). On target construction, for each of the
  32 GDP layers, concatenate the BF16 `wq`, `wk`, `wv`, `w_beta`, `w_decay` and
  `wo_gate` weight rows in that order (18,528 rows). During single-row graph
  body warmup/capture, `Tables.window` makes one `ordered_mv.project` launch per
  GDP layer and slices the BF16 output back to the original six shapes. Each
  row keeps the same eight-lane FP32 reduction order and FP32-to-BF16 cast;
  the 32 stack calls per body are counted by the shared experiment guard.
  Prefill, multi-row, eager and observer paths fall back to the original six
  projections. The stack adds 18,528 × 3,072 × 2 = 113,839,104 bytes
  (~108.6 MiB) per layer; all 32 resident layers total 3,642,851,328 bytes
  (~3.39 GiB). The receipt records the per-layer bytes, total bytes and peak
  allocation at preparation so the MI210 run can report the real HBM cost.
  Sparse-attention projection stacking is not changed in this pass: its inputs
  include separately quantised MX panels, normalisation/query paths and a
  different panel/reduction layout, so combining it here would not isolate the
  GDP arithmetic and would expand the memory/layout scope.
- `VLLM_CDNA2_NANO_FUSED_ROUTER` (M2.58). The ordered panel gate projection is
  unchanged. Inside single-row graph decode, a new Triton kernel replaces the
  eager SLEEF sigmoid, bias ranking, stable descending top-10 selection and
  gain normalisation. It uses the same SLEEF coefficients and FP32/FP64
  intermediates, adds the FP32 bias only for ranking, breaks ties by the lowest
  index, folds the gain total as `(t8 + t9) + t0 + ... + t7`, and divides in
  FP64 before the FP32 multiply by `3.16`. The guard expects 28 calls per body.
  Eager, prefill, multi-row and observer paths use `ordered_route` unchanged.
- `VLLM_CDNA2_NANO_FUSED_WRITER` (M2.58). Inside single-row graph decode, the
  existing `ordered_writer.residual_write` kernel is used for the three-stream
  residual update instead of `ordered_fp32.write`. It preserves the separate
  FP32 multiply and add per stream followed by one BF16 round (no in-place
  update). The guard expects 72 writes per body. Off and fallback paths create
  no writer guard or fused-writer counter and use `ordered_fp32.write`.

The single graph-body guard is `ExperimentDispatch` in
`decode_experiments.py`. `DecodeGraph` composes it with the existing
`FusionDispatch` without changing the #56 receipt schema, validation or tests.
A failed body poisons both guards and the graph; replay or capture failure never
retries eagerly after partial cache writes.

### M2.57 overlap deferred

`VLLM_CDNA2_NANO_OVERLAP_EXPERTS` is not implemented and no overlap flag, stream,
event or kernel is present in this branch. The runner rejects an `overlap`
config before launching any arm. The bounded pass cannot qualify HIP graph
capture with a persistent side stream and event fork/join on MI210: capture
must prove that side-stream work is joined before the capture exits, that
allocations during capture use the graph memory pool without stream-local
lifetime errors, and that the routed branch's scratch and weight/activation
reads stay isolated from the main stream. An incorrectly joined side stream can
also let the graph replay finish or free scratch while routed work is still
pending. Those graph/HBM lifetime risks need dedicated device testing before
code is merged; the flag stays absent rather than shipping dead, unqualified
code. The existing pinned overlap note and upstream proposal remain the
reference design.

## Exact route and state evidence

Each new-config arm performs a bounded post-timing diagnostic on a fresh graph
with a fresh experiment/fusion guard. The timed graph is captured and replayed
without observation nodes or host callbacks. Before capture the diagnostic
allocates fixed device buffers for the 28 route-ID rows (10 int32 each), the 72
residual states (three BF16 streams of 3,072 values) and the 32 recurrent
layers (three-token BF16 convolution state and 24×64×128 FP32 memory). Inside
the diagnostic graph only device copies are captured; no host synchronisation,
item readback or Python callback runs during timed replays.

After each diagnostic decode step the committed route rows are copied to the
host and recorded exactly, and the first and final recurrent/residual states
are hashed. The 15 requests repeat the five sealed prompts at eight decisions
and two 64-decision passes, clearing the 72 cache objects before each request.
Slot identities are recorded every step; requests after a clear record the
reused recurrent slot IDs. The diagnostic checks each output digest, finish and
length against the already validated parity result. Review recomputes route
digests, requires both first and final state/residual digests, validates
first/final/used/reused slot coverage, and requires exact equality of route IDs
and state/residual digests across all arms. Missing or mismatched evidence
fails closed. This diagnostic scope is separate from the timed graph; it
validates exact ordered arithmetic across arms and passes, not an additional
speed claim.

## M2.47 post-timing profile summary

After timing, each arm profiles one decoded step using `torch.profiler`
(CPU/HIP Kineto) and exports the raw trace only inside a temporary directory.
The parser bounds trace bytes and event/kernel counts, hashes the raw trace,
records the SHA-256 and deletes the trace. If correlation IDs map device
kernels to a graph launch, groups are reported from that mapping; when
correlation is absent the summary uses the `graph-fallback` group without
failing. The compact summary records kernel events, interval-union busy time,
kernel span, uncovered time, total and top gap rows, host step time, family
buckets, launch groups and top kernels by duration. A missing HIP activity
source, parser error or oversized trace marks the profile
`{"available": false, "reason": ...}`; no timing fields are retained and it is
never silently used as timing evidence. Raw traces are not kept in the
evidence directory.

## Decision

Use M2.47 to locate time spent in the full step. Keep M2.48, M2.57 and M2.58
independent until each matches the ordered control. On the overlap path, read
the shortcut before the residual update and join routed work before adding the
shared output. Verify exact routes, recurrent state, greedy IDs and stops and
the 0.10 nat chosen-token bound on two clean passes.

Measure fresh processes in both orders through MI210 Slurm. Report three
unprofiled 64-output trials per prompt and arm, median and range, time to first
token, output tokens/s and peak allocation. Recheck the selected combination
against both the original and best single change. Clear all flags and reload to
prove rollback. Record rejected experiments and remove unused implementations.
Keep four-user claims separate until M2.53 passes.

## Qualification procedure (main builds and runs on MI210)

The existing strict parity gates remain: five sealed prompts at eight decisions
and two clean 64-decision passes with identical signatures, exact greedy
tokens/finish, at most 0.10 nat per chosen token, 21 cache clears, exact
dispatch coverage, and matching wheel/checkpoint/identity/hardware/compiler
evidence. Run one bounded campaign per config group in a fresh output
directory:

```sh
python -m scripts.nano_decode_throughput run MODEL KIT MANIFEST_SHA256 OUTDIR \
  --configs off,conv,rms,both
python -m scripts.nano_decode_throughput run MODEL KIT MANIFEST_SHA256 OUTDIR \
  --configs off,stack,router,writer
python -m scripts.nano_decode_throughput review OUTDIR
```

Each config starts a fresh child process in the declared order and then in
reverse order, with a per-arm timeout (default 1200 s, optional `--timeout`).
`summary.json` lists the expected arms and both orders; review validates those
arms and fails on missing, duplicate, mismatched or tampered evidence. The
review reports separate per-order and per-config statistics and verdicts
against that order's `off` control, including warnings for TTFT, prompt-rate,
elapsed-time and peak-memory regressions. The overall action is `accept` only
when every non-off config has strictly higher median decode throughput in both
orders and prompts; otherwise it is `retain-default`. Legacy `review` output
for the original `off/fusion` campaign is unchanged.

Rollback for any experiment is to unset or set its flag to `0`, restart with
clean caches, and verify the control outputs, zero experiment dispatch/kernels
and absence of experiment objects and counters. GPU parity, route/state
evidence, profiles, timing and rollback results remain to be appended by main
after the MI210 runs; no result is asserted in this implementation note.
