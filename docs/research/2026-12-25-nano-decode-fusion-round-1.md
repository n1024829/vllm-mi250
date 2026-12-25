# Nano decode fusion, round one

**Owner: Mobocop.** This is the implementation and qualification record for
the round-one MI210 comparison. The retained implementation contains the
existing #56 convolution/SiLU and gated-RMS switches plus the router fusion
experiment. The rejected stack and writer implementations have been removed.
No final combined qualification is claimed here yet; main will append the
final dated evidence and decision record.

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
| Both off vs router only | Set only `VLLM_CDNA2_NANO_FUSED_ROUTER` | Router selection/gains, dispatch counts and full-step timing |

The runner accepts config lists beginning with the `off` control. The declared
order runs in the first fresh-process half; the reverse order runs in the
second half. Every config therefore has one arm in each order and each arm is
compared with the `off` arm in its own order. The legacy no-option command
remains the paired `off-1, fusion-1, fusion-2, off-2` campaign. Allowed configs
are `off`, `conv`, `rms`, `both` and `router`; `stack`, `writer` and `overlap`
configs are rejected before any arm starts.

Dispatch checks accept partial fusion receipts: `conv` expects
`{conv: 32, rms: 0}`, `rms` expects `{conv: 0, rms: 32}`, and the combined
config expects both. A disabled kernel must stay at zero calls in every
snapshot. Off arms must have no fusion or experiment object, receipt, counter
or kernel. The first request may include warmup/capture inside its replay
window; later requests add `length - 1` graph replays only. Every enabled
feature must compose its replay delta with the graph replay count.

## Retained opt-in router experiment

`VLLM_CDNA2_NANO_FUSED_ROUTER` (M2.58) defaults to unset/`0`, accepts only `0`
or `1`, requires `VLLM_CDNA2_NANO_4K=1` and
`VLLM_CDNA2_NANO_GRAPH_4K=1`, and requires the default Petit/single/expert
layout (`Petit=0/0`, no `VLLM_CDNA2_NANO_SINGLE`, tile 16, reuse off). It is
validated before `Bank.load`. Fusion must be disabled and only this experiment
may be enabled; the fail-closed guard preventing composition with fusion flags
remains until #79 promotion/composition. Disabled paths do not import the
router kernel, allocate router guards or create counters.

The ordered panel gate projection is unchanged. Inside single-row graph
decode, a new Triton kernel replaces the eager SLEEF sigmoid, bias ranking,
stable descending top-10 selection and gain normalisation. It uses the same
SLEEF coefficients and FP32/FP64 intermediates, adds the FP32 bias only for
ranking, breaks ties by the lowest index, folds the gain total as
`(t8 + t9) + t0 + ... + t7`, and divides in FP64 before the FP32 multiply by
`3.16`. The bounded `ExperimentDispatch` guard expects 28 router calls per
graph body. Eager, prefill, multi-row and observer paths use `ordered_route`
unchanged. A failed body poisons the guard and graph; replay or capture failure
never retries eagerly after partial cache writes.

### Retained router MI210 outcome

Job `12282` measured `VLLM_CDNA2_NANO_FUSED_ROUTER` with decode throughput up
11.9–13.1% in both launch orders and on both timing prompts, elapsed time
improved, and identical peak memory. One order-1 code-prompt run showed a tiny
TTFT/prompt-rate warning. The router remains opt-in, default off and retained
for #79 promotion/composition; composition with fusion flags is not
implemented here. The raw run evidence stays private under the qualification
records.

## Rejected and removed experiments

The following implementations and their tests/helpers were removed from the
production code and runner; only this negative record and the runner's
fail-closed config rejection remain. Their raw MI210 evidence is preserved
privately.

- **Stacked GDP projections (`VLLM_CDNA2_NANO_STACK_GDP`, M2.48).** Job
  `12283` measured decode only +1.5–1.7%, but peak memory increased by
  `3,690,987,520` bytes (+6.34%, about 3.44 GiB), order-2 TTFT regressed, and
  the 32 layers added 3.64 GB of resident weights. That memory cost is not
  worth the throughput gain, so the implementation was rejected and removed.
  Sparse-attention projection stacking was also not carried forward.
- **Fused residual writer (`VLLM_CDNA2_NANO_FUSED_WRITER`, M2.58).** Job
  `12282` measured order-1 flat throughput (0.9997–0.9999×) and order-2 only
  +1.4%, while TTFT and elapsed time regressed on both prompts. It was rejected
  and the experiment dispatch branch removed; the default path remains
  `ordered_fp32.write`.
- **Shortcut overlap (`VLLM_CDNA2_NANO_OVERLAP_EXPERTS`, M2.57).** This stays
  deferred and absent: no overlap flag, stream, event or kernel is present.
  The runner rejects an `overlap` config before launching any arm. The bounded
  pass cannot qualify HIP graph capture with a persistent side stream and event
  fork/join on MI210: capture must prove that side-stream work is joined before
  the capture exits, that capture-time allocations stay in the graph memory
  pool without stream-local lifetime errors, and that routed scratch reads and
  writes remain isolated from the main stream. An incorrectly joined side
  stream can let replay finish or free scratch while routed work is pending.
  Those graph/HBM lifetime risks need dedicated device testing before code is
  merged; the flag stays absent rather than shipping dead, unqualified code.

## Exact route and state evidence

Each new-config arm performs a bounded post-timing diagnostic on a fresh graph
with a fresh experiment/fusion guard. The timed graph is captured and replayed
without observation nodes or host callbacks. Before capture the diagnostic
allocates fixed device buffers for the 28 route-ID rows (10 int32 each), the 72
residual states (three BF16 streams of 3,072 values) and the 32 recurrent
layers (three-token BF16 convolution state and 24×64×128 FP32 memory). Inside
the diagnostic graph only device copies are captured; no host synchronisation,
item readback or Python callback runs during timed replays. Recurrent state is
read back from the just-committed cache slot through `index_select` and
Python-indexed views, avoiding tensor-scalar indexing during capture.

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

After timing, each arm profiles one real graph-replayed decode step using
`torch.profiler` (CPU/HIP Kineto) and exports the raw trace only inside a
temporary directory. The profiler adds a live request with a larger output
budget, runs unprofiled prefill/warmup/capture steps, then profiles one
subsequent decode step under `nano/decode_step`; finished is not required on
that step, and cleanup aborts/drains the request fully before the evidence
phase. The parser bounds trace bytes and event/kernel counts, hashes the raw
trace, records the SHA-256 and deletes the trace. If correlation IDs map device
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

Use M2.47 to locate time spent in the full step. Keep the retained router
independent until it matches the ordered control and keep rejected experiments
out of the code. On any future overlap path, read the shortcut before the
residual update and join routed work before adding the shared output. Verify
exact routes, recurrent state, greedy IDs and stops and the 0.10 nat
chosen-token bound on two clean passes.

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
evidence. Run the final config campaign in a fresh output directory:

```sh
python -m scripts.nano_decode_throughput run MODEL KIT MANIFEST_SHA256 OUTDIR \
  --configs off,conv,rms,both,router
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
orders and prompts; otherwise it is `retain-default`. Rejected configs
`stack`, `writer` and `overlap` fail before arm launch. Legacy `review` output
for the original `off/fusion` campaign is unchanged.

Rollback for any experiment is to unset or set its flag to `0`, restart with
clean caches, and verify the control outputs, zero experiment dispatch/kernels
and absence of experiment objects and counters. GPU parity, route/state
evidence, profiles, timing and rollback results remain to be appended by main
after the final MI210 runs; no final combined result is asserted in this
implementation note.

### #69 C4 handoff controls

Job `12272` at `9498a5d` provides C4 controls for #64/follow-up composition
handoff (not new #64 results): `C4_GRAPH`/`C4_EAGER` measured 13.949/13.941
aggregate tokens/s, 3.855/3.888 per-user tokens/s, TTFT 2.010/2.161 s,
54.321 GiB peak, and 63 replays/burst. Simultaneous full 4K histories remain
pending. Keep these as handoff controls only, not as a #64 combined
qualification.
