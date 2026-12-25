# Nano single-request graph-decode throughput path · 25 December 2026

**MI210 qualification complete; both flags remain opt-in and off by default.**
Slurm job `12200` on one MI210 die at clean commit `b0c5c19` measured repeatable
median decode gains of 15.38–16.44% for `english` and `code` in both launch
orders, with exact greedy parity, identical peak memory and zero review warnings.
See the qualification section below.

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

MI210 full-model qualification tested both switches enabled together only.
Individual-switch and combined CPU parity tests exist, but neither
single-switch configuration is MI210 full-model qualified. Both switches remain
default off.

## Graph-only dispatch

The fused kernels are reached only inside a bounded `FusionDispatch` attached to
`Ordered` when at least one switch is enabled. During single-row target-only
graph body warmup and capture, `DecodeGraph` binds the body forward to the
dispatch. Each activation requires exactly 32 convolution and 32 RMS calls (or
zero for a disabled switch), rejects nested activation, and clears `active` in
`finally`. A failure inside the bounded fusion dispatch marks it failed, and any
exception during graph warmup, capture or replay leaves the graph failed so a
partial capture cannot fall back to eager or retry. Replays are counted from
`Replay` call deltas and composed with the dispatch receipt (`warmups`,
`captures`, `replays`, last-bound `calls`, expected flags).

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
by this experiment; the paired MI210 qualification result and identities are
recorded below and privately retained.

## MI210 qualification · 25 December 2026

**Setup and identity.** Slurm job `12200` on `electra019` (`--partition=MI210`,
4 CPUs, 1 GPU) submitted/started 2026-12-25T01:28:39 and ended
2026-12-25T01:48:08, `COMPLETED` with exit `0:0` in 00:19:29. It tested a clean
checkout at commit/head `b0c5c19ed82dbffa56601e91598b814184cb5e42`. Hardware was
one AMD Instinct MI210 (`gfx90a:sramecc+:xnack-`, count 1), with torch
`2.13.0+rocm10.1.0`, vLLM `0.35.0+rocm101`, HIP `7.16.26385`, Triton `3.8.0`
(distribution `3.8.0+git669b31ac.rocm10.1.0`). Checkpoint revision was
`734979ee6f2e51b194a223139ce58b00f7a6dde2`; sealed reference SHA-256 was
`da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317`,
checkpoint files digest was
`c51846cb549fbfe78103434dd5c9849c953f19e37b31d64aa87a10043961a5d1`, and identity
digest was `9b870f722a7716b46a7fc4bb697b90d5ab3c346c057f071f24adcb929ee6e7a2`.
SIF SHA-256 was
`13b569bef5c67e98a13cbd1ac8fb60ad7078234a0403f03f1dc6ca95e263e663` (built from
`b0c5c19`); SIF build-log wheel SHA-256 was
`74c605e4245949b7d3ee6298348515bc8a6cdfa63b301f3e7c7214cdb2ab6ab6`, kit wheel
SHA-256 was `7e9a2615df1b9ef0565b69fae4d8650290193ddac6c161a56652ce913c052d8a`,
and kit manifest SHA-256 was
`c9c43dee2938c4bc21e818806147bfeecf059d8974c5f33c6becb97ee3f13be3`. Both wheel
archives were 677,770 bytes built from `b0c5c19`; the build-log and kit wheel
hashes differ only in archive/build metadata, and `run_4k.verify_wheel` verified
the installed package files byte-match the kit wheel. Both hashes are recorded.
The review JSON binds the wheel, manifest, identity and arm evidence; the tested
revision, SIF, job ID and dates are recorded in the Slurm logs and this note.
Private artifacts remained under `runs/pr56/`; review JSON
`runs/pr56/review-b0c5c19.json` SHA-256 was
`a54ba548803ca1d2eeeaed02899c28a3e4bce35768cb4fa4d7830e0f4a9e30e6`, summary
SHA-256 was
`81762beb483d39586f4e50d27fceeb7412aba6d39f966be2cb7290ff56cf1706`, and arm JSON
SHA-256 prefixes were `off-1 ffab6d4b`, `off-2 26a3a8a0`, `fusion-1 ea3445a9`
and `fusion-2 5ad6bc84`.

**Failed attempt (non-result).** Earlier job `12199` on `electra019` was
submitted 2026-12-25T00:57:17, started 2026-12-25T00:57:18 and ended
2026-12-25T01:14:27, with `FAILED` exit `1:0` and elapsed 17:09. Arm
`off-1` failed after engine load at the runner's first-request graph replay-delta
gate because of an incorrect assumption about startup/warmup state. It is not a
result; its partial evidence is preserved privately under
`runs/pr56/attempts/12199/`. Commit `b0c5c19` fixed this by resetting
decode-graph/fusion state after engine load and accepting valid first-request
prewarm variants while keeping later dispatch gates strict.

**Offline review, parity and dispatch.** Offline
`python -m scripts.nano_decode_throughput review "$STUDY"` returned
`action: accept` with zero warnings; all hard gates passed. All four arms passed
all five cases at eight decisions and two clean 64-decision passes with
identical signature
`064e92b8145ba66c8a0cd7803919182e30bb2a119a5dc2263dcb94ec3532d62e`, exact greedy
tokens and finishes, and maximum chosen-token score error `0.05749177932739258`
nat (<0.10). The 64-decision per-case errors were code `0.000218`, english
`0.000247`, french `0.000233`, json `0.000257` and maths `0.000284`; the
short/prefix peaks were json `0.0575` and maths `0.0443`. Each arm completed 21
cache clears (15 parity and 6 timing). Fusion arms recorded `warmups=1`,
`captures=1`, `calls={conv:32,rms:32}`, 1042 graph replays and 1042 fusion
replays; off arms recorded no fusion dispatch and zero fusion calls. First
requests (length 8) added 6 graph replays; later requests added `length - 1`.
Each arm completed 15 parity requests and 6 timed trials.

**Timing.** Three unscored 64-token trials per prompt followed parity, with the
cache cleared before each trial. Tables give median and range in the units shown.

Order off-first `[off-1, fusion-1]`:

| Prompt | Decode tok/s off | Decode tok/s fusion | Fusion/off | TTFT s off | TTFT s fusion | Prompt tok/s off | Prompt tok/s fusion | Elapsed s off | Elapsed s fusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| english | 13.2574 (13.2555–13.2599) | 15.2958 (15.2919–15.2971) | 1.1538× | 0.8144 (0.8140–0.8170) | 0.8102 (0.8089–0.8105) | 7.3670 (7.3439–7.3712) | 7.4053 (7.4027–7.4179) | 5.5672 (5.5652–5.5691) | 4.9287 (4.9277–4.9304) |
| code | 13.2559 (13.2524–13.2563) | 15.2954 (15.2953–15.2955) | 1.1539× | 0.9390 (0.9385–0.9400) | 0.9322 (0.9307–0.9349) | 7.4546 (7.4467–7.4587) | 7.5092 (7.4873–7.5214) | 5.6924 (5.6915–5.6927) | 5.0512 (5.0496–5.0538) |

Order fusion-first `[fusion-2, off-2]`:

| Prompt | Decode tok/s off | Decode tok/s fusion | Fusion/off | TTFT s off | TTFT s fusion | Prompt tok/s off | Prompt tok/s fusion | Elapsed s off | Elapsed s fusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| english | 13.2418 (13.2399–13.2427) | 15.4194 (15.4175–15.4208) | 1.1644× | 0.7991 (0.7988–0.8008) | 0.7741 (0.7736–0.7742) | 7.5088 (7.4925–7.5113) | 7.7508 (7.7499–7.7556) | 5.5575 (5.5562–5.5585) | 4.8599 (4.8591–4.8605) |
| code | 13.2420 (13.2404–13.2438) | 15.4166 (15.4163–15.4174) | 1.1642× | 0.9182 (0.9179–0.9189) | 0.8938 (0.8897–0.8972) | 7.6234 (7.6178–7.6258) | 7.8316 (7.8025–7.8674) | 5.6762 (5.6752–5.6765) | 4.9802 (4.9763–4.9838) |

Peak allocated memory was identical in all four arms:
`58,238,894,592` bytes (54.239 GiB). The review reported no TTFT, prompt-rate,
elapsed or peak-memory regression warnings; its warning list was empty.

**Result: repeatable decode gain; keep opt-in and default off.** Median decode
throughput improved by 15.38–16.44% on `english` and `code` in both launch orders
(1.1538–1.1644×), with non-overlapping ranges. Both flags remain opt-in and unset
by default; no serving configuration, model registration or production default
changed. Build logs, evidence, hashes and kit-build records were retained
privately. The temporary SIF, sandbox, caches and tokenizer hardlink directory
were removed after qualification; the image remains rebuildable from `b0c5c19`.

**Scope limits and rollback.** This result covers single-request short-prompt
graph decode on one MI210 die only; it does not qualify long context, TP2,
serving capacity or other workloads. It makes no MI250 claim, and MI250
repetition remains separate. Roll back by unsetting
`VLLM_CDNA2_NANO_CONV_SILU` and `VLLM_CDNA2_NANO_GATED_RMS` (or setting both to
`0`), restarting with clean caches, and verifying the control output and no fusion
dispatch or kernels.
