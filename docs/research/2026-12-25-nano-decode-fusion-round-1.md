# Nano decode fusion, round one

**Owner: Mobocop.** This is the implementation and qualification record for
the round-one MI210 comparison. The retained implementation contains the
existing #56 convolution/SiLU and gated-RMS switches plus the router fusion
experiment. The rejected stack and writer implementations have been removed.
Final MI210 qualification for commit `bf4e94a` (job `12306`, 2026-12-26) is
recorded below: `conv`, `rms`, `both` and the opt-in `router` all passed parity
and improved decode throughput in both launch orders and both timing prompts
with identical peak memory. Decision: retain `conv`, `rms` and `both`, keep
`router` opt-in with default `0`, and keep stack/writer removed.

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

Job `12282` (2026-12-25, head `1018a4b`) measured
`VLLM_CDNA2_NANO_FUSED_ROUTER` with decode throughput up 11.9–13.0% in both
launch orders and on both timing prompts, elapsed time improved, and identical
peak memory. The router verdict was `accept` in both orders; one order-1
code-prompt run showed a tiny TTFT/prompt-rate warning. Final qualification at
`bf4e94a` (job `12306`) confirmed +11.7–13.2% decode throughput in both orders
and both prompts with no warnings. The router remains opt-in, default off and
retained for #79 promotion/composition; composition with fusion flags is not
implemented here. Raw run evidence for both jobs stays private under the
qualification records.

## Rejected and removed experiments

The following implementations and their tests/helpers were removed from the
production code and runner; only this negative record and the runner's
fail-closed config rejection remain. Their raw MI210 evidence is preserved
privately.

- **Stacked GDP projections (`VLLM_CDNA2_NANO_STACK_GDP`, M2.48).** Job
  `12283` (2026-12-25, head `1018a4b`) measured decode only +1.5–1.7%, but peak
  memory increased from `58,238,894,592` to `61,929,882,112` bytes by
  `3,690,987,520` bytes (+6.34%, about 3.44 GiB), order-2 TTFT and prompt rate
  regressed, and the 32 layers added 3.64 GB of resident weights. That memory
  cost is not worth the throughput gain, so the implementation was rejected
  and removed. Sparse-attention projection stacking was also not carried
  forward.
- **Fused residual writer (`VLLM_CDNA2_NANO_FUSED_WRITER`, M2.58).** Job
  `12282` (2026-12-25, head `1018a4b`) measured order-1 flat throughput
  (0.9997–0.9999×) and order-2 only +1.4%, while TTFT, prompt rate and elapsed
  time regressed on both prompts in order 2. It was rejected and the
  experiment dispatch branch removed; the default path remains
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

## Final MI210 qualification (2026-12-26, job 12306)

**Run.** Slurm job `12306` (`nano-fusion-final`) ran on `electra019` with
`--partition=MI210` for final head
`bf4e94aaf0af9d69d05707f1b192a1c29138481f`. It was submitted
2026-12-26T00:01:19, started 00:08:51, ended 01:01:30, and finished
`COMPLETED` with exit `0:0` in 52m39s. The pinned SIF SHA-256 was
`8b8e4570d65a3516629deee12cbc16580393c04248a1fe57a9d8649163bf887a`, recorded
from the removed image at build/qualification and preserved in the private
identity record `runs/pr64/hash-bf4e94a.txt`. The verified kit wheel SHA-256
was `724c3c65c0e8565f0e413bbdb2823cd1f7412987139e859e424bf0a9a8dc5095` (the
installed package member bytes were verified against it); the wheel built into
the SIF in `build-bf4e94a.log` had SHA-256
`2d682181f2964a375118c1b429246af0e88dbfd5236dbb45bb4f3f903adb616f`. The kit
manifest SHA-256 was
`e01cd4ad7fbf31ce0bcb47b418cc49a71efc60d98e1eee66316f1da3b32fb42c`.
Hardware and runtime: one AMD Instinct MI210 `gfx90a:sramecc+:xnack-`,
PyTorch 2.13.0+rocm10.1.0, vLLM 0.35.0+rocm101, HIP 7.16.26385, Triton
3.8.0 / 3.8.0+git669b31ac.rocm10.1.0. Checkpoint revision
`734979ee6f2e51b194a223139ce58b00f7a6dde2`, files
`c51846cb549fbfe78103434dd5c9849c953f19e37b31d64aa87a10043961a5d1`,
reference `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317`,
plan `3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d`,
prompts `076bef3d5b2b8e8dc4bdea0069ae5fcda92d8182fcd36ae2df133698b5b64b63`,
identity `9b870f722a7716b46a7fc4bb697b90d5ab3c346c057f071f24adcb929ee6e7a2`.

**Campaign and review.** Ten fresh arms ran in declared and reverse orders:
`off-1, conv-1, rms-1, both-1, router-1, router-2, both-2, rms-2, conv-2,
off-2`, covering configs `off,conv,rms,both,router`. Offline
`python -m scripts.nano_decode_throughput review` on the private
`scratch-final-bf4e94a/study` output produced `review-final-bf4e94a.json`
(SHA-256 `500e694d1cf85787aec6476d869ea618582d1d8c8003e803e4d8123f51307cfc`)
with overall action `accept`, verdict `accept` for every candidate config in
both orders, and 8 warnings (all small TTFT/prompt-rate warnings; no
peak-memory warnings).

**Parity, dispatch, state and memory.** All 10 arms passed 21 cache clears
(72 cache objects per clear), 15 parity requests plus 6 timed trials per arm,
identical parity signature
`064e92b8145ba66c8a0cd7803919182e30bb2a119a5dc2263dcb94ec3532d62e`, and
maximum chosen-token error `0.05749177932739258` nat. Every arm recorded
`1042` graph replays. Fusion receipts recorded `{conv: 32, rms: 0}` for
`conv`, `{conv: 0, rms: 32}` for `rms`, and `{conv: 32, rms: 32}` for `both`
(1 capture, 1 warmup, `failed: false`); the router receipt recorded 28 calls
with 1 capture, 1 warmup, `1042` replays and `router: true`. Off arms had no
fusion or experiment object, receipt, counter or kernel, and rollback arm
`off-2` matched the parity signature and default flags. The post-timing
diagnostic recorded exact 15-request routes, first and final recurrent and
residual digests, 15 state clears, reused slots `[1, 2, 3, 4, 5]` and
`timed_graph_clean: true`, matching across arms. Every arm reported the same
peak allocation `58238894592` bytes (delta 0, ratio 1.0). All profiles were
`{"available": false, "reason": "ValueError: Missing profiled output"}`;
profiles are diagnostic-only and are not timing evidence.

**Timing.** Tables report the 3-trial medians with min–max ranges from
`review-final-bf4e94a.json`, rounded to 6 decimal places; ratio is candidate
median divided by the same-order `off` median. Ratios above 1 for decode
throughput and prompt rate are faster; ratios below 1 for TTFT and elapsed
time are faster.

### Decode throughput (tokens/s)

| Config | Order | Prompt | Off median (min–max) | Candidate median (min–max) | Ratio |
|---|---|---|---|---|---|
| conv | order-1 | english | 13.341518 (13.339240–13.345784) | 14.792657 (14.775647–14.794603) | 1.108769 |
| conv | order-1 | code | 13.340876 (13.339960–13.342189) | 14.795449 (14.794982–14.797209) | 1.109031 |
| rms | order-1 | english | 13.341518 (13.339240–13.345784) | 13.646229 (13.645715–13.649052) | 1.022839 |
| rms | order-1 | code | 13.340876 (13.339960–13.342189) | 13.647002 (13.642817–13.647433) | 1.022947 |
| both | order-1 | english | 13.341518 (13.339240–13.345784) | 15.280068 (15.278841–15.280227) | 1.145302 |
| both | order-1 | code | 13.340876 (13.339960–13.342189) | 15.280037 (15.279393–15.280860) | 1.145355 |
| router | order-1 | english | 13.341518 (13.339240–13.345784) | 14.900737 (14.899999–14.902768) | 1.116870 |
| router | order-1 | code | 13.340876 (13.339960–13.342189) | 14.899003 (14.892492–14.899070) | 1.116793 |
| conv | order-2 | english | 13.203520 (13.201971–13.205469) | 14.912232 (14.909709–14.913991) | 1.129413 |
| conv | order-2 | code | 13.201170 (13.200879–13.207437) | 14.910314 (14.909798–14.914258) | 1.129469 |
| rms | order-2 | english | 13.203520 (13.201971–13.205469) | 13.621947 (13.615364–13.623055) | 1.031691 |
| rms | order-2 | code | 13.201170 (13.200879–13.207437) | 13.621096 (13.621089–13.622625) | 1.031810 |
| both | order-2 | english | 13.203520 (13.201971–13.205469) | 15.418086 (15.417366–15.418514) | 1.167725 |
| both | order-2 | code | 13.201170 (13.200879–13.207437) | 15.417023 (15.416140–15.418004) | 1.167853 |
| router | order-2 | english | 13.203520 (13.201971–13.205469) | 14.941414 (14.933996–14.943034) | 1.131624 |
| router | order-2 | code | 13.201170 (13.200879–13.207437) | 14.944168 (14.942398–14.947260) | 1.132034 |

### TTFT (s)

| Config | Order | Prompt | Off median (min–max) | Candidate median (min–max) | Ratio |
|---|---|---|---|---|---|
| conv | order-1 | english | 0.791103 (0.789488–0.794799) | 0.789653 (0.789344–0.789823) | 0.998167 |
| conv | order-1 | code | 0.965194 (0.964349–0.966756) | 0.913000 (0.911438–0.913900) | 0.945924 |
| rms | order-1 | english | 0.791103 (0.789488–0.794799) | 0.791704 (0.786555–0.793162) | 1.000760 |
| rms | order-1 | code | 0.965194 (0.964349–0.966756) | 0.915124 (0.914589–0.925206) | 0.948125 |
| both | order-1 | english | 0.791103 (0.789488–0.794799) | 0.796185 (0.795598–0.796415) | 1.006424 |
| both | order-1 | code | 0.965194 (0.964349–0.966756) | 0.919337 (0.900035–0.920277) | 0.952490 |
| router | order-1 | english | 0.791103 (0.789488–0.794799) | 0.758472 (0.757436–0.759556) | 0.958753 |
| router | order-1 | code | 0.965194 (0.964349–0.966756) | 0.871327 (0.868777–0.871963) | 0.902749 |
| conv | order-2 | english | 0.822470 (0.821797–0.822487) | 0.795008 (0.792429–0.798061) | 0.966611 |
| conv | order-2 | code | 0.951549 (0.948160–0.951684) | 0.918467 (0.917704–0.921680) | 0.965233 |
| rms | order-2 | english | 0.822470 (0.821797–0.822487) | 0.790279 (0.789112–0.792023) | 0.960861 |
| rms | order-2 | code | 0.951549 (0.948160–0.951684) | 0.915115 (0.912590–0.916607) | 0.961711 |
| both | order-2 | english | 0.822470 (0.821797–0.822487) | 0.826748 (0.826473–0.834213) | 1.005201 |
| both | order-2 | code | 0.951549 (0.948160–0.951684) | 0.959542 (0.957274–0.959870) | 1.008399 |
| router | order-2 | english | 0.822470 (0.821797–0.822487) | 0.790212 (0.789468–0.792153) | 0.960779 |
| router | order-2 | code | 0.951549 (0.948160–0.951684) | 0.910297 (0.909298–0.911683) | 0.956647 |

### Prompt rate (tokens/s)

| Config | Order | Prompt | Off median (min–max) | Candidate median (min–max) | Ratio |
|---|---|---|---|---|---|
| conv | order-1 | english | 7.584347 (7.549078–7.599862) | 7.598278 (7.596637–7.601253) | 1.001837 |
| conv | order-1 | code | 7.252431 (7.240711–7.258784) | 7.667033 (7.659482–7.680168) | 1.057167 |
| rms | order-1 | english | 7.584347 (7.549078–7.599862) | 7.578587 (7.564656–7.628201) | 0.999241 |
| rms | order-1 | code | 7.252431 (7.240711–7.258784) | 7.649237 (7.565882–7.653707) | 1.054714 |
| both | order-1 | english | 7.584347 (7.549078–7.599862) | 7.535936 (7.533760–7.541493) | 0.993617 |
| both | order-1 | code | 7.252431 (7.240711–7.258784) | 7.614179 (7.606408–7.777475) | 1.049880 |
| router | order-1 | english | 7.584347 (7.549078–7.599862) | 7.910639 (7.899357–7.921466) | 1.043022 |
| router | order-1 | code | 7.252431 (7.240711–7.258784) | 8.033719 (8.027863–8.057303) | 1.107728 |
| conv | order-2 | english | 7.295100 (7.294946–7.301073) | 7.547090 (7.518222–7.571652) | 1.034542 |
| conv | order-2 | code | 7.356425 (7.355386–7.382720) | 7.621399 (7.594825–7.627728) | 1.036019 |
| rms | order-2 | english | 7.295100 (7.294946–7.301073) | 7.592252 (7.575533–7.603482) | 1.040733 |
| rms | order-2 | code | 7.356425 (7.355386–7.382720) | 7.649311 (7.636862–7.670475) | 1.039814 |
| both | order-2 | english | 7.295100 (7.294946–7.301073) | 7.257351 (7.192406–7.259769) | 0.994825 |
| both | order-2 | code | 7.356425 (7.355386–7.382720) | 7.295150 (7.292657–7.312430) | 0.991671 |
| router | order-2 | english | 7.295100 (7.294946–7.301073) | 7.592902 (7.574291–7.600056) | 1.040822 |
| router | order-2 | code | 7.356425 (7.355386–7.382720) | 7.689800 (7.678105–7.698245) | 1.045317 |

### Elapsed time (s)

| Config | Order | Prompt | Off median (min–max) | Candidate median (min–max) | Ratio |
|---|---|---|---|---|---|
| conv | order-1 | english | 5.514067 (5.510123–5.516945) | 5.048744 (5.048010–5.053160) | 0.915612 |
| conv | order-1 | code | 5.687898 (5.686728–5.688672) | 5.171115 (5.169041–5.172143) | 0.909144 |
| rms | order-1 | english | 5.514067 (5.510123–5.516945) | 5.408586 (5.402306–5.409869) | 0.980871 |
| rms | order-1 | code | 5.687898 (5.686728–5.688672) | 5.532983 (5.531031–5.541503) | 0.972764 |
| both | order-1 | english | 5.514067 (5.510123–5.516945) | 4.919250 (4.918993–4.919434) | 0.892127 |
| both | order-1 | code | 5.687898 (5.686728–5.688672) | 5.042407 (5.022882–5.043521) | 0.886515 |
| router | order-1 | english | 5.514067 (5.510123–5.516945) | 4.986705 (4.984880–4.987583) | 0.904361 |
| router | order-1 | code | 5.687898 (5.686728–5.688672) | 5.100458 (5.097287–5.101686) | 0.896721 |
| conv | order-2 | english | 5.593975 (5.592597–5.594554) | 5.020492 (5.017192–5.022327) | 0.897482 |
| conv | order-2 | code | 5.724009 (5.718248–5.724036) | 5.143156 (5.142662–5.146988) | 0.898523 |
| rms | order-2 | english | 5.593975 (5.592597–5.594554) | 5.416292 (5.415219–5.416580) | 0.968237 |
| rms | order-2 | code | 5.724009 (5.718248–5.724036) | 5.540338 (5.537814–5.541309) | 0.967912 |
| both | order-2 | english | 5.593975 (5.592597–5.594554) | 4.912827 (4.912795–4.920373) | 0.878235 |
| both | order-2 | code | 5.724009 (5.718248–5.724036) | 5.046220 (5.043455–5.046312) | 0.881588 |
| router | order-2 | english | 5.593975 (5.592597–5.594554) | 5.008666 (5.005521–5.008818) | 0.895368 |
| router | order-2 | code | 5.724009 (5.718248–5.724036) | 5.126529 (5.124159–5.127416) | 0.895619 |

**Summary and warnings.** Every candidate improved median decode throughput in
both launch orders and both prompts: `router` +11.7–13.2%, `conv` +10.9–12.9%,
`rms` +2.3–3.2%, and `both` +14.5–16.8%. Elapsed time improved in every
comparison (ratios 0.878235–0.980871). The 8 warnings were small TTFT and
prompt-rate regressions: `rms` order-1 english (TTFT ratio 1.000760, prompt
rate 0.999241), `both` order-1 english (1.006424, 0.993617), `both` order-2
english (1.005201, 0.994825), and `both` order-2 code (1.008399, 0.991671).
There were no peak-memory warnings and peak allocation was identical across
all arms. Decision: retain `conv`, `rms` and `both`; keep `router` opt-in with
default `0`; keep stack and writer removed.

## Earlier MI210 campaigns and non-results

The following earlier qualification runs are preserved privately as dated
records, not as final `bf4e94a` results. All three ran on `electra019` at head
`1018a4b` on 2026-12-25 with the earlier wheel
`3bae64daa827e971a350aea5f5ae5cfe51cc8bd2762286024cefb76c3bc67c26` and
manifest `1250992ac36d8c340f2e0d49ef98439d41da429b4c87a1b2d3456c64de2d6aa0`.

| Job | Configs | Status and outcome | Review record (SHA-256) |
|---|---|---|---|
| 12273 | off,conv,rms,both | `COMPLETED` 0:0 in 41m04s; action `accept`; isolated conv (+11.2–12.3%), rms (+2.1–3.7%) and both (+14.3–15.2%) and supported the isolation decision | `review-factorial-1018a4b.json` (`708023063521a95662840e34ee5045e08038d7329216f2226c89a1419c35abc5`) |
| 12282 | off,router,writer | `COMPLETED` 0:0 in 55m58s; action `retain-default`; router `accept` in both orders (+11.9–13.0%, one order-1 code TTFT/prompt warning); writer rejected (order-1 0.9997–0.9999×, order-2 +1.4%, TTFT/prompt/elapsed regressions) and implementation removed | `review-router-1018a4b.json` (`be66825286ff0757ffe8e41cb151f8f9fb3136278f14684f1bcb9ec6153169d8`) |
| 12283 | off,stack | `COMPLETED` 0:0 in 25m12s; action `accept` for stack but peak allocation `61929882112` vs `58238894592` bytes (+3690987520 bytes, +6.34%, about 3.44 GiB), order-2 TTFT/prompt regressions, extra 3.64 GB resident weights; rejected and implementation removed | `review-stack-1018a4b.json` (`5cd8ee05deff624b86cf74434c75236f162dacd90893297c5ff169b0c8e58b30`) |

Failed attempts before the final head are preserved under
`runs/pr64/attempts` as non-results: job `12257` (config export comma
parsing), job `12258` (missing `apptainer` PATH), and job `12262` (graph
capture scalar indexing/profile; `off-1` failed during capture with
`hipErrorStreamCaptureInvalidated`). Old attempts and evidence remain
preserved; all three failures were fixed before `bf4e94a`. After qualification,
the temporary final SIF, sandbox, wheel source tree and tokenizer, plus old
temporary SIFs and sandboxes, were removed. Logs, hashes, wheels, kits, build
records, attempts and review JSONs remain retained privately under
`runs/pr64/`.

## Decision

Final qualification at `bf4e94a` (job `12306`, 2026-12-26) retains the
convolution/SiLU and gated-RMS switches (`conv`, `rms`, `both`) and retains
`router` as an opt-in experiment with `VLLM_CDNA2_NANO_FUSED_ROUTER` default
`0`. All four improved median decode throughput in both launch orders and both
prompts with identical peak allocation, and `both` gave the largest gain
(+14.5–16.8%). The retained router stays independent of the fusion flags until
#79 promotion/composition; rejected stack and writer implementations remain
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

## Qualification procedure (MI210)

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
and absence of experiment objects and counters. The final MI210 parity,
route/state evidence, profile outcome, timing, rollback and cleanup results
are recorded above; the earlier factorial, router and stack campaigns and the
failed attempts remain preserved privately as non-final records.

### #69 C4 handoff controls

Job `12272` at `9498a5d` provides C4 controls for #64/follow-up composition
handoff (not new #64 results): `C4_GRAPH`/`C4_EAGER` measured 13.949/13.941
aggregate tokens/s, 3.855/3.888 per-user tokens/s, TTFT 2.010/2.161 s,
54.321 GiB peak, and 63 replays/burst. Simultaneous full 4K histories remain
pending. Keep these as handoff controls only, not as a #64 combined
qualification.

**Post-qualification rebase note.** After qualification the branch was
rebased onto `origin/main` (including #68 MXFP4 stream and #86 fixture
fixes). The retained PR64 production paths for `off`, `conv`, `rms`, `both`
and `router` are unchanged. Validation now composes the #68 stream checks with
the retained router guard and adds a fail-closed conflict for
`VLLM_CDNA2_NANO_MXFP4_STREAM=1` combined with a router/experiment flag before
`Bank.load`. No new GPU runs or timing were performed for the rebased head; the
qualification evidence above remains the record for the tested pre-rebase
production paths.
