# Nano four-request profiling on MI210 · 28 December 2026

**Long prompts queue behind one another.** Reversing four requests
moved English from 83 s to 290 s to first token and maths from 295 s
to 81 s. The last request waited almost five minutes in both orders.
For this workload, address the cost and scheduling of prompt processing
before tuning the final decode steps.

The first 512-row prefill step spent 77.2% of summed GPU kernel time in
`ordered_mv`, `_expert_four` and `_panels` together. The same three kernels
lead [single-request prefill](2026-12-27-nano-mi210.md). Test the wide
projection and streamed expert changes with mixed batches and isolated
request state before drawing a four-request speedup conclusion. The
measurements below use the original ordered kernels throughout.

## Capacity and first-token delay

Job 12555 completed in 32 min 37 s. Each of four simultaneous prompts
had 3,968 input and 128 generated tokens. Each order ran once for
capacity. The aggregate rate includes all prompt processing. The
short-prompt trials in the next section use different workloads.

| Launch order | English TTFT (s) | Code (s) | French (s) | Maths (s) | All done (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English, code, French, maths | 83.35 | 159.97 | 236.41 | 295.01 | 330.84 | 1.548 |
| Maths, French, code, English | 290.19 | 231.56 | 156.06 | 81.17 | 326.10 | 1.570 |

Solo first tokens took 69.15–71.34 s. Both joint runs matched their
solo greedy outputs, stops and selected scores within 0.10 nat. Each
recorded 102 four-row and seven one-row body replays with matching head
replays. Both passed refill checks. An earlier attempt, 12523, received
signal 9 two seconds after another job ended on the same host. The cause
was unconfirmed. The successful retry used the single-card node.

## Short-prompt timing

Job 12556 completed in 24 min 43 s. Each order ran three unprofiled
four-request bursts after parity, generating 64 tokens per request.
Each burst replayed the four-row body and head 63 times without capture.
The first two columns of measurements summarize 12 request observations
per order. Aggregate throughput summarizes three bursts. Values are
medians with minimum–maximum ranges.

| Order | TTFT (s) | Decode tokens/s per request | Aggregate output tokens/s |
| --- | ---: | ---: | ---: |
| Forward | 2.000 (1.995–2.003) | 3.859 (3.858–3.859) | 13.968 (13.968–13.973) |
| Reverse | 2.001 (1.999–2.005) | 3.855 (3.854–3.856) | 13.955 (13.955–13.957) |

Peak allocated bytes were 57,393,108,992 in both orders. The offline
review reproduced the on-device report exactly. A separate count check
identified the incomplete long decode trace below.

## Diagnostic traces

PyTorch Kineto collected CPU and HIP activity around individual engine
steps with synchronization at the boundaries. The full prompt prefill
sample covers only the first 512 rows. The short prefill sample covers
26 rows. The table gives shares of summed kernel duration by kernel
name. Other kernels account for the remainder. These shares do not
measure bandwidth or fractions of wall time. Time outside kernels can
include profiler overhead.

| Phase | Order | Device events | `ordered_mv` | `_expert_four` | `_panels` |
| --- | --- | ---: | ---: | ---: | ---: |
| Short prefill | Forward | 107,184 | 34.32% | 9.60% | 6.65% |
| Short prefill | Reverse | 107,184 | 34.36% | 9.61% | 6.66% |
| First short decode | Forward | 31,846 | 17.92% | 5.54% | 13.72% |
| First short decode | Reverse | 31,846 | 17.90% | 5.55% | 13.70% |
| Steady short decode | Forward | 31,846 | 17.91% | 5.54% | 13.73% |
| Steady short decode | Reverse | 31,846 | 17.88% | 5.53% | 13.69% |
| First long prefill chunk | Forward | 222,383 | 36.89% | 27.86% | 12.46% |
| First long prefill chunk | Reverse | 222,383 | 36.83% | 27.89% | 12.48% |

The compute sequence digests matched between orders for these phases.
Each long burst produced 104 steps with simultaneous
progress for all four users. The forward long decode trace contained
only 20,481 events and 727 projections. The reverse trace had 33,926
events and 1,184 projections. The first reviewer checked token progress
and graph replay, but it did not catch the missing kernel records. Exclude
the incomplete trace from rankings.

## Complete four-row decode traces

Job 12567 passed both launch orders in 20 min 27 s. The private
launcher collected long decode steps independently of prefill, with
a half-second pause inside the profiler before the marked step and a
one-second pause after device synchronization. The pauses were outside
the marked region. Require counts from the individual device kernel
names for 1,184 projections, 224 expert launches, 528 panels and 512
recurrent steps, plus eight sparse attention calls. Require token progress
on all four requests during and after the profiled step and the same
time-ordered compute sequence across both samples and orders.

| Order | Joint step | Device events | `ordered_mv` | `_expert_four` | `_panels` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | 4 | 33,926 | 16.79% | 5.21% | 12.89% |
| Forward | 7 | 33,926 | 16.75% | 5.19% | 12.85% |
| Reverse | 4 | 33,926 | 16.71% | 5.17% | 12.85% |
| Reverse | 7 | 33,926 | 16.72% | 5.17% | 12.84% |

All four compute sequence hashes matched the complete reverse trace from
12556. Both orders matched the original prompts, outputs, references and
joint progress counts. Projections and panels are the two largest named
kernels in these samples. Many smaller kernels share the remaining time.

Job 12562 recorded five complete forward samples but failed its new
counter check. It looked up individual kernel names in a table keyed by
component. The corrected counter uses the original kernel events. An
offline test distinguished the 727-projection trace from the complete
one before the repeat. No limits changed. Only 12567 contributes to the
table above.

## Device spans and gaps

Each cell gives milliseconds for one instrumented step. Device span runs
from the first device event to the end of the last. Busy time is the union
of device intervals. The remaining span has no recorded device work.
The host range covers the engine step and may overlap the GPU or finish
before the GPU. Do not sum those columns. Individual component duration
sums and interval unions differ by less than 0.02 ms here, including
timestamp rounding. The trace gives no cause for the uncovered time.

| Phase | Order | Device span | Busy | Gaps | Host range |
| --- | --- | ---: | ---: | ---: | ---: |
| Short prefill | Forward | 4,175.05 | 862.66 | 3,312.39 | 4,179.26 |
| Short prefill | Reverse | 3,197.40 | 862.14 | 2,335.26 | 3,190.58 |
| First short decode | Forward | 293.28 | 288.05 | 5.23 | 66.91 |
| First short decode | Reverse | 292.77 | 288.03 | 4.75 | 66.01 |
| Steady short decode | Forward | 292.01 | 287.96 | 4.04 | 45.81 |
| Steady short decode | Reverse | 292.79 | 288.73 | 4.06 | 46.38 |
| First long prefill chunk | Forward | 13,314.30 | 6,920.43 | 6,393.87 | 13,262.49 |
| First long prefill chunk | Reverse | 13,423.94 | 6,913.21 | 6,510.73 | 13,372.01 |
| Long decode step 4 | Forward | 318.32 | 306.53 | 11.80 | 74.79 |
| Long decode step 4 | Reverse | 312.47 | 308.56 | 3.91 | 65.62 |
| Long decode step 7 | Forward | 330.60 | 307.39 | 23.21 | 21.84 |
| Long decode step 7 | Reverse | 312.62 | 308.56 | 4.05 | 45.00 |

The four-request traces use kernel names without full graph capture
annotations. This prevents a reliable split of generic operations among
the vocabulary head, routing and other work. No hardware traffic counters
were collected. Keep the [single-request component analysis](2026-12-27-nano-mi210.md#gpu-time-by-component)
separate. Its logical byte estimates do not measure four-request traffic.

## Procedure, identities and rollback

- Run one TP1 replica on an AMD Instinct MI210 with four CPUs and the
  ordered BF16 configuration. Use the #69 runtime
  `f13e56c87775a1418a9006367b7977fd5737f930` with the #91
  `decode_profile` and `timeline_profile` helpers from
  `27d3e5a7c82bc48e8276f0fe313b649370f644bc`. The private four-request
  harness used the same helpers as the [single-request study](2026-12-27-nano-mi210.md).
  The public single-request command remains scoped to one request.
- Set `VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_C4_EAGER=1`,
  `VLLM_CDNA2_NANO_C4_GRAPH=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1` and
  `VLLM_CDNA2_NANO_PREFILL_4K=0`. Use scalar indexing, four slots,
  a 4,096-token limit and 512-token batches. Disable prefix reuse,
  speculation and both fusions. Clear the two C4 flags and the 4K
  graph switch and restore the two-slot control for rollback.
- Start a fresh process in each order. Use the four sealed short cases in
  English, code, French, maths order and the reverse. Check solo outputs,
  joint parity, reset and refill. Generate long prompts with
  `isolation.capacity_prompts()`. Require independently verified
  controls before long profiling. Use `isolation.timed_overlap` outside
  the profiler. Keep step traces separate, with no new graph captures
  and a verified replay of the four-row body and head during decode.
- Checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
  Runtime SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
  No model weights or serving defaults changed.

| Job | Wheel SHA-256 |
| --- | --- |
| 12555 | `1b19e776e2546a2b2b1d275343d54c860140587dc92da3a096aaf462233114ff` |
| 12556 | `00db83733d1e2069ebb49fa6c1fbba220fc5a9e9b1eccae6e56bf3c4343d7764` |
| 12562 | `04532b356c649f1a734c883e634f8bd4f24355905ffc64bf5743fe90811ff5f8` |
| 12567 | `d275cc1d4a899adeed3a77301bdba6f726beb8c098c5a3a5bbe30c10d17c9087` |

These diagnostic measurements do not compare four-request fusion,
establish production limits or predict performance on MI250. The
[short-request scheduling and graph study](2026-12-28-nano-scheduling-mi210.md)
separately compares one-request execution with and without graph replay.
