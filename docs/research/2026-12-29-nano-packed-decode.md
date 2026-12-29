# One-row Nano attention after sparse selection

On the 3,968 + 128 workload, packed attention increased median
steady decode from 11.206–11.233 to 12.503–12.597 tokens/s in
the two orders. The complete request finished 1.164–1.219 s sooner.
On 4,088 + 8 the saving was only 44.4–56.8 ms.
Keep this path for further 4K experiments. The 128-key variant
remains rejected. These are diagnostic results, with no change to
serving defaults or production qualification.

MI210 job `12827` cut the time to read and mix 2,048 selected keys by
62.21–62.68% in isolation. It saved 1.414–1.430 ms per layer. At width
128 it saved only 77–78 µs. Under [the original decision rule](https://github.com/n1024829/vllm-mi250/issues/240),
only the long case advanced to a model test.

## Why test a prefill kernel on one row?

[The 4K profile](https://github.com/n1024829/vllm-mi250/blob/27d3e5a7c82bc48e8276f0fe313b649370f644bc/docs/research/2026-12-27-nano-mi210.md)
attributed about 27 ms per long decode step to sparse attention. Part
of this cost occurs after the indexer has chosen the keys. The ordered
path gathers complete rows before expanding E4M3 codes via a lookup
table. At width 2,048, 512 codes per row require 8 MiB of int64 indices
and 4 MiB of FP32 values. These sizes describe logical operands. Actual HBM traffic
was not measured.

The [packed prefill implementation](../../src/vllm_cdna2/models/mistral5_nano/prefill_attention.py)
already accepts a single query. It reads stored bytes and scales
directly from the selected pages, writes transposed keys for contiguous
wave reads, consumes them and reuses the same 2 MiB operand for values.
The hypothesis was that avoiding the larger temporaries and changing
the read pattern would cover the cost of the unpack launches. Neither
arm changes the stored precision, live keys, reduction order or softmax.

## Component check

On 29 December 2026, `12827` completed 0:0 in 78 seconds on one MI210
(gfx90a). Slurm showed no overlapping allocation on that host.
[Study revision](https://github.com/n1024829/vllm-mi250/commit/560834f78caf91f6487065bde4913f3b8e16a242)
based on `bd35c90`. PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and
Triton 3.8.0. Runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256
`b4fa3a9a575d86c4095185169fd9f2e4039a05a95d4a20d639f29258600e6844`.

The [device test](../../tests/gpu/test_nano_packed_decode_device.py)
captures both implementations and compares them with eager ordered
gather on 23 replays. It changes lengths and page assignments, fills
unselected storage with stale bytes, tests paired reduction boundaries
and returns to the original input. Masks, live FP32 scores, every FP32
probability and BF16 output matched bit for bit. Cache bytes, query and
selection stayed unchanged. Both widths returned to the original
output after the last arm.

To repeat the screen, use [the fixture and launcher](../../scripts/nano_packed_decode.py)
with one query. Use `Case(128, 64)` and `Case(2048, 4096)`, fixed
synthetic selections and the original 1,408-token physical pages.
For each width run gather, packed, packed, gather with fresh graphs.
Warm each arm three times. Record launches during capture, check
the first replay and time eight batches of 32 replays with device
events. Discard the first batch. Check output again. Times below are
median microseconds per replay with min–max. Peak is the increase in
allocated bytes from just before graph capture through first replay.

| Width | Order | Gather µs | Packed µs | Saved µs | Gather peak B | Packed peak B |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | A1 → B1 | 436.48 (436.28–442.31) | 359.30 (358.87–369.08) | 77.18 | 857,600 | 269,824 |
| 128 | B2 → A2 | 436.90 (436.78–446.15) | 358.82 (358.38–359.20) | 78.08 | 857,600 | 269,824 |
| 2,048 | A1 → B1 | 2,272.45 (2,269.93–2,274.02) | 858.75 (858.39–869.60) | 1,413.70 | 13,700,096 | 4,142,080 |
| 2,048 | B2 → A2 | 2,281.39 (2,278.97–2,289.91) | 851.42 (850.97–859.58) | 1,429.98 | 13,700,096 | 4,142,080 |

The compiled score and mix kernels used 19 and 27 registers at width
128 and 117 and 27 at 2,048. Key unpack, score, value unpack and mix
used 27, 21, 13 and 17 respectively at both widths. The unpack kernels
used 256 and 1,024 bytes of LDS. All checked launches used one wave,
one stage and disabled compiler FP contraction. Explicit ordered
FMA operations stayed in both arms. The compiler reported zero spills
and zero private segment bytes. Both orders reproduced the same ISA
per kernel at each width. These counts alone do not measure occupancy.

Each width needed at least 150 µs saved per layer, disjoint ranges
and no peak increase in **both** orders. The short case failed the
first condition. The long result would save 11.31–11.44 ms across
eight layers if fully transferred. The component includes address
resolution, loads, products and softmax. It excludes cache writes,
index selection and the rest of the model.

## Full-model protocol

[Declared before launch](https://github.com/n1024829/vllm-mi250/issues/240#issuecomment-8182384349).
Use the exact signed-panel [12742 control](https://github.com/n1024829/vllm-mi250/pull/207)
at `d9a5e67` with the study at `6ef65ab`. Private integration
`c15b9cd` retains the Nano model and request timer from main
`bd35c90`. Run one TP1 target on one MI210 with the locked Nano
weights and tokenizer, graph replay, scalar index, 512-token chunks,
`wide16_expert128_qkv` and streamed ordered experts. Disable prefix
reuse and MTP. Only in B, for one row at a 4,096-position graph bound,
use `long_step` after the same cache write and selection. Leave the
short graph and all prefill kernels alone.

Require exact decisions, selected scores, top two, stops, residual,
recurrent and sparse histories and routing over both the 4,088 + 8
boundary and 3,968 + 128 natural prompt. Ignore EOS on these two
fixed-length probes. Include five short controls, graph transitions
and rollback. After parity, measure fresh A1/B1/B2/A2 workers.
Clear state, warm once per input and take three uninstrumented trials
with no recapture. Require at least 2% higher median steady decode
with disjoint ranges, no median elapsed time regression, at most
5% higher median first-token latency and at most 4 MiB extra peak per
input in both orders. These long workloads are separate from the
[short target-only benchmark](https://github.com/n1024829/vllm-mi250/issues/104).

## Full-model results on 29 December 2026

Job `12833` completed with exit 0 in 36 min 49 s on one MI210.
Slurm showed no visible overlapping allocation on the same host.
The runtime image and software versions match the component check.
The full-model wheel SHA-256 was
`4991bcba49e27ac6d02614ba4a5154baecf76b720f5c377ba91af898eff87771`.
The private integration was
`c15b9cdb3024520c79236406caa4ace35bfb7eb8`.
The experiment inventory SHA-256 was
`29ce796a86eaad416edff91b934bada98c7781c09ba0a0b31fda47130c7a49cc`.

- The pilot checked 134 decode positions per path
  (7 and 127). All residual, recurrent, routing, sparse-index and
  attention output digests matched. Every step had distinct, in-range
  logical positions within each selected list. The original chosen
  IDs, log probabilities, top two and stops matched.
- Each audited prompt used 640 signed-panel and 448 streamed expert
  calls. The eight sparse layers executed during warm-up and capture.
  A used the reference score and mix. B dispatched key unpack,
  packed score, value unpack and packed mix. All observed kernels
  reported zero spills. The five short controls passed in every worker.
- The pilot restored the original bindings and repeated each reference
  request on a fresh graph. The last A worker provided a separate
  rollback after both B launches. The worker checked the weight
  buffers and graph pair for reuse. Every timed call replayed the body
  and head 7 or 127 times without recapture.

A is the ordered gather and B is the packed path. Each cell gives
the median and range of three trials after warm-up. Input rate is
input length divided by time to first token. Decode rate excludes
the first output token. Memory columns show the highest per-trial
peak. The launch order was A1, B1, B2, A2.

| Input + output | Arm | TTFT (s) | Input tokens/s | Decode tokens/s | Elapsed (s) | Peak (B) | Peak reserved (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,088 + 8 | A1 | 17.183 (17.179–17.191) | 237.92 (237.80–237.96) | 11.181 (11.179–11.182) | 17.809 (17.805–17.817) | 57,899,312,640 | 58,181,287,936 |
| 4,088 + 8 | B1 | 17.208 (17.205–17.210) | 237.56 (237.54–237.61) | 12.582 (12.576–12.582) | 17.764 (17.761–17.766) | 57,899,312,640 | 58,181,287,936 |
| 4,088 + 8 | B2 | 17.174 (17.167–17.174) | 238.04 (238.03–238.14) | 12.568 (12.567–12.575) | 17.731 (17.723–17.731) | 57,899,312,640 | 58,181,287,936 |
| 4,088 + 8 | A2 | 17.163 (17.161–17.167) | 238.19 (238.13–238.22) | 11.198 (11.197–11.204) | 17.788 (17.786–17.793) | 57,899,312,640 | 58,181,287,936 |
| 3,968 + 128 | A1 | 16.695 (16.694–16.696) | 237.68 (237.66–237.69) | 11.206 (11.204–11.209) | 28.028 (28.027–28.029) | 57,899,312,640 | 58,344,865,792 |
| 3,968 + 128 | B1 | 16.706 (16.704–16.713) | 237.52 (237.42–237.54) | 12.503 (12.501–12.504) | 26.864 (26.864–26.870) | 57,899,312,640 | 58,344,865,792 |
| 3,968 + 128 | B2 | 16.683 (16.680–16.683) | 237.84 (237.84–237.89) | 12.597 (12.597–12.601) | 26.762 (26.762–26.765) | 57,899,312,640 | 58,344,865,792 |
| 3,968 + 128 | A2 | 16.675 (16.675–16.677) | 237.96 (237.93–237.96) | 11.233 (11.232–11.238) | 27.981 (27.976–27.985) | 57,899,312,640 | 58,344,865,792 |

| Input + output | Order | TTFT | Decode | Saved per step (ms) | Elapsed | Peak difference (B) | Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4,088 + 8 | A1 → B1 | +0.15% | +12.53% | 9.957 | -0.25% | +0 | yes |
| 4,088 + 8 | B2 → A2 | +0.06% | +12.24% | 9.737 | -0.32% | +0 | yes |
| 3,968 + 128 | A1 → B1 | +0.07% | +11.58% | 9.258 | -4.15% | +0 | yes |
| 3,968 + 128 | B2 → A2 | +0.05% | +12.14% | 9.640 | -4.36% | +0 | yes |

All changes compare B with A within the indicated launch order.

### What transferred to a complete request

The eight layers saved 9.26–9.96 ms per decode step. The component
estimate of 11.31–11.44 ms overpredicted the full-model change.
The measurements do not separate the effects of scheduling, cache
residency or bandwidth. In both orders, peak live allocation was
57,899,312,640 bytes in the original and packed workers. The smaller
component allocation did not reduce the process peak.

| Workload | Original TTFT share of elapsed | Steady decode increase | Elapsed reduction |
| --- | ---: | ---: | ---: |
| 4,088 + 8 | 96.5% | 12.24–12.53% | 0.25–0.32% |
| 3,968 + 128 | 59.6% | 11.58–12.14% | 4.15–4.36% |

First-token time includes prefill. The candidate runs only after
that first token. A shorter prefill could make the same decode saving
a larger fraction of total time. The grouped expert experiment would
need its own paired measurement.

The 32 requests in the timing phase, including eight warm-ups, took
833.88 s in total. Of that time, 651.76 s elapsed before the first
tokens. That accounts for 29.5% of the 2,209 s Slurm allocation.
The allocation also covered the separate correctness pilot, model
loads, compilation, controls, graph setup and cleanup.

The device worker used the valid-input code at `6ef65ab`.
[The draft CPU fix](https://github.com/n1024829/vllm-mi250/commit/c9b5f168becaf31a0b328177f8b205684589dddf)
moved three imports after input validation in the component helper.
It left the full-model function unchanged. The combined
router guard in `8ef0b57` is inactive in this study. Its shared GEMV
output still defaults to BF16. Applying the public helper to that
revision passed nine CPU and two draft CPU tests. Independent quality
work in [#105](https://github.com/n1024829/vllm-mi250/issues/105) remains separate. These results cover one active target
and the two stated 4K prompts only.

### Why the unpack register counts changed

The reference kernels and both packed products had the same assembly
hashes in the component and the model. The unpack kernels differed.
With the full model, keys used 31 vector registers and values used
19. The component used 27 and 13. Both 4K histories produced the same
two full-model assembly digests.

A CPU-only compilation with Triton 3.8.0 for gfx90a reproduced the
four recorded AMDGCN SHA-256 digests. Compile `_unpack` with 2,048
keys, a 32-bit stride, 64-bit block and offset arrays, 32-bit
lengths, byte KV and FP32 LUT and scratch. Use the original launch
options, 16-byte divisibility and `tt.pointer_range = 32` on all
pointers. Toggle that last attribute only on the KV pointer.

| KV pointer hint | Key assembly prefix | Value assembly prefix | VGPRs, key / value |
| --- | --- | --- | ---: |
| 32-bit range | `48232a870e` | `ea9c1dd0fb` | 27 / 13 |
| No range hint | `e96714cddd` | `e5acee8472` | 31 / 19 |

All four builds had a zero private segment and a compiler occupancy
estimate of eight waves. Achieved occupancy was not measured. This
reproduces the specialization difference between the small six-page
fixture and the model allocation. It does not isolate a timing cost
or justify narrowing addresses in the model.
