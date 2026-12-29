# One-row Nano attention after sparse selection

MI210 job `12827` cut the time to read and mix 2,048 selected keys by
62.21–62.68% in isolation. It saved 1.414–1.430 ms per layer. At width
128 it saved only 77–78 µs. Under [the original decision rule](https://github.com/n1024829/vllm-mi250/issues/240),
only the long case advances to a model test.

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
