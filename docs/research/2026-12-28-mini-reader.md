# Mini KQ arithmetic and code generation · 28 December 2026

**Hold both variants for device evidence.** The [old C4 result](2026-12-19-mini-readers.md)
(79.39 ms control, 50.05 KQ16) compared different outputs. Neither speed nor
the first hardware divergence can be recovered from those times.
[The #138 audit in PR #145](https://github.com/n1024829/vllm-mi250/pull/145) distinguishes this
from the unrelated tiled expert-bank result.

## Reproduction

Base e317681, probe c888bae, isolated sum and PV checks a405691, review at 24c8b42. Use a full checkout with the
[archived parent](https://github.com/n1024829/vllm-mi250/blob/9aefc3d0e7c9b8ec497bd8c2406138d0fb639452/plugin/profiles/mini_parity/ops/attention.py)
available to git show. The [builder](https://github.com/n1024829/vllm-mi250/blob/9aefc3d0e7c9b8ec497bd8c2406138d0fb639452/scripts/mini_reader.py)
and [offline recipe](https://github.com/n1024829/vllm-mi250/blob/9aefc3d0e7c9b8ec497bd8c2406138d0fb639452/scripts/reader_offline.py)
survive. This reconstructs the kernel, not the private derived wheels or their
[site hashes](https://github.com/n1024829/vllm-mi250/blob/9aefc3d0e7c9b8ec497bd8c2406138d0fb639452/scripts/mi210/reader_parity.py).
The Q8 comparison keeps the control grid and KQ stride specialization,
without the historical adjacent-grid change. Parent target only, no dispatch
edits. One 64-key partial at a time, BF16 Q/K/V and rounded numerator
probabilities, FP32 products and accumulation, unrounded denominator,
base-two masses. Eight queries × three heads plus a fourth padded head.
The KQ arms map row r to query r mod 8 and head floor(r/8) and transpose
K times Q transpose. Their historical 16-query PV branch is unreachable.
The original merger and sink/gate functions are common to all interpreter arms.

Windows CPU, Python 3.12.16, NumPy 2.5.5, torch 2.16.0+cpu and
triton-windows 3.9.0.post30 in an isolated environment. The bundled AMD
backend reports LLVM 24.0.0git (b010a18d2b648cab83c83967ff26b8fde11acdc6)
in the dumped IR, code object ABI v5. No external ROCm installation was
used. From the root run

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:HIP_VISIBLE_DEVICES = ""
$env:ROCR_VISIBLE_DEVICES = ""
python -m pytest --tier draft_cpu tests/draft_cpu/test_mini_reader_replay.py
python -m scripts.mini_reader_replay
$env:TRITON_INTERPRET = "0"
$env:TRITON_DUMP_DIR = "$env:TEMP\mini-reader-dump"
$env:TRITON_KERNEL_DUMP = "1"
$env:TRITON_ALWAYS_COMPILE = "1"
python -m scripts.mini_reader_build
$env:TRITON_KERNEL_DUMP = "0"
$env:TRITON_ALWAYS_COMPILE = "0"
$env:TRITON_INTERPRET = "1"
python -m scripts.mini_reader_interpret
~~~

## What changed first

PCG64 seed 121900 + readers + 10 if shared (otherwise +0).
C1 private [8], C2 private [8,1] and shared [8,8], C4 private [8,8,8,8]
and shared [8,1,7,0]. Three logical tiles, page size 32, shuffled 8-head
interleaved K/V (256 elements per slot), 128-wide heads, 1280-column
sheared bias. First request starts at 125 prior tokens, others at 128 plus
lane number. This forces a fully masked tile for three live queries.
Unused slots and padding are poisoned. Shared cases reuse four pages before
private tails. This is short replay without long-context or model coverage.

All 96 live request × KV-head cases matched the transposed calculation
at every stage with fixed FP32 grouping. The independent dense FP64 check
uses concatenated pages and physical prefix truncation. Score tolerance is
2e-6 absolute plus 2e-6 relative. The real-valued output check budgets one
BF16 relative rounding unit (1/256) times attention-weighted absolute V,
plus 4e-6 for FP32 arithmetic. Wrong second-page indexing fails at key 32
on KV head 7. Restoring the table passes. Replacing a shared second page
changes the intended reader and leaves the other unchanged.

Vary **only** FP32 score grouping from 8 to 16 terms, keeping PV grouped by 8.
This is a sensitivity test, not an MFMA simulator. First indices are zero-based,
C1 request 0, KV head 0, rows in canonical token-major order.

| Stage | Changed elements across cases | First index | 8 terms → 16 terms |
| --- | ---: | --- | --- |
| Masked scaled score | 42,183 | tile 0, row 0, key 0 | −0.324444652 → −0.324444681 |
| Local maximum | 554 | 0, 13 | 1.88050950 → 1.88050961 |
| Normalised partial | 69,854 | 0, 2, 0 | 0.152406365 → 0.152406380 |
| Log2 mass | 291 | 0, 2 | 6.10406494 → 6.10406446 |
| Merged value | 46,758 | 0, 0 | 0.00108695636 → 0.00108695228 |
| Natural log mass | 55 | 2 | 4.91089153 → 4.91089106 |
| Gated BF16 | 3 | 6, 102 | −0.00193023682 → −0.00193786621 |

Counts and the first BF16 flip depend on the CPU math libraries.
[Independent Linux replay](https://github.com/n1024829/vllm-mi250/pull/146)
with NumPy 2.4.5 reproduced the first six stage deltas and 42,183 score
changes, with four gated changes starting at C4 private, KV head 4, row 20,
column 32. Use the stated Windows environment for the table above.

Two more interventions hold QK and maxima bitwise fixed.

| Only change | Changed partials | Changed masses | Merged | LSE | Gated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sum each set of four probabilities spaced 16 keys apart, then sum the 16 results | 116,028 | 229 | 71,729 | 85 | 16 |
| PV grouping 8 → 16 | 29,791 | 0 | 19,165 | 0 | 3 |

The denominator tree changed more gated values on this fixture than the
score tree did. Capture the probability **sum before division** on device.
A partial mismatch with matching scores and unchanged masses can still be
a rounded denominator difference. Compare unnormalised PV separately.
None of the three interventions identifies the actual device tree.

CPU Triton replay passed all 80 reader launches (five cases × two page
maps × both four-KV-head slices × four arms). Each slice has 12 query
heads. Two splits deliberately exercise distribution of the three tiles
across programs. Serving would use one split for this short input. Each
tile starts a separate partial in either case. Both the raw and gated merges
ran on each. Initial and remapped tables matched the respective control
exactly for FP32 partials, log masses, raw values, LSE and BF16 outputs.
Live partials also matched the separately indexed NumPy reconstruction
within 1e-6 absolute plus 2e-6 relative. The scoped interpreter adapters
restore BF16 words and nearest-even casts and fix FP32 dot grouping at
eight terms, so this tests the indexing and masks independently of MFMA.

## Offline hip:gfx90a:64

Four waves, one stage, FP fusion enabled. All 14 AMD ELF objects use 16 KiB
Triton shared storage, zero fixed private scratch and zero VGPR spills.
Pairs are generic/aligned dynamic strides, both with aligned pointers.
Control output stride is dynamic. Each other row reproduces with 24 and
12 compact query output heads, retaining 24-head Q/bias and 8-head KV strides.

The draft CPU tests check the replay, command help and rejection of bad
compiler metadata. The interpreter and compilation runs here are manual.
The builder fails on unexpected MFMA type, shape, count, shared storage,
wave size, scratch or spills (the control permits SGPR spills). Recompiling
without IR dumping reproduced all 14 original SHA-256 hashes. With dumping
enabled the ELF hashes changed. The executable .text sections were identical
in all 14 pairs. Differences in section contents were confined to .comment,
.shstrtab and .relro_padding.

| Arm | BF16 MFMA | Static count | VGPR | SGPR | SGPR spills |
| --- | --- | ---: | ---: | ---: | ---: |
| Q16 control | 32×32×8 | 48 | 268/235 | 100/100 | 326/23 |
| Q8 same orientation | 16×16×16 | 48 | 157/140 | 92/90 | 0/0 |
| KQ16 | 16×16×16 | 32 | 160/128 | 61/61 | 0/0 |
| KQ32 | 32×32×8 | 24 | 154/150 | 61/61 | 0/0 |

In the generated TTGIR the score dot uses a [4,1] wave layout in all arms.
PV changes from [2,2] to [1,4] for KQ32. Control and KQ32 share K depth 8,
so a change in instruction depth alone cannot explain both old failures.
These are compiler metadata, not measured occupancy. KQ16 has the lower
aligned register count. KQ32 instructions each cover twice as many scalar
products. Fewer instructions do not imply a faster kernel. Compare KQ16
against **spill-free Q8** first, then KQ32 only if a device trace justifies
its register cost. Retain the original as a third reference. Capture identical
operands and the first score, mask, peak, PV, mass, history and gate deltas
on the exact runtime compiler. Stop for unexplained changes. An explained
FP32 order difference still fails the old exact comparison and requires a
separate [#137 evaluation in PR #143](https://github.com/n1024829/vllm-mi250/pull/143) quality study.
Keep the current reader gate and default. Drop these probes for rollback.
