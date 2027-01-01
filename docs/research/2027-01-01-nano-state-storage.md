# Keep Nano’s recurrent carry in FP32

1 January 2027 · [#410 registration](https://github.com/n1024829/vllm-mi250/issues/410#issuecomment-8283837843) · offline screen at `441a25f3`

**Stop before introducing a lossy cast.** Storing the last GDP layer’s matrix
in BF16 would release zero mapped blocks. Existing MI210 profiles do not
establish a path to saving 1% of 4K time to first token (TTFT) or short
decode after conversion. No candidate ran. State drift, answers, peak
allocation and performance under BF16 storage remain unknown.

The comparison covers TP1, target only, no prefix sharing. Change only
the persistent write and subsequent reload at layer 70. Keep FP32 updates
and intermediates, decay, gates, convolution history and sparse pages.
At this last recurrent layer, [#405](2026-12-31-nano-layer-sensitivity.md)
found no downstream membership change from its K or V perturbations, yet
both reached state at all six checks. This motivates limiting exposure.
It gives no assurance about storage rounding. Require one extra complete
4K request at fixed mapped budget or the 1% phase saving, with at most
2% regression elsewhere and all quality and lifecycle gates intact.

## Why the physical saving is zero

The [cache contract](../../src/vllm_cdna2/models/mistral5_nano/integration.py)
uses 24 × 64 × 128 FP32 words (786,432 bytes) and 3 × 16,896 BF16
history entries (101,376 bytes) per GDP layer. Halving one matrix
saves 393,216 payload bytes per request. The remaining 31 layers
still require full-size groups of eight. Each full group needs
7,102,464 bytes, more than 1,344 × 5,280. The next 64-token boundary
gives 1,408 tokens and a shared stride of 7,434,240 bytes. Even perfect
packing of the resulting 28,016,640 recurrent bytes exceeds three strides.
The current uniform dtype contract would also need a change to represent
a mixed pool. Granting free placement in the existing groups still saves
no pages.

Charge one null block plus four state blocks and ceil(length / 1,408)
sparse blocks per request. Round the combined segment up to 2 MiB.
These are minimum cache demands, independent of worker peak allocation.

| Tokens each | Requests | Blocks in either case | Mapped bytes in either case | FP32 state padding | Padding after cast |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 8 | 60,817,408 | 1,327,104 | 1,720,320 |
| 4,096 | 4 | 29 | 216,006,656 | 5,308,416 | 6,881,280 |
| 262,144 | 1 | 192 | 1,428,160,512 | 1,327,104 | 1,720,320 |
| 262,144 | 4 | 765 | 5,687,476,224 | 5,308,416 | 6,881,280 |

Rechecked [12297](2026-12-26-nano-cache-budget.md) in both directions,
[12555 and 12524](2026-12-28-nano-cache-memory.md) in both orders or
chunk sizes. The [calculator](../../scripts/nano_cache_budget.py) matches
664, 700, 710 and 837 committed blocks at 4,936,695,808, 5,205,131,264,
5,278,531,584 and 6,224,347,136 mapped bytes respectively. Removing one
byte of budget loses a block in each case. The four-slot graph at 664
blocks still falls 101 blocks short of four 256K requests. Another 4K
request costs seven blocks. Summing aliased views would overstate savings.

## Traffic at the scheduler boundary

Count logical matrix accesses from source. Neither trace measures HBM
traffic. Each warm call reads and publishes one matrix per layer. At
layer 70 the pair drops from 1.5 to 0.75 MiB before conversion costs.
Across eight prefill chunks the saving would be 6 MiB, plus 384 KiB for
one cold clear. Across 63 short decode steps it would be 47.25 MiB.
As a separate ceiling, narrowing all 32 matrices could save 12 MiB of
payload per request and 24 MiB of persistent traffic per warm call.
That would require a different policy and a fresh layout study.

- [Prefill](../../src/vllm_cdna2/models/mistral5_nano/prefill.py) loads
  the matrix once per chunk, carries it through the token loop and emits
  one final FP32 temporary. [The caller](../../src/vllm_cdna2/models/mistral5_nano/model.py)
  copies it back. The temporary write and read remain. Multiplying state
  transfers by prompt tokens would overcharge the boundary.
- [Graph decode](../../src/vllm_cdna2/models/mistral5_nano/ordered_graph.py)
  gathers and scatters with index_select and index_copy_. Each also
  touches a temporary. [Inside recurrence](../../src/vllm_cdna2/models/mistral5_nano/ordered_device.py)
  decay reads and writes one matrix, each of three updates reads twice
  and writes once, and readout reads once. Those 12 matrix accesses
  stay FP32. Separate BF16 gather and scatter with explicit casts would
  cost two matrix equivalents for the BF16 copies plus three for the
  two conversions, against four for the original FP32 copies. Fusing
  conversions could avoid that extra traffic.

## Timing evidence and its limits

Replayed the original receipt checks for [13216](2026-12-31-nano-conv-profile.md)
and [13217 and 13229](2026-12-31-nano-narrow-two-pass.md). See the linked
reports for revisions, checkpoint, image, wheels, dispatch, outputs,
allocator peaks and rollback. Clean medians (minimum–maximum) below use
three samples per worker. B1 starts with 4,088 and B2 with 3,968. Each
of two separate traces per worker and input has eight chunks of 32 calls.

| Input | B1 TTFT s | B2 TTFT s | All recurrence across four traces, ms |
| ---: | ---: | ---: | ---: |
| 3,968 | 12.237 (12.237–12.244) | 12.225 (12.225–12.227) | 869.972–870.451 |
| 4,088 | 12.401 (12.396–12.404) | 12.399 (12.392–12.402) | 895.792–896.766 |

The required saving is at least 122 ms. Even the entire recurrent
interval averages only 27.19–28.03 ms per layer, including all updates.
The trace aggregates layers and excludes the final copy from that
interval. It cannot establish the specific reload or publication time.

For short decode the installed narrow medians in both orders span
31.843–32.078 tokens/s (individual trials 31.836–32.084). Saving 1%
requires 312–314 µs per step. Rechecked the [older 12944 trace](2026-12-30-nano-panel-residual-profile.md)
with its corrected reader. In each aligned replay the FP32 small-index
select and four-byte index-copy symbols each occurred 32 times. Neither
appeared in the 20 largest kernel totals. The twentieth totals were
366.505 µs for English and 368.588 µs for code. Thus the mean combined
time across layers was at most twice that cutoff divided by 32, under
23.04 µs per layer before any casts. This is a bound on a mean in a
different graph. Neither the layer 70 maximum nor current narrow
latency can be inferred from it.

Keep the reference unchanged. Reopen only with evidence of a physical
capacity gain or attributable phase cost sufficient to cover conversion.
Any new experiment needs [ADR 0003](../decisions/0003-nano-format-quality.md)
registration per length, #389 controls above 4K, isolated state,
cancellation and refill checks and fresh rollback from tokens. Preserve
#390 and the earlier [failed reload](2026-12-28-nano-state-decode.md).
