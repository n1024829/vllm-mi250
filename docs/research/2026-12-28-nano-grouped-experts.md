# Grouped Nano expert prefill on MI210

## Diagnostic crossover, 28 December 2026

**Recorded routes first passed the cost gate at 32 rows.** Across all
three routing patterns the first passing size was 128. Grouping changed
BF16 words even with the original publisher weights and gains. Keep the
ordered reference and use 128 as the minimum for further diagnostics.
[The earlier ordered grouping loss in 23 of 24 cases](https://github.com/n1024829/vllm-mi250/issues/68)
and all previous numerical failures still apply.

[Registered comparison](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8144324148).
Job step `12703.3` completed 0:0 in 5m20s with one gfx90a MI210.
Another experiment occupied the second GPU. The parent job later failed
on an independent step. Private integration `4cf760f7a7b25b2b211fed68ed911a5a372c6e78`
used the [packed expert checks](https://github.com/n1024829/vllm-mi250/commit/f7fbfe0b76cdc480d7aca75079bae38655c90afd)
and [ordered prefill](https://github.com/n1024829/vllm-mi250/pull/125).
Runtime image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256 `0e7ac2c8f1d3e2bf89ec65a29bb15b9822fa8f6152acdaa7bae970962493b330`.

### Where grouping pays for padding

Capture the 512-row repeated prompt on the single-device ordered path
with `wide16_expert128`. At layers 5, 34 and 66 save the activation,
ten expert IDs and gains per row and the ordered result. Slice the same
inputs to each test size. Keep the selected IDs, repeat the first row's
IDs to concentrate traffic, or assign consecutive IDs wrapping at 512
to separate adjacent rows. Preserve the original gains and slot order.
The latter two patterns test the kernels with synthetic assignments.

All 90 layer, size and route combinations passed the structural checks.
One and four rows used exact fallback. For each larger case, time a
control, grouped, grouped, control sequence with a warmup and seven
GPU event measurements per arm. Grouped time includes device alignment
of the selected routes, packed MXFP4 and E8M0 reads and conversion,
both projections, activation and the final weighted combine. Router
scoring and top-ten selection preceded both arms. Above 16 rows the
control dispatched two streamed ordered projections per block.

Each range spans the six grouped/control median ratios across layers
and orders. The gate requires every ratio to be at most 0.90. The
last column gives the median fraction of assigned slots in the active
padded tiles for recorded routes. The tile height doubles at 256 rows.

| Rows | Recorded | Concentrated | Disjoint | Useful slots |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.613–0.913 | 0.366–0.374 | 0.917–0.967 | 7.8% |
| 17 | 0.659–1.132 | 0.282–0.288 | 1.351–1.480 | 10.7% |
| 32 | 0.447–0.821 | 0.173–0.178 | 1.181–1.317 | 16.5% |
| 64 | 0.302–0.496 | 0.125–0.127 | 0.868–0.966 | 26.7% |
| 128 | 0.214–0.304 | 0.094–0.095 | 0.565–0.649 | 43.2% |
| 256 | 0.173–0.196 | 0.073–0.074 | 0.351–0.393 | 40.4% |
| 504 | 0.128–0.145 | 0.077–0.078 | 0.208–0.222 | 56.9% |
| 512 | 0.129–0.145 | 0.076–0.077 | 0.205–0.219 | 56.7% |

At 512 rows, each layer has 5,120 assignments. The arithmetic mean of
the three useful fractions is 55.4%. Below are medians in milliseconds
with min–max in parentheses for recorded routes. A is ordered, B is
grouped. Alignment is a separate measurement already included in B.

| Layer | Experts | Padding | Alignment | A1 | B1 | B2 | A2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 189 | 3616 | 0.061 (0.060–0.073) | 30.770 (30.765–30.774) | 4.238 (4.221–4.253) | 4.234 (4.220–4.251) | 30.772 (30.768–30.777) |
| 34 | 204 | 4928 | 0.061 (0.060–0.071) | 30.768 (30.759–30.789) | 4.475 (4.450–4.489) | 4.460 (4.429–4.489) | 30.760 (30.755–30.781) |
| 66 | 170 | 3904 | 0.068 (0.062–0.072) | 30.718 (30.709–30.725) | 3.959 (3.945–3.988) | 3.980 (3.952–4.013) | 30.713 (30.705–30.729) |

At 512 recorded rows both arms used 92,536,832 bytes of shared scratch
and 786,432 output bytes. The grouped arm requested 86,596 route bytes,
raising peak allocation by 90,112 bytes above the per-arm starting point.
The maximum total allocation in these tests was 57,260,450,816 bytes.
The device permutation covered each live slot once under its assigned
expert. Both W1 and W2 dispatched BF16 matrix instructions with FP32
accumulation. The 16×16×16 and 32×32×8 kernels reported 56 and 60
registers respectively, 2,048 and 4,096 bytes of LDS and zero spills.

### Exactness failures and rollback

Across the three 512-row recorded cases, 12 W1 BF16 words changed.
Recomputing W2 with the same activated W1 input as the grouped path
found 222 differences. Comparing the complete W1 through W2 paths
also found 222 differences. These counts can overlap. The combined
result changed in 14 of 1,179,648 BF16 words, maximum absolute change
0.00390625. The selected inputs, IDs and gains stayed unchanged.

At the first and largest disputed W1 and W2 locations, deduplicate
indices, unpack the original weight row and recompute each dot in
FP64. Both results were within the conservative FP32 summation plus
BF16 store bound at all nine selected locations. After FP64 → FP32 →
BF16 rounding, eight matched ordered and one matched grouped. The
sample deliberately selects disagreements and cannot estimate quality.
The ordered rerun restored the block outputs. Five reference cases and
the restored eight-decision generation passed, including scores.

### End-to-end question

For 4,088 tokens the [uninstrumented baseline](https://github.com/n1024829/vllm-mi250/blob/1c636a3/docs/research/2026-12-28-nano-qkv-prefill.md)
in job `12683` gave first-token medians of 22.10–22.11 s. In the
separate profile in job `12699`, the 448 streamed expert kernels
took 6.831 s of 22.181 s GPU busy time. The profiler used the same runtime,
private `97b24649a018da7cc70f6522ef3f8bb8228c1594`, wheel SHA-256
`429ccbe18738f1fb35de5ada24dda4e3c3619428fd7bc87ab81c2772e145f7e5`
and `wide16_expert128_qkv`. If all eight chunks and 28 expert layers
made those kernels seven times faster and all other costs held fixed,
the implied first-token time would be about 16.25 s. This estimate uses
a profiled subset of the block and assumes full transfer to the live
model. It makes no prediction about single-token decode.

Require a separate comparison of live routes, later states, token
decisions and rollback. Numerical qualification under
[#105](https://github.com/n1024829/vllm-mi250/issues/105) and paired
model timings are outstanding. No serving dispatch changes here.
