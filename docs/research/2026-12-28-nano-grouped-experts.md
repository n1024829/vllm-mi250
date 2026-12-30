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

## Propagation through the target

In job 12727, all 24 output tokens matched the ordered controls.
Nevertheless, on the 512-token input, **59.8% of routed token-layer
pairs selected a different set of experts**. The unrepaired path fails
exact agreement. The generated tokens alone would hide the failure.

### Method

28 December 2026 UTC, one MI210, TP1, no MTP or prefix reuse. Private
integration `bff67970ed6a5e4f9a3a7bff90753aee5f311c1e` on `8f0c2d6`
with the grouped diagnostic and [ordered QKV](https://github.com/n1024829/vllm-mi250/pull/167).
Same image as 12703.3, wheel
`7426516adc1d2eb9e5066df15592d5b6dcd4833426ae074c4412571a716eef4c`.
58 draft CPU tests, three runtime CPU tests and ten GPU tests passed.
No visible allocation overlapped the job on this host.

Use the [repeated English, code and French inputs](https://github.com/n1024829/vllm-mi250/blob/8f0c2d6/scripts/nano_prefill_compare.py#L109)
and take eight greedy tokens with EOS ignored. Run ordered, trial,
ordered again at each length. Keep one-row decode ordered. At 127
prompt rows the trial falls back and every recorded value matches.
At 128 and 512 rows, execute 28 W1 and 28 W2 grouped projections per
prompt. Verify `v_mfma_f32_16x16x16bf16_1k` at 128 and
`v_mfma_f32_32x32x8bf16_1k` at 512, with no spills. Check the packed
permutation and preserve inputs and gains. Recompute the route and
gains from the trial's own logits and verify the ten-slot accumulation.

### Same-input arithmetic

At each layer, recompute the expert block in the original order with
the trial's input, IDs and gains. For W2 alone, also repeat the ordered
projection on the trial's intermediate activation. The counts below
are BF16 words that differ. A combined word is one output after mixing
the ten experts.

| Rows | W1 | W2 on same input | W2 including W1 | Combined | Combined words checked |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 10 | 620 | 620 | 56 | 2,752,512 |
| 512 | 35 | 2,483 | 2,487 | 177 | 11,010,048 |

At both lengths the first local discrepancies occur in layer 5.
For each disputed matrix, sample the first and largest error, counting
coincident positions once. Every sampled result fell within the FP32
summation and BF16 store bound above. Of 62 selected FP64 probes at
128 rows, rounding through FP32 to BF16 matched ordered in 41 and
grouped in 21. At 512 rows the split was 53 and 26 of 79. Neither
order consistently produced the nearer rounded value. These selected
probes cannot bound errors on the remaining dots.

### Downstream effects

Now compare the complete trial trajectory with independent ordered
execution. Residuals first differed at layer 5. Recurrent memory and
router gains changed at layer 7, followed by convolution history and
expert membership at layer 9. Sparse indices stayed fixed, but seven
of eight attention outputs changed. The table counts a change once per
token and routed layer, even when several of the ten IDs changed.

| Rows | Membership changes | Order or membership changes | Total pairs | Largest original 10th to 11th gap on a changed set |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1,634 | 2,573 | 3,584 | 0.10221 |
| 512 | 8,573 | 11,604 | 14,336 | 0.11540 |

At 512 rows, the membership counts were 0, 0, 16, 242, 408, 408 and 332
in layers 5, 7, 9, 21, 39, 52 and 66, respectively. Differences propagated
well beyond the first disputed dots. The boundary gap uses the original
biased routing scores. Matching the routing algorithm on new logits does
not imply matching the old choices.

Compute log-softmax in FP64 on all 262,144 logits at each decision.
KL is ordered to grouped. The log-probability change uses the ordered
winner. Margins are the original top-two logit gaps.

| Rows | Smallest margin | Mean KL | Maximum KL | Largest absolute log-probability change | Smallest top-10 overlap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4.590 | 0.000205 | 0.000807 | 0.004443 | 7 |
| 512 | 4.550 | 0.000101 | 0.000656 | 0.001047 | 7 |

Five controls passed. The ordered rollback restored all recorded
intermediates, IDs, scores, top two and length stops at every length.
The small number of high-margin decisions, related prompt prefixes and
forced output length preclude conclusions about quality or stopping.
Exclude these instrumented runs from timing. Test selective ordered
repair separately and retain these failures under ADR 0002.

## Selective repair with 32-wide loads

Job 12731 on 29 December 2026 UTC at private
`18741f4cc9200aed9485aa68b0fe940780a2d192` used the same image and
wheel `df365d513177e5badcbf22cabbdabbf1b739b5eb5468fc94c131970ff15e6709`.
One MI210, no overlapping allocation. The [screen](https://github.com/n1024829/vllm-mi250/blob/eb809c4/scripts/nano_grouped_repair.py)
restored **every tested word** but made the block slower on recorded
routes. Reject this implementation. The full-model timing condition
was not met.

For each grouped dot, accumulate its signed value and the sum of
absolute products using BF16 MFMA with FP32 accumulators. Mark a word
if the two ends of the interval around that value round to different
BF16 words. The radii are empirical. The W1 radius
is the larger of |value| / 32768 and mass / 1048576. For W2 use
|value| / 8192 and mass / 524288. Recompute eight adjacent columns
in the original four-lane FP32 order whenever any is marked. This
screen cannot prove exactness on other inputs.

The repeated half-ULP stress case and its nearby control passed.
Across all 18 cases, there were 53 disputed W1 and 994 disputed W2
words before repair. W2 uses the same prepared input on both sides.
None escaped block repair. W1, W2, the cascade through activation and
the mixed result matched exactly after repair. The compiler reported
no spills. The ordered repair used separate FP32 multiply and add for
accumulation. Four mixed operations scaled packed inputs with a zero
addend. The original routes, gains and inputs survived the comparison.
The final ordered generation restored the scores and top two.

### Cost including repair

Use the same layers 5, 34 and 66, alignment, weight unpacking and
combination as above. Seven device event samples per arm after warm-up.
The ranges below span the three layer medians in each order. A is the
streamed ordered block. B includes estimation, flags and repair.
The [gate](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8157874488)
requires every B/A ratio at or below 0.90 with at most 24 MiB extra.

| Rows | Routes | B/A in A then B | B/A in B then A | Extra peak bytes |
| ---: | --- | ---: | ---: | ---: |
| 128 | Recorded | 1.1410–1.3345 | 1.1414–1.3346 | 5,281,792 |
| 256 | Recorded | 1.2396–1.4147 | 1.2635–1.4207 | 10,562,560 |
| 504 | Recorded | 1.2100–1.3219 | 1.2071–1.3196 | 21,059,072 |
| 512 | Recorded | 1.2087–1.3236 | 1.2124–1.3228 | 21,059,072 |
| 512 | Concentrated | 0.5303–0.5562 | 0.5299–0.5562 | 21,059,072 |
| 512 | Disjoint | 1.1329–1.1933 | 1.1346–1.1890 | 21,059,072 |

The separate upper bound for both masks and alignment reached
24,990,276 bytes. On recorded 512-row routes, 2.27–2.76% of W1 words
triggered recomputation of 16.78–20.07% of columns. For W2 those
fractions were 5.33–5.39% and 35.46–35.80%. Sparse flags can therefore
still incur substantial ordered work. The ordered control streams
128 input elements per load group, while this repair loads 32.

## Selective repair with 128-wide loads, 29 December 2026

**All 18 fixtures passed both the exact and cost checks.** On recorded
512-row routes, the expert block took 27.2–31.5% less time than the
streamed ordered control. This is a component result. The empirical
flags give no guarantee about other inputs.

[Original comparison](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8168682915)
at private revision `4ee6aa4f370eb585831293353ee681586c818f88`,
using the [updated repair](https://github.com/n1024829/vllm-mi250/blob/ef4ac81/scripts/nano_grouped_repair.py).
Change only the repair loop. Use the existing ordered stream to load 128
elements and split them into four groups of 32 for the original FP32
additions. Keep the eight-output mask, gain order and decision radii.

Job 12748 failed before timing. The instruction check rejected integer
multiply-add along with fused floating-point accumulation. No rollback
receipt was produced. [The offline reproduction](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8169411818)
identified two integer address calculations in W1. Job 12751 checked
the actual device instructions. W1 had exactly two `v_mad_u32_u24`
instructions and W2 had none. Both compiled loops had 35 FP32 additions
and 24 packed FP32 multiplies. Neither repair loop used a fused FP32
accumulation or a matrix instruction. The BF16 matrix instructions
executed in estimation. No spills were reported.

Job 12751 completed 0:0 in 6m09s, one MI210 without visible overlap.
Same runtime as above, wheel SHA-256
`bf77c28e4aba8c0bddac54ea9cda1a6cd028daf8cf9633e004ed41ae8fdbdae6`.
The repeated tie and adjacent control passed. All alignment, original
mask and discrepancy counts matched 12731. The 53 W1 and 994 W2
differences became zero, with no missed flags. The activation cascade,
mixed outputs, original inputs, five controls and rollback passed.

Use the same seven-sample A/B/B/A protocol and 0.90 cost ceiling.
The ranges span three layers. The largest conservative bound for
alignment and both masks was 24,990,276 bytes.

| Rows | Pattern | AB ratio | BA ratio | Peak increase (bytes) | Meets gate |
| ---: | --- | ---: | ---: | ---: | --- |
| 128 | Recorded | 0.7627–0.8671 | 0.7627–0.8648 | 5,281,792 | Yes |
| 256 | Recorded | 0.8014–0.8475 | 0.7998–0.8462 | 10,562,560 | Yes |
| 504 | Recorded | 0.6812–0.7246 | 0.6807–0.7243 | 21,059,072 | Yes |
| 512 | Recorded | 0.6849–0.7279 | 0.6862–0.7273 | 21,059,072 | Yes |
| 512 | Concentrated | 0.5644–0.5943 | 0.5638–0.5941 | 21,059,072 | Yes |
| 512 | Disjoint | 0.7212–0.7415 | 0.7208–0.7408 | 21,059,072 | Yes |

Recorded routes, 512 rows. Milliseconds per block, median (min–max).

| Layer | A1 | B1 | B2 | A2 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 30.946 (30.940–30.963) | 21.767 (21.723–21.830) | 21.793 (21.754–21.861) | 30.948 (30.940–30.958) |
| 34 | 30.934 (30.926–30.953) | 22.516 (22.494–22.560) | 22.500 (22.460–22.513) | 30.937 (30.933–30.941) |
| 66 | 30.878 (30.871–30.886) | 21.149 (21.116–21.188) | 21.188 (21.129–21.207) | 30.877 (30.870–30.879) |

Separate diagnostic event intervals on the same recorded inputs,
median milliseconds across five samples. These omit alignment,
activation and combination. They are outside the cost decision.

| Layer | W1 estimate | W1 repair | W2 estimate | W2 repair |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 4.320 | 5.061 | 4.215 | 7.893 |
| 34 | 4.927 | 4.671 | 4.801 | 7.795 |
| 66 | 4.454 | 4.327 | 4.342 | 7.769 |

Repair accounted for 56–60% of the sum of those four medians. Test the
current implementation across the model first. Only the 512-row groups
and separately checked 504-row tail can advance. Keep 384 rows and all
decode work ordered. The original propagation failures and the #105
quality requirement still apply.

## Full-model test of streamed repair

On 29 December 2026 UTC, job 12754 used private integration
`f243c056df2d4d9f98de7eff471de36e374fcddc`. Add the
[screen and repair helpers](https://github.com/n1024829/vllm-mi250/tree/ef4ac81/scripts)
and their tests to [the signed panel worker from #169](https://github.com/n1024829/vllm-mi250/blob/c0ae4f5/docs/research/2026-12-28-nano-cold-panels.md#full-model-comparison-at-4k).
Runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel SHA-256
`0bfedca013722a3902c64cde5c997711301f846b024a516a02f8c0b2e7f18395`.
In the pinned image 58 draft CPU, five runtime CPU and 14 GPU checks
passed before the model test.

Follow the [registered comparison](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8167150242)
on one MI210. TP1, 4K graph replay, one request, 512-token chunk
budget, prefix reuse and MTP off. Both arms use ordered QKV and the
16 × 16 signed panels from 12742. A streams the routed projections
in order. B changes only the 512- and 504-row calls. The 384-row tail
and all decode rows stay ordered. Use the same locked 4,088 + 8 and
3,968 + 128 histories, with EOS ignored for these fixed-length checks.

For B, scope the override to the call to `expert_block` with the
original projector and no prior alignment. Align live slots to 32 rows
with 512 experts. Supply the returned permutation, owners and end
pointer to both estimates. Use two waves for the 32 × 32 estimate,
one for the eight-column repair, one stage and fusion disabled.
Preserve the original preparation, activation, gains, slot order and
combination. Restore the original block on exit.

### Same-input checks before timing

In the pilot, verify slot ownership and the input, ID and gain buffers
on every eligible call. Compare each W1 and W2 on its actual input
against a second ordered projection. Check the BF16 bits after repair.
Recompute the mixture from the ten W2 slots and original gains in FP32.
The ordered, trial and restored answers matched tokens, top two, chosen
scores and stops. All four kernel specializations reported zero spills.
The estimates used BF16 MFMA with FP32 accumulators, 76 registers and
4,096 bytes LDS. Both ordered repairs used 88 registers and 2,048
bytes LDS with the same arithmetic checks as in 12751.

| Prompt | Blocks | Projection | BF16 words | Different before | Flagged | Revisited | Different after |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,088 | 224 | W1 | 4,688,445,440 | 374 | 121,383,042 | 884,475,136 | 0 |
| 4,088 | 224 | W2 | 879,083,520 | 19,515 | 47,816,080 | 316,887,688 | 0 |
| 3,968 | 196 | W1 | 4,110,417,920 | 362 | 110,209,736 | 801,094,192 | 0 |
| 3,968 | 196 | W2 | 770,703,360 | 18,289 | 42,530,064 | 281,108,344 | 0 |

All 38,540 differences were flagged directly. Per prompt the two
histories also agreed on 224 routing decisions, margins, gains and
mixtures, 352 residuals, 256 recurrent updates with convolution history,
64 sparse selections and attention outputs, and 640 signed panel inputs
and outputs. These counts refer to layer and chunk observations. The
audit included 28 ordered blocks on the 384-row tail. Both per-prompt
ordered rollbacks passed before timing.

Agreement here covers two histories. The empirical mask still lacks a
general error bound. Preserve the failures from 12727, 12731 and 12748.
The separate held-out evaluation in #105 remains necessary. The v2
retrieval prompts there have seven full 512-row chunks. They cannot
qualify the 504-row tail. The short v2 prompts exercise the fallback.

### Timing decision

**Retain streamed repair as the next experimental control.** The
allocation completed 0:0 in 32m28s without another visible allocation
on the node. Each fresh A/B/B/A worker passed five short controls,
cleared state, warmed each fixture once and ran it three times without
diagnostic hooks. The timing worker checked the fixed IDs, stop, graph
replay count and projection counters. Across eight chunks A had 448
streamed calls per case. B had zero on 4,088 and 56 on 3,968, matching
the 28 unmodified tail blocks. The medians below exclude warmup.
Ranges are minima and maxima at the displayed precision.

| Prompt + cap | Arm | TTFT s | Prompt tok/s | Decode tok/s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,088 + 8 | A1 | 17.193 (17.192–17.194) | 237.77 (237.75–237.79) | 11.176 (11.170–11.181) | 17.819 (17.818–17.821) | 55,217.09 | 55,486 |
| 4,088 + 8 | B1 | 14.949 (14.947–14.950) | 273.46 (273.44–273.50) | 11.181 (11.179–11.184) | 15.576 (15.573–15.576) | 55,217.09 | 55,486 |
| 4,088 + 8 | B2 | 14.944 (14.943–14.945) | 273.55 (273.54–273.58) | 11.188 (11.182–11.189) | 15.570 (15.568–15.570) | 55,217.09 | 55,486 |
| 4,088 + 8 | A2 | 17.203 (17.201–17.205) | 237.63 (237.60–237.66) | 11.177 (11.174–11.180) | 17.829 (17.828–17.831) | 55,217.09 | 55,486 |
| 3,968 + 128 | A1 | 16.693 (16.693–16.699) | 237.70 (237.62–237.70) | 11.151 (11.147–11.151) | 28.086 (28.082–28.089) | 55,217.09 | 55,486 |
| 3,968 + 128 | B1 | 15.080 (15.063–15.080) | 263.13 (263.13–263.42) | 11.134 (11.130–11.142) | 26.487 (26.462–26.490) | 55,217.09 | 55,486 |
| 3,968 + 128 | B2 | 15.054 (15.053–15.057) | 263.58 (263.53–263.60) | 11.165 (11.163–11.166) | 26.428 (26.427–26.434) | 55,217.09 | 55,486 |
| 3,968 + 128 | A2 | 16.706 (16.705–16.708) | 237.52 (237.49–237.54) | 11.144 (11.142–11.144) | 28.105 (28.101–28.105) | 55,217.09 | 55,486 |

On 4,088 + 8 the diagnostic TTFT reductions were 13.05% and 13.13%.
On 3,968 + 128 they were 9.66% and 9.89%. Both cases exceeded 3% in
each order with separated ranges and lower elapsed time. Decode moved
between −0.15% and +0.20%, within the 5% loss limit. Neither peak
allocation nor reservation increased. The temporary masks and alignment
storage fit under the existing peak. The component cost still applies.

The 4,088-token result saved about 2.25 s across 224 eligible blocks.
The shorter case saved 1.61–1.65 s across 196 blocks with different
routes. Measure the effect on each workload separately. Neither run
changes the target-only short graph benchmark in #104 or qualifies the
arithmetic for serving.

## Pack the flagged columns, 29 December 2026

[Plan before 12760](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8173365944).
A is the ordered control. B streams 128-wide loads and repairs all
eight neighbouring columns if any is marked. C uses the
[packed implementation](https://github.com/n1024829/vllm-mi250/commit/6213a64).
Within each 128-column tile, replace the byte mask in place with
ascending flagged offsets followed by 255. Each repair wave processes
up to eight offsets and writes only the selected columns.

Job 12760 ran on one MI210 in 6m21s without visible overlap.
Private integration `de4ba3d94285f9fe57fd490cb2a9dc6bb3d4b5ae`
used the same runtime as 12754 and wheel SHA-256
`9780e5ee9c7f1fae3d3f5f44f6381dfbef29430b520c9a33e76384bb2d70d045`.
The original 53 W1 and 994 W2 differences reproduced on the 18
fixtures from 12751. All were flagged. The sorted offsets matched,
unmarked words were untouched and both repairs recovered the ordered
projections and mixtures. The repeated tie, adjacent control, five short
controls and ordered rollback passed. The estimator used BF16 MFMA.
Both ordered repair loops still had the same FP32 instructions as in
12751. No spills were reported. C used 18 vector registers for packing
and 88 for repair, with zero and 2,048 bytes of shared memory respectively.

On recorded 512-row routes, the fraction of eight-column work issued
for W1 fell from 16.78–20.07% to 5.91–6.13%. For W2 it fell from
35.46–35.80% to 7.78–7.84%. The five diagnostic samples per layer
put the two packing steps at about 0.27 ms combined. Both B and C
peaked at 21,059,072 additional bytes. The conservative routing and mask
bound was 24,990,276 bytes, below 24 MiB.

### Three-way component timing

Warm each arm once and measure seven HIP event samples in A/B/C/C/B/A
order, including alignment, unpacking, both projections, repair and
combination. Each cell below shows the range of median ratios over
layers 5, 34 and 66. Require C at least 10% faster by time than each
control, with disjoint ranges on every layer in each order. Apply this
to every 512-row pattern and to the 504-row tail independently.

| Tokens and routing | Order | C/A | C/B | Layers passing |
| --- | --- | --- | --- | --- |
| 128 recorded | ABC | 0.553–0.630 | 0.724–0.747 | 3/3 |
| 128 recorded | CBA | 0.555–0.630 | 0.727–0.744 | 3/3 |
| 256 recorded | ABC | 0.609–0.631 | 0.745–0.761 | 3/3 |
| 256 recorded | CBA | 0.608–0.629 | 0.744–0.759 | 3/3 |
| 504 recorded | ABC | 0.495–0.532 | 0.706–0.733 | 3/3 |
| 504 recorded | CBA | 0.495–0.532 | 0.706–0.732 | 3/3 |
| 512 recorded | ABC | 0.497–0.534 | 0.707–0.734 | 3/3 |
| 512 recorded | CBA | 0.497–0.535 | 0.706–0.735 | 3/3 |
| 512 skew | ABC | 0.381–0.384 | 0.647–0.679 | 3/3 |
| 512 skew | CBA | 0.382–0.384 | 0.646–0.680 | 3/3 |
| 512 disjoint | ABC | 0.524–0.535 | 0.715–0.720 | 3/3 |
| 512 disjoint | CBA | 0.523–0.535 | 0.715–0.720 | 3/3 |

For the recorded routes at the two eligible widths, times are median
(min–max) ms. The columns keep the same meaning in reverse order.

| Layer | Rows | Order | Ordered A (ms) | Streamed B (ms) | Packed C (ms) |
| --- | --- | --- | --- | --- | --- |
| 5 | 504 | ABC | 30.455 (30.450–30.471) | 21.359 (21.333–21.377) | 15.074 (15.059–15.152) |
| 5 | 504 | CBA | 30.457 (30.448–30.464) | 21.346 (21.323–21.389) | 15.081 (15.030–15.090) |
| 5 | 512 | ABC | 30.936 (30.933–30.940) | 21.766 (21.731–21.783) | 15.384 (15.346–15.489) |
| 5 | 512 | CBA | 30.943 (30.935–30.949) | 21.750 (21.684–21.787) | 15.365 (15.336–15.432) |
| 34 | 504 | ABC | 30.461 (30.457–30.474) | 22.095 (22.078–22.145) | 16.205 (16.161–16.250) |
| 34 | 504 | CBA | 30.465 (30.461–30.469) | 22.130 (22.086–22.174) | 16.202 (16.179–16.242) |
| 34 | 512 | ABC | 30.951 (30.947–30.961) | 22.546 (22.488–22.558) | 16.538 (16.519–16.600) |
| 34 | 512 | CBA | 30.947 (30.941–30.962) | 22.522 (22.485–22.531) | 16.543 (16.474–16.564) |
| 66 | 504 | ABC | 30.407 (30.397–30.419) | 20.701 (20.668–20.740) | 15.146 (15.126–15.182) |
| 66 | 504 | CBA | 30.396 (30.389–30.405) | 20.717 (20.638–20.763) | 15.138 (15.134–15.170) |
| 66 | 512 | ABC | 30.883 (30.880–30.895) | 21.176 (21.134–21.213) | 15.550 (15.512–15.609) |
| 66 | 512 | CBA | 30.890 (30.879–30.898) | 21.164 (21.128–21.210) | 15.533 (15.486–15.546) |

Both widths passed. Test 512 and 504 in the model against the
12754 streamed repair, leaving the 384-row tail and decode ordered.
This screen does not extend dispatch to 128 or 256 rows. It cannot
establish a model gain or replace the #105 quality checks.

## Packed repair in the full model, 29 December 2026

**Keep the packed repair for independent numerical tests.** On
4,088 + 8 the medians reached 13.561–13.562 s to first token in
both orders. That is 9.23–9.37% below the previous streamed repair
in this comparison. On 3,968 + 128 the reduction was 8.27–8.50%.
These are diagnostic results. The empirical mask still needs the
independent #105 checks. No change to serving or the ordered fallback.

[Predeclared comparison](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8173935143).
Job 12762 completed 0:0 in 33m45s on one MI210 without visible
overlap. Use the same setup, runtime, lock, graph, signed panels
and fixtures as 12754. Private integration
`d77c0176386362ddc918e17c4f5eadf676be2079` adds the two files changed
by [6213a64](https://github.com/n1024829/vllm-mi250/commit/6213a64)
to `f243c05`. Wheel SHA-256
`416fe779b2f00cfc5331c225493997fd70d3c517f6fd6a8b25dc96756fbfaeb1`.
The same job passed 58 draft CPU, five runtime CPU and 16 GPU checks.

In this pairing A uses the streamed repair from 12754 and B uses
packed offsets. Only 512 and 504 rows use grouped projections. The
384-row tail and decode stay ordered. Check both against the ordered
expert path before timing. Require the exact 12754 prompt and history
digests, projection counts, routing and discrepancies per block.
Check sorted offsets, untouched clear words, exact projections,
mixtures, outputs, scores, top two and stops. All checks passed,
including both ordered rollbacks, actual BF16 matrix instructions,
ordered correction and zero reported spills.

| Prompt + cap | Grouped blocks | Projection | Differences before repair | Missed | Work in A | Work in B |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 4,088 + 8 | 224 | W1 | 374 | 0 | 18.86% | 6.04% |
| 4,088 + 8 | 224 | W2 | 19,515 | 0 | 36.05% | 7.90% |
| 3,968 + 128 | 196 | W1 | 362 | 0 | 19.49% | 6.08% |
| 3,968 + 128 | 196 | W2 | 18,289 | 0 | 36.47% | 7.98% |

Work counts columns in issued eight-column repair groups divided by
the projection output size, including masked lanes. All 38,540
pre-repair differences remained visible in the audits. Both repairs
recovered every tested word.

### Timings against the previous winner

Use fresh A/B/B/A workers, one excluded warm-up and three unprofiled
trials for each prompt and arm. Report median (min–max) for each metric,
plus maximum allocated and reserved memory across measured trials.

| Prompt + cap | Arm | TTFT s | Prompt tok/s | Decode tok/s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,088 + 8 | A1 | 14.941 (14.938–14.942) | 273.60 (273.59–273.67) | 11.171 (11.170–11.176) | 15.568 (15.564–15.569) | 55,217.09 | 55,486 |
| 4,088 + 8 | B1 | 13.562 (13.560–13.565) | 301.43 (301.36–301.48) | 11.162 (11.161–11.164) | 14.189 (14.187–14.192) | 55,217.09 | 55,486 |
| 4,088 + 8 | B2 | 13.561 (13.560–13.562) | 301.44 (301.43–301.47) | 11.199 (11.197–11.204) | 14.186 (14.185–14.187) | 55,217.09 | 55,486 |
| 4,088 + 8 | A2 | 14.964 (14.963–14.965) | 273.19 (273.18–273.21) | 11.167 (11.162–11.168) | 15.591 (15.590–15.591) | 55,217.09 | 55,486 |
| 3,968 + 128 | A1 | 15.059 (15.058–15.061) | 263.49 (263.47–263.52) | 11.118 (11.118–11.119) | 26.481 (26.481–26.483) | 55,217.09 | 55,486 |
| 3,968 + 128 | B1 | 13.814 (13.813–13.814) | 287.25 (287.25–287.26) | 11.122 (11.120–11.122) | 25.232 (25.232–25.234) | 55,217.09 | 55,486 |
| 3,968 + 128 | B2 | 13.798 (13.794–13.800) | 287.58 (287.54–287.66) | 11.155 (11.154–11.156) | 25.183 (25.181–25.184) | 55,217.09 | 55,486 |
| 3,968 + 128 | A2 | 15.080 (15.078–15.081) | 263.13 (263.12–263.17) | 11.124 (11.122–11.125) | 26.497 (26.493–26.500) | 55,217.09 | 55,486 |

Every comparison exceeded 3% lower median TTFT with separated ranges.
Median elapsed time fell on both inputs in both orders. Decode moved
between −0.085% and +0.286%, within the 5% loss limit. Neither peak
allocation nor reservation increased. The limit was 24 MiB extra.

For 4,088 + 8, dividing the paired TTFT savings by 224 gives
6.16–6.26 ms per eligible block, consistent with the earlier 5.6–6.4 ms
estimate. This division averages the full request change. It cannot
separate individual layers. The independent v2 retrieval inputs in
#105 cover 512-row chunks. Keep the 504-row result diagnostic.

## Held-out quality of packed repair at 512 rows, 29 December 2026

### What the draw tests

Only the retrieval slice reaches the new arithmetic. Each of its 88 trial prompts evaluates seven 512-row chunks at 28 layers, once under teacher forcing and again in free generation. That gives 392 grouped blocks per prompt. The 264 shorter prompts test fallback and cannot increase the effective sample size for the new arithmetic. The 504-row tail stays outside this claim.

Use candidate `6213a64cc4001ec19e6b77c175eab3cc41f02607` in private integration `c6164d5e558c19cd75d22edce8e71e2427508797` with the [fixed v2 checks](https://github.com/n1024829/vllm-mi250/blob/47e6cce/docs/research/2026-12-28-nano-quality.md#fresh-inputs-for-a-new-arithmetic-candidate). Both arms use the ordered wide16_expert128 profile without the independent signed-panel study. Alternate launch order by prompt. The trial groups only 512 rows. Require exact W1 and W2 recovery after packed repair, including comparison to the ordered implementation on the same live operands. Record differences before correction and reject missed flags, incorrect offset order, writes to unmarked words, score or decision differences and failed dispatch or rollback.

Job 12767 checked tokenizer identities and disjointness before collecting responses. All 1,472 prompts across four draws and the two splits were distinct. The calibration digest is `22d26a0d28712fe70891837f9ab89d1748f50ac58478749e1cc73873fd836c6d`. The held-out digest is `8bf23218354e4ee5713c79882e49fb056b9735393e298f4f66c05dc27b9d70c2`. Require 55 covered natural answers in each slice of 88. For prose count natural stops. For the other slices count correct answers with a natural stop. Shared misses count against coverage even when the candidate exactly matches the reference.

[Ordered calibration 12771](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8176473170) had a shared retrieval miss. Keep job 12774 as interrupted by signal 9. [Recovery 12824](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8182154324) reproduced the saved anchors, completed the 16-pair draw and restored the stock worker. Both arms answered three of four retrieval cases correctly. All 512 teacher positions matched. Repair corrected 2,600 W1 and 160,224 W2 differences. The [separate positive control](https://github.com/n1024829/vllm-mi250/issues/105#issuecomment-8188944812) covered 352 pairs before admitting the held-out comparison.

### Full inventory

**Pass for this draw.** The 352 pairs matched exactly across 11,264 teacher positions and 57,853 free decisions. Both arms stopped naturally on all 352. Both answered the same 83 of 88 retrieval prompts correctly. All five shared errors remain in the denominator. The held-out check passed in each slice.

| Workload | Paired prompts | Teacher rows | Perplexity on both arms | Free decisions | Stops | Caps | Covered | Shared misses | Grouped blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 88 | 2,816 | 19.7931 | 28,527 | 88 | 0 | 88 | — | 0 |
| Code | 88 | 2,816 | 31.7955 | 10,532 | 88 | 0 | 88 | 0 | 0 |
| Reasoning | 88 | 2,816 | 43.6669 | 6,922 | 88 | 0 | 88 | 0 | 0 |
| Retrieval | 88 | 2,816 | 18.7789 | 11,872 | 88 | 0 | 83 | 5 | 34,496 |

| Projection | Words | Before repair | Flagged | Revisited | Packed | Escaped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 | 723,433,553,920 | 58,238 | 20,066,316,644 | 145,486,745,040 | 44,322,828,464 | 0 |
| W2 | 135,643,791,360 | 3,519,416 | 7,568,767,362 | 49,924,596,464 | 10,919,631,344 | 0 |

All four slices had zero mean and maximum KL, full top-ten overlap, zero median and tail error in the recorded log probabilities, zero perplexity change, zero high- or low-margin flips and no free-score differences. Prompt-level standard errors for mean KL, top-ten overlap and log perplexity ratio were zero within this draw. For zero paired failures among 88 independent prompts, the one-sided upper bound per workload is 4.86% at 95% simultaneous confidence over the four slices, using `1 − (0.05 / 4)^(1 / 88)`. This bound concerns prompt differences under the sampling assumptions. It does not bound individual dot errors or the model’s absolute error rate. A shared wrong answer is still wrong.

Each projection count covers all ten expert slots. Revisited counts eight-column groups before compaction. Packed counts the issued groups after compaction, including padding. All 3,577,654 observed pre-repair deviations were corrected. The audit found zero missed flags, escaped errors or changes to unmarked words. There was one compiled code record for each of the six kernels across all retrieval histories. The empirical mask still has no general error guarantee. Preserve the earlier counterexamples and the original ordered fallback.

### Hardware and rollback

Use one allocation of two MI210s per batch, with two exclusive TP1 steps, four CPUs per step. The parent, batch and both steps completed with exit code zero in all six allocations. Each step checked the same anchor and restored a fresh ordered worker. All 12 peak allocations were 58,152,810,496 bytes, with the same peak on rollback. Check the complete inventory before scoring. The quality code and driver match the versions merged at 8c7edd7.

| Allocation | Paired prompts | Step wheel SHA-256 |
| --- | ---: | --- |
| 12868 | 1–64 | `7f76d14c6f58fb088b25ec2c5d658567a0c65c2160597efb32bbb580387ad1a0` |
| 12870 | 65–128 | `bb56de3e3215b954671a5365e2781a31851d671bc2eb28c2d06e0a7000643b85` and `7ce1ce6cc1a523298d2bab96d413f1cf24c08048ae3a4405359421954712d600` |
| 12880 | 129–192 | `6082da902b0bf96608ceefb3860eec354a0b7056c0d36cf13fe65e59f77ff612` and `5847223271839bdcde7586305048cef63d3eafdfd3ee2147fee096e923863b8b` |
| 12884 | 193–256 | `8daee9a61569c8952494139e8fdcbbd95f29872293401af07fabb4e7cca920ba` and `4e592eb911bc4da49610d4710571a5c077b7826d121ff8ff50beee7f75319722` |
| 12887 | 257–320 | `490983d7650a3786adb5284f0c7ad94aeeb6f7d2f690a25873253ca1857a94a5` |
| 12891 | 321–352 | `ec9f519ba2722ebaf46ec7fc5a8ddd12294d6cc820da6c7dbe36e0f11c04de63` |

- Runtime image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Aggregate quality and correction digest `9f7bc8566f027be0abb8444986c42bbd1f9aa34f4b4e989484f38ca4588d8820`.

The earlier first-token measurements included a 504-row optimization on one prompt. Keep those timings diagnostic. The [registered follow-up](https://github.com/n1024829/vllm-mi250/issues/107#issuecomment-8200103233) tests the 512-row substitution alone on the matched 4K graph.

## Full 512-row blocks only · 29 December 2026 UTC

**Retain repaired grouping at 512 rows for further qualification.** In job 12902 the matched first-token reduction was 18.34–18.37% with 4,088 inputs and 17.26–17.27% with 3,968. The 504- and 384-row tails used the ordered streaming implementation. Earlier arithmetic failures and the limits of the empirical repair mask still apply.

Test [6213a64](https://github.com/n1024829/vllm-mi250/commit/6213a64) on one MI210 at TP1. Use signed prefill panels, packed attention and [the retained convolution and gated RMS graph](https://github.com/n1024829/vllm-mi250/pull/288) on both sides. A keeps ordered streaming. B changes only the seven full blocks across 28 routed layers. Check the 196 grouped executions per input against the full-block subset of 12762, including MFMA dispatch, repair counts and bitwise recovery. Verify state, sparse attention, routes, scores, top two, outputs and stops before timing. A2 starts a fresh ordered rollback.

Run A1 B1 B2 A2. Each row gives the median and range of three unscored trials after warm-up. Generate to the 4,096-token boundary.

| Input | Arm | TTFT (s) | Prompt tokens/s | Decode tokens/s | Elapsed (s) | Peak MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4088 | A1 | 17.165 (17.159–17.171) | 238.159 (238.071–238.238) | 14.379 (14.378–14.390) | 17.651 (17.646–17.658) | 55217.09 | 55486 |
| 4088 | B1 | 14.012 (14.010–14.014) | 291.744 (291.716–291.791) | 14.344 (14.334–14.365) | 14.500 (14.498–14.502) | 55217.09 | 55486 |
| 4088 | B2 | 14.028 (14.025–14.031) | 291.411 (291.346–291.471) | 14.357 (14.348–14.369) | 14.515 (14.513–14.519) | 55217.09 | 55486 |
| 4088 | A2 | 17.178 (17.178–17.185) | 237.975 (237.879–237.984) | 14.343 (14.323–14.361) | 17.666 (17.665–17.674) | 55217.09 | 55486 |
| 3968 | A1 | 16.676 (16.675–16.678) | 237.947 (237.920–237.954) | 14.442 (14.436–14.444) | 25.472 (25.468–25.473) | 55217.09 | 55642 |
| 3968 | B1 | 13.796 (13.796–13.814) | 287.621 (287.248–287.628) | 14.286 (14.286–14.302) | 22.686 (22.675–22.704) | 55217.09 | 55642 |
| 3968 | B2 | 13.806 (13.805–13.807) | 287.405 (287.383–287.424) | 14.288 (14.288–14.290) | 22.695 (22.693–22.696) | 55217.09 | 55642 |
| 3968 | A2 | 16.687 (16.685–16.693) | 237.787 (237.709–237.816) | 14.393 (14.393–14.396) | 25.509 (25.509–25.516) | 55217.09 | 55642 |

Private integration `57f2cea6a299cf46a4bafc4f8a33d3bd5db5b174`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `cd38a44c46f1ff5f3f6d66eaee5507da9a6947cb3d19290cb428d76b27792227`. The default profile uses checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and scalar indexing. No prefix reuse or speculation. Slurm recorded zero exit status and no visible overlapping allocations on the node.

TTFT ranges separated in all four comparisons. Elapsed fell 17.84–17.86% for eight outputs and 10.94–11.03% for 128. The latter paid 0.73–1.08% in steady decode, within the declared 5% bound. Peak and reserved memory did not increase. The measured gain applies to these prompt shapes and this graph. Keep the ordered fallback for untested widths and the existing serving default.
