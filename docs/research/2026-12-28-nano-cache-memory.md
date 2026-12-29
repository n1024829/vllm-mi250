# Nano target-only memory on MI210, 28 December 2026

**Keep the 1,408-token pages.** Even perfect packing would leave four
262,144-token requests 713,424,896 bytes over the mapped pool in the
four-slot graph experiment. One such request fits the cache budget. See
[#62](https://github.com/n1024829/vllm-mi250/issues/62) for the separate
question of retrieval quality and the supported limit.

## Per-rank accounting

The [packing rule](../../src/vllm_cdna2/models/mistral5_nano/integration.py)
groups eight sparse layers. Per token they store 8 × (128 index + 4 scale
+ 512 KV + 16 scales) = 5,280 bytes. Each of 32 GDP layers uses three
16,896-element BF16 history rows and 24 × 64 × 128 FP32 state values,
or 887,808 bytes. A slot therefore needs 28,409,856 recurrent bytes.
Eight layers require 7,102,464 bytes, just above the 7,096,320 bytes
provided by 1,344 tokens. Rounding up to the next multiple of 64 yields
a 7,434,240-byte block. All counts below exclude MTP. TP2 replicates the
cache per rank, so do not divide these estimates by two.

Charge a null block once, then four recurrent blocks and the rounded-up
number of sparse blocks per slot. The [budget study](https://github.com/n1024829/vllm-mi250/pull/92)
models one packed segment rounded up to 2 MiB. This reproduces the four
observed mappings. Recheck the segment count and granule on runtime changes.

| Resident tokens per slot | Slots | Useful KV | Useful recurrent | Sparse tail | State padding | Blocks incl. null | Minimum mapped bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4 | 86,507,520 | 113,639,424 | 2,703,360 | 5,308,416 | 29 | 216,006,656 |
| 262,144 | 1 | 1,384,120,320 | 28,409,856 | 6,082,560 | 1,327,104 | 192 | 1,428,160,512 |
| 262,144 | 4 | 5,536,481,280 | 113,639,424 | 24,330,240 | 5,308,416 | 765 | 5,687,476,224 |

In the same four-state-block layout, increasing the page to 1,536
tokens saves zero mapped bytes for a single 256K slot, saves 2 MiB
for four 256K slots, and **adds** 20 MiB for four 4K slots. At 1,600,
neither 256K case saves mapped memory. Larger pages cost at least
4 × (1,664 − 1,408) × 5,280 extra recurrent bytes per slot even before
paying for the larger null block. Eliminating **all** overhead at four
256K slots could save only 37,355,520 bytes. Changing the page contract
for this purpose does not justify the added risk to state addressing.

## Physical commitments and live allocation

| Job and mode | Committed blocks | Packed bytes | Mapped bytes | Peak allocated bytes |
| --- | ---: | ---: | ---: | ---: |
| 12297, four-slot eager | 700 | 5,203,968,000 | 5,205,131,264 | — |
| 12297 and 12555, four-slot graph | 664 | 4,936,335,360 | 4,936,695,808 | 58,130,514,944 (12555) |
| 12524, single eager, chunk 512 | 710 | 5,278,310,400 | 5,278,531,584 | 57,869,930,496 |
| 12524, single eager, chunk 256 | 837 | 6,222,458,880 | 6,224,347,136 | 57,482,100,736 |

The 12555 receipts agree in both orders for 3,968 + 128 tokens per
request. The four-slot budget requires 29 of the 664 committed blocks
at these lengths. Three byte counts describe the pool.

- The [accounting helper](../../src/vllm_cdna2/models/mistral5_nano/isolation.py)
  sums the elements of all 72 tensor views. For each block index the
  eight sparse views contribute 7,434,240 bytes and the 32 pairs of
  convolution and recurrent views contribute 28,409,856 bytes.
  Multiplying the sum by 664 gives the observed 23,800,479,744 bytes.
  The views share backing storage. The sum counts the same bytes more
  than once and cannot establish the virtual address reservation.
- Each physical block can serve sparse or recurrent pages. Charging the
  packed stride once per block gives 664 × 7,434,240 = 4,936,335,360
  bytes before mapping granularity.
- Rounding that extent up to 2 MiB adds 360,448 bytes, reproducing the
  4,936,695,808 bytes reported by the runtime. These are physical cache
  bytes. Account for the allocator separately.

- After the timed requests the allocator held 57,335,163,904 live bytes
  and 179,229,696 bytes of slack. Live allocation peaked 795,351,040
  bytes above the final reading. The separate reserved peak was
  58,651,049,984 bytes. Peak readings need not be simultaneous.
- Device free memory was 4,966,055,936 of 68,702,699,520 bytes.
  Subtracting final allocator reservation and mapped cache leaves
  1,285,554,176 bytes unattributed. The receipts do not isolate graph
  pools. The 36-block difference between eager and graph commitments
  in 12297 measures the change in cache budget.
- In 12524 both workers saw identical 262,016-token input and 128 forced
  outputs. Halving the chunk lowered peak live allocation by 387,829,760
  bytes but **increased** mapped memory by 945,815,552 bytes. Final free
  memory fell from 4,636,803,072 to 3,992,977,408 bytes. Compare live
  peaks at fixed chunk and pool size before crediting buffer reuse.

## Provenance

All measurements are TP1, one MI210, with runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
No change to the original layout, admission or serving configuration.

- [12297 budget](https://github.com/n1024829/vllm-mi250/blob/e335814/docs/research/2026-12-26-nano-cache-budget.md)
  at `59faeff`, wheel `3953c9facbc5e07494fb5285daba62a696c42d1a065b52b8efee456e712607e5`.
- [12555 graph](https://github.com/n1024829/vllm-mi250/blob/955aaa7/docs/research/2026-12-28-nano-four-request-mi210.md)
  at `f13e56c` with `27d3e5a` profiling helpers, wheel
  `1b19e776e2546a2b2b1d275343d54c860140587dc92da3a096aaf462233114ff`.
- 12524 at `e335814`, wheel
  `93dee31d58c313825c5c687c87053a052ed49d89ce2d54aad413b9b15942dc56`
  for 512 and `e00b79c1e0b6cf9c5dbf484b31ed0757abf00ab6b580166e6fb1d91cfefbc556`
  for 256. The synthetic chunk comparison only establishes consistency.

## Convolution scratch, 29 December 2026

**Peak live allocation fell by 339 MiB on one request. The steady
saving was zero.** A separate four-request screen saved 79.82 MiB
at peak with the same final live allocation. Neither change increases
the number of committed pages. The allocator can keep freed memory
in reserve, so device free bytes need not increase.

The original vector convolution materializes four FP32 products per
element before summing the taps and applying SiLU. At 512 × 16,896,
the product tensor alone needs 132 MiB. The fused kernel reads the
BF16 history and taps, accumulates in order and writes BF16 results.
It skips several intermediate allocations. The numbers below are
measured process peaks over the whole request. One cannot infer them
from the product tensor alone.

Step 12831.1 completed in 12 min 18 s on one MI210 in allocation
12831. Use the same image as above, private integration
`fa1c6fb687e9ea6f89830a12fe602c9e1899fdf3` and wheel SHA-256
`3dc31df8e74f83a027798e8dbe06c9f68b96cfded5c2cc094f111757c03f5596`.
The worker replaced the convolution on long prefill windows only.
Within each profile it ran original, fused, fused, original, with a
fresh graph for each pass. A second GPU in the allocation was doing
independent correctness checks. This screen establishes memory
behavior and parity only.

| Profile | Peak original, bytes | Peak fused, bytes | Final live in both, bytes | Mapped bytes |
| --- | ---: | ---: | ---: | ---: |
| 4,088 + 8, one slot | 57,814,354,944 | 57,458,922,496 | 57,244,734,464 | 5,257,560,064 |
| 4 × (128 + 8), four slots | 57,472,869,376 | 57,389,170,688 | 57,338,364,928 | 4,936,695,808 |

Both orders gave the same peaks. Peak reserved bytes fell from
58,344,865,792 to 58,026,098,688 in the one-slot worker. In the
four-slot worker they fell from 58,130,956,288 and 58,189,676,544
to 58,084,818,944 in both comparisons.

- One slot used the ordered QKV and streamed expert path. Each pass
  covered 224 windows of 512 and 32 of 504. Two extra passes checked
  all convolution outputs, histories, window outputs, recurrent
  states, expert IDs and gains exactly. All six passes agreed on
  output IDs, scores, top two and stop. All 707 blocks stayed mapped.
  Restoring the original path and the short control passed.
- Four slots used the original ordered graph with 664 blocks. All
  128 windows per burst had 128 rows. Each burst matched the solo
  state controls, preserved the sentinel and replayed the four-row
  graph six times. Both trials and the restored control matched the
  original outputs, scores and stops. Three cancellations, refill
  with four completions and the subsequent short burst passed after
  restoration.

## Warm graph and convolution scratch, 29 December 2026

On 4,088 input and eight output tokens, the fused convolution saved
**340.97 MiB at peak and 1.60–1.61 seconds to first token**. The
allocator held the same number of live bytes at the end. This
changes the cost of processing a prompt in an existing pool. It
provides no additional committed pages.

### Reproduction

Job 12854 used one MI210, TP1, PyTorch 2.13.0+rocm10.1.0, HIP
7.16.26385 and the runtime image above. Private integration
`9bbe190548d0782df2df7d76f4c4e19464a71617` produced wheel SHA-256
`a930d9618f0997b763f42fded854f0e5d131fb9686ebb73ad6227651c22a9192`.
Start at [f983208](https://github.com/n1024829/vllm-mi250/commit/f9832081f095e1c04be700269c403c30a9a0bd57).
Add [the signed panels](https://github.com/n1024829/vllm-mi250/blob/2366cf5/scripts/nano_cold_panels.py)
and [packed reads](https://github.com/n1024829/vllm-mi250/blob/f3e4a01/scripts/nano_packed_decode.py)
to the isolated worker. The model source matches main at `8ef0b57`.

Use the locked Nano checkpoint, tokenizer and
[qualification settings](../../src/vllm_cdna2/models/mistral5_nano/qualification.py)
at depth zero. Use a 4,096 context, 512 batched tokens, 0.94 memory
utilization and scalar index selection. Disable prefix caching and
speculation. Start a fresh worker for each profile.

- Set one slot and use `wide16_expert128_qkv` with the signed 16 × 16
  panels and packed decode in both arms. Use
  [repeated_prompt](../../scripts/nano_prefill_compare.py) with
  4,088 tokens, then eight forced output tokens. Verify 640 panel
  calls, 480 state and routing records, eight packed calls in warm-up
  and eight in capture. Require the exact output, scores, top two
  and stop from the earlier screen.
- Set four slots and use the original #69 graph with prefill
  optimisations off. Extend each short English, code, French and
  maths fixture to 128 using the same repeated prompt without a
  second beginning-of-sequence token. Run eight outputs per user.
  Compare all 40 layers with serial requests and check the null
  block, cancellation, refill and release.

A uses the original convolution. B wraps the target call with
[`prefill(target, engine)`](../../scripts/nano_prefill_memory.py).
Before timing, compare every BF16 output and history word in each
profile, check launch counts and require zero spills. Remove all
inspection hooks. Compare A1, B1, B2, A2 in the same worker. Clear
request state and reset peak counters for every trial. Warm each
period once, then measure three requests or bursts. Keep the same
body and vocabulary graphs through all four periods. The first
warm-up replays six steps, then 15 runs replay seven each for a
total of 111. Return to the ordinary worker and check outputs.

The [declared gates](https://github.com/n1024829/vllm-mi250/issues/72#issuecomment-8183419643)
apply independently in each order. Require at least 64 MiB lower
maximum peak live allocation, no increase in maximum final live
allocation, unchanged mapped memory and no regression above 5%
on elapsed time, total output throughput, first-token latency or
decode for any user. Report a latency gain only with disjoint ranges
in both orders. These are diagnostic timings. Times and rates are
medians with min–max. Allocation columns give maxima except for
minimum free memory. Output tokens/s includes prefill. Per-user
decode measures the seven intervals after the first token.

### One request

707 blocks mapped 5,257,560,064 bytes in both arms.

| Period | Peak live MiB | End live MiB | Peak reserved MiB | Min free MiB | Elapsed s | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 55217.09 | 54592.83 | 55486.00 | 3662.00 | 17.741 (17.738–17.744) | 0.451 (0.451–0.451) |
| B1 | 54876.12 | 54592.83 | 55486.00 | 3662.00 | 16.138 (16.137–16.139) | 0.496 (0.496–0.496) |
| B2 | 54876.12 | 54592.83 | 55486.00 | 3662.00 | 16.136 (16.135–16.137) | 0.496 (0.496–0.496) |
| A2 | 55217.09 | 54592.83 | 55486.00 | 3662.00 | 17.749 (17.747–17.749) | 0.451 (0.451–0.451) |

| Period | Request | TTFT ms | Decode tokens/s |
| --- | --- | ---: | ---: |
| A1 | 4,088 + 8 | 17180.2 (17177.3–17183.7) | 12.492 (12.488–12.493) |
| B1 | 4,088 + 8 | 15577.6 (15576.5–15577.8) | 12.483 (12.480–12.491) |
| B2 | 4,088 + 8 | 15575.6 (15574.7–15576.6) | 12.484 (12.483–12.485) |
| A2 | 4,088 + 8 | 17187.6 (17186.5–17188.5) | 12.488 (12.481–12.492) |

A1 then B1 passed. The peak saving was 340.967 MiB. The steady saving was 0.000 MiB.

B2 then A2 passed. The peak saving was 340.967 MiB. The steady saving was 0.000 MiB.

### Four requests

664 blocks mapped 4,936,695,808 bytes in both arms.

| Period | Peak live MiB | End live MiB | Peak reserved MiB | Min free MiB | Elapsed s | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 54894.48 | 54682.13 | 55282.00 | 3958.00 | 10.077 (10.067–10.095) | 3.176 (3.170–3.179) |
| B1 | 54802.94 | 54682.13 | 55282.00 | 3958.00 | 10.003 (9.996–10.009) | 3.199 (3.197–3.201) |
| B2 | 54802.94 | 54682.13 | 55282.00 | 3958.00 | 10.007 (9.986–10.020) | 3.198 (3.194–3.205) |
| A2 | 54894.48 | 54682.13 | 55282.00 | 3958.00 | 10.081 (10.077–10.082) | 3.174 (3.174–3.176) |

| Period | Request | TTFT ms | Decode tokens/s |
| --- | --- | ---: | ---: |
| A1 | Code | 8270.8 (8256.2–8284.1) | 3.866 (3.866–3.875) |
| A1 | English | 8270.8 (8256.2–8284.1) | 3.866 (3.866–3.875) |
| A1 | French | 8270.8 (8256.2–8284.1) | 3.866 (3.866–3.875) |
| A1 | Maths | 8270.8 (8256.2–8284.1) | 3.866 (3.866–3.875) |
| B1 | Code | 8193.3 (8188.3–8198.7) | 3.867 (3.867–3.871) |
| B1 | English | 8193.3 (8188.3–8198.7) | 3.867 (3.867–3.871) |
| B1 | French | 8193.3 (8188.3–8198.7) | 3.867 (3.867–3.871) |
| B1 | Maths | 8193.3 (8188.3–8198.7) | 3.867 (3.867–3.871) |
| B2 | Code | 8198.9 (8178.0–8209.3) | 3.872 (3.866–3.873) |
| B2 | English | 8198.9 (8178.0–8209.3) | 3.872 (3.866–3.873) |
| B2 | French | 8198.9 (8178.0–8209.3) | 3.872 (3.866–3.873) |
| B2 | Maths | 8198.9 (8178.0–8209.3) | 3.872 (3.866–3.873) |
| A2 | Code | 8271.5 (8270.1–8272.3) | 3.868 (3.868–3.875) |
| A2 | English | 8271.5 (8270.1–8272.3) | 3.868 (3.868–3.875) |
| A2 | French | 8271.5 (8270.1–8272.3) | 3.868 (3.868–3.875) |
| A2 | Maths | 8271.5 (8270.1–8272.3) | 3.868 (3.868–3.875) |

A1 then B1 passed. The peak saving was 91.534 MiB. The steady saving was 0.000 MiB.

B2 then A2 passed. The peak saving was 91.534 MiB. The steady saving was 0.000 MiB.

### Decision

Retain the isolated prefill helper for further evaluation. No
serving flag or default changes. Job 12854 completed in 18 min 49 s
with no visible overlapping allocation on this node. All 19 CPU
and two device cases passed. The one-slot audit verified all 256
fused calls. The four-slot audit verified all 128. Both matched
the original output and history words with zero kernel spills.
Three cancellations overlapped refill and all four users completed.
The final ordinary controls passed in both workers.

- One request reduced first-token latency by 9.33–9.38% and elapsed
  time by 9.03–9.08%. Median steady decode changed by −0.07% to
  −0.03%, with overlapping ranges.
- Four requests reduced first-token latency by 0.88–0.94% and
  elapsed time by 0.73–0.74%. The decode ranges overlapped. Each
  prompt had 128 tokens. This test makes no claim about four long
  prompts or their scheduling.
- Both profiles reduced the peak live allocation in each order.
  Neither increased free memory or changed the reserved peak. Keep
  the page budget and long-context admission estimates unchanged.
  The cold screen above recaptured a graph per pass. Use the warm
  measurements when assessing steady reuse.

For rollback, exit the prefill context, clear the graph and request
state, and restore the original ordered functions. Return to the
unmodified worker without either panel or packed-read override
for the short control.

## Private graph pools, 29 December 2026

The change in the number of committed pages between two workers
does not measure graph memory. Use the actual allocator segment
owners. Job 12858 ran the same two control workloads as 12854.
It used one MI210, the same image, private integration
`288df5e9b38b4a4c2bd67c1d3ec5311a65d86259` and wheel SHA-256
`49e1ad41abd0b62010993ad14563d1da7b364ae3e2d8f87d77d00d745195e974`.
Add [the accounting helper](https://github.com/n1024829/vllm-mi250/commit/23e69606d72b53fa66619ccbeec081ac5c9bb16a)
to the warm timing worker. Keep the original convolution in both
profiles. This is a separate instrumented run.

1. With the model resident and controls checked, clear the graph
   and request state, release idle blocks and synchronize.
2. Run the fixed request or burst once to capture and once to reuse.
   Require the same output digests and the same graph objects.
   Check six cumulative replays, then thirteen.
3. At each boundary group the segments of
   `torch.cuda.memory_snapshot(include_traces=False)` by the captured
   body and head pool IDs. Reconcile the global live and reserved
   totals and check both against separate, pool-filtered snapshots.
   Save only aggregate counters.
4. Invalidate the graph, clear state and collect unreferenced
   objects. Measure again before and after releasing idle blocks.
   Check that neither original pool owns any segments. Finally run
   the ordinary short controls and check checkpoint identity.

All values are MiB. Body and head are reservations. Shared records
a common pool just once if present. Graph live is part of total
live. Other reserved includes all reservations outside the two
currently identified pools, including idle blocks after invalidation.
The mapped KV pool is separate from PyTorch.

| Profile | Stage | Body | Head | Shared | Graph live | Graph reserved | Other reserved | Total live | Mapped | Free |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One | Empty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 54596.00 | 54511.81 | 5014.00 | 4844.00 |
| One | Capture | 24.00 | 52.00 | 0.00 | 1.01 | 76.00 | 54676.00 | 54592.83 | 5014.00 | 4550.00 |
| One | Reuse | 24.00 | 52.00 | 0.00 | 1.01 | 76.00 | 55410.00 | 54592.83 | 5014.00 | 3816.00 |
| One | Invalidated | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 55486.00 | 54511.81 | 5014.00 | 3822.00 |
| One | Released | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 54596.00 | 54511.81 | 5014.00 | 4712.00 |
| Four | Empty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 54692.00 | 54598.05 | 4708.00 | 5024.00 |
| Four | Capture | 78.00 | 54.00 | 0.00 | 4.02 | 132.00 | 54772.00 | 54682.13 | 4708.00 | 4724.00 |
| Four | Reuse | 78.00 | 54.00 | 0.00 | 4.02 | 132.00 | 55150.00 | 54682.13 | 4708.00 | 4346.00 |
| Four | Invalidated | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 55282.00 | 54598.05 | 4708.00 | 4358.00 |
| Four | Released | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 54692.00 | 54598.05 | 4708.00 | 4948.00 |

Both profiles passed the [accounting checks](https://github.com/n1024829/vllm-mi250/issues/72#issuecomment-8186079545)
and rollback in 10 min 8 s. The graphs used distinct pools. The
private reservations stayed at 76 MiB and 132 MiB on reuse. Just
1.01 MiB and 4.02 MiB were live at the measurement boundary. The
remaining space can hold working tensors during replay. It cannot
be reassigned safely from this observation.

Compared with the empty graph, total live memory rose by 81.02 MiB
and 84.08 MiB. About 80 MiB of each increase was outside the two
graph pools. After invalidation total live bytes returned to their
initial values. With no graph objects left, the snapshot counted
76 MiB and 132 MiB of fully inactive nondefault segments under
other reserved. Only releasing idle blocks returned the allocator
reservation to its initial size.

After release, device free memory was still 132 MiB lower for one
slot and 76 MiB lower for four. That difference is outside these
allocator and KV counters. Its cause is unresolved. Even recovering
the entire 132 MiB four-slot graph reservation would leave most
of the 713,424,896-byte deficit for four 256K slots. Test physical
commitment independently and retain the current admission rules.

## Committed cache for four 4K requests, 29 December 2026

**Lowering the reservation freed 3,926 MiB in both orders.** The
same 29 occupied blocks sufficed for the longest burst at both
settings. Allocator peak and steady live memory did not move.
This returns spare cache to the device by reducing the number of
committed pages. It does not reduce the bytes required per token.
Do not add this saving to the 256K capacity budget. That calculation
already assumes the larger pool is available to hold tokens.

### Method and checks

MI210 job 12733 ran for 33 min 17 s with the same runtime image
as above. Source 8f0c2d6, wheel SHA-256
`0f65d96d114491f3cef412f40638ef07d57c00b8c241e7a87b91fd152f56653c`.
Use the original ordered four-slot TP1 graph, 512 batched tokens,
4,096 context per slot, no prefix reuse or speculation. Keep the
original convolution, 1,408-token layout and extensible allocation.
Set GPU memory utilization to 0.94 (A) or 0.88 (B) in fresh workers
in A1, B1, B2, A2 order. Do not supply explicit block or byte overrides.

Before measuring, require at least 29 committed blocks. In A1 and
B1, run four simultaneous 3,968 + 128 requests. Each used at most
29 blocks in aggregate including the null block, with 109 graph
replays and no preemption. Output IDs, scores and stops agreed.
Each worker passed the short controls, state and isolation checks,
three cancellations, overlapping refill and cache release. The
offline checker now verifies the complete refill record between
each worker's state and page records. The original log printed
the outcomes without a repeated arm label.

After warmup, repeat the four short requests three times per worker
with 64 outputs each. Report medians and ranges. Require at least
3 GiB less mapped and 3 GiB more free, at most 4 MiB additional peak
allocation and no median regression over 5% in elapsed time, per-user
first token or decode in either order. The long checks only establish
admission and correctness. These short timings cannot estimate long
request latency.

### Allocation and delivery

The 72 overlapping tensor views count 35,844,096 bytes per block.
Their unique span is 7,434,240 bytes per block. Round the aggregate
up to a 2 MiB boundary for physical commitment. The table distinguishes
virtual reservation and overlapping views from this physical count.

| Arm | Blocks | Virtual MiB | View sum MiB | Mapped MiB | End live MiB | Slack MiB | Peak live MiB | Min free MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 664 | 6848.79 | 22697.91 | 4708.00 | 54682.13 | 285.87 | 54734.33 | 4496.00 |
| B1 | 110 | 2921.02 | 3760.20 | 780.00 | 54682.13 | 285.87 | 54734.33 | 8422.00 |
| B2 | 110 | 2921.02 | 3760.20 | 780.00 | 54682.13 | 285.87 | 54734.33 | 8588.00 |
| A2 | 664 | 6848.79 | 22697.91 | 4708.00 | 54682.13 | 285.87 | 54734.33 | 4662.00 |

| Arm | Elapsed s | Output tokens/s |
| --- | ---: | ---: |
| A1 | 18.283 (18.283–18.287) | 14.002 (13.999–14.002) |
| B1 | 18.132 (18.119–18.139) | 14.119 (14.113–14.129) |
| B2 | 17.792 (17.785–17.795) | 14.389 (14.386–14.395) |
| A2 | 17.979 (17.979–17.983) | 14.239 (14.235–14.239) |

| Arm | Request | TTFT ms | Decode tokens/s |
| --- | --- | ---: | ---: |
| A1 | English | 1999.989 (1999.981–2006.770) | 3.869 (3.869–3.870) |
| A1 | Code | 1999.989 (1999.981–2006.770) | 3.869 (3.869–3.870) |
| A1 | French | 1999.989 (1999.981–2006.770) | 3.869 (3.869–3.870) |
| A1 | Maths | 1999.989 (1999.981–2006.770) | 3.869 (3.869–3.870) |
| B1 | English | 2007.897 (2000.187–2023.088) | 3.909 (3.907–3.909) |
| B1 | Code | 2007.897 (2000.187–2023.088) | 3.909 (3.907–3.909) |
| B1 | French | 2007.897 (2000.187–2023.088) | 3.909 (3.907–3.909) |
| B1 | Maths | 2007.897 (2000.187–2023.088) | 3.909 (3.907–3.909) |
| B2 | English | 1777.012 (1776.353–1777.587) | 3.934 (3.933–3.936) |
| B2 | Code | 1777.012 (1776.353–1777.587) | 3.934 (3.933–3.936) |
| B2 | French | 1777.012 (1776.353–1777.587) | 3.934 (3.933–3.936) |
| B2 | Maths | 1777.012 (1776.353–1777.587) | 3.934 (3.933–3.936) |
| A2 | English | 1742.243 (1741.417–1743.365) | 3.880 (3.879–3.880) |
| A2 | Code | 1742.243 (1741.417–1743.365) | 3.880 (3.879–3.880) |
| A2 | French | 1742.243 (1741.417–1743.365) | 3.880 (3.879–3.880) |
| A2 | Maths | 1742.243 (1741.417–1743.365) | 3.880 (3.879–3.880) |

| Order | Mapped saved MiB | More free MiB | Peak change MiB | Elapsed change | Worst TTFT change | Worst decode change | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A1 then B1 | 3928.00 | 3926.00 | 0.00 | -0.83% | +0.40% | +1.02% | pass |
| B2 then A2 | 3928.00 | 3926.00 | 0.00 | -1.04% | +2.00% | +1.39% | pass |

Both orders passed. Restoring 0.94 in A2 returned to 664 blocks and
4,708 MiB mapped. The small speed differences do not establish a
general speedup. Keep the default unchanged. For a memory-constrained
four-slot 4K deployment, 0.88 is a measured option on this build.
Recheck admission after changing the graph, model, slot count or
context. A workload that needs more than 110 committed blocks would
lose capacity under this setting.
