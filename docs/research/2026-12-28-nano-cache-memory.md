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

The [separate timing plan](https://github.com/n1024829/vllm-mi250/issues/72#issuecomment-8183419643)
keeps the graph warm and checks the public helper. The four short
requests do not establish a saving on four long requests. Measure
physical page budgeting independently.
