# Compare matched early and middle Nano retrieval at 16K

31 December 2026 UTC · [Issue #310](https://github.com/n1024829/vllm-mi250/issues/310)

**Visible retrieval passed twice and raw retrieval failed twice.** Both prompts produced the requested code after the reasoning segment and stopped naturally. In [12861](https://github.com/n1024829/vllm-mi250/blob/59042f32d1fa9ad7ce468023de6dd9adf7b8acd9/docs/research/2026-12-30-nano-early-swaps.md), two different early inputs exhausted 512 tokens while listing other codes. Early placement alone did not reproduce those failures in this matched pair. One pair in one order cannot establish a position effect or support a larger context limit.

## Registration and controls

Use [the fixture at daf6acd](https://github.com/n1024829/vllm-mi250/blob/daf6acd/scripts/nano_register_placement.py) and [the registration before generation](https://github.com/n1024829/vllm-mi250/issues/310#issuecomment-8227057892). Exchange two 14-token entries among 1,157. Preserve all remaining token spans, the query, key, six-digit value, tokenizer and register inventory. Manifest SHA-256 `06553818e12e4893678d1d23b7732858deb2784381506b4a264fa04be70ebbd4`. Zero-based offsets and input token digests follow.

| Launch order | Offset | Digest |
| --- | ---: | --- |
| Middle | 8,130 | `91375a02260bc85774f0ca02bf53bf9744fd2734e4ee1ea683a58e0b7bfaf0ad` |
| Early | 1,648 | `734fff567358ab6020d1387e6e27956062e17b65180a1cd6c5d952e05c60901e` |

Run [the #260 settings](2026-12-29-nano-retrieval-pairs.md) on one MI210 at TP1. Use 16,256 inputs and at most 512 outputs on the eager 32K worker, without prefix reuse or speculation. Rebuild the input hashes and clear state before each request. Evaluate middle once then early once. The middle request is cold. Apply the 95-second warm first-token limit to the second request. No retry or timing comparison.

Verify 1,280 prefill calls, 3,072 QKV calls, 1,792 streamed expert calls and 2,560 signed panels per case. Compare eight first-step sparse selections per prompt against the CPU reference. Require identical selected sets and check the sparse result elementwise at absolute tolerance 0.002 and relative tolerance 0.01. Check short parity and repeat it after rollback to an independent stock 4K worker.

## Answers and secondary checks

Visible success requires a correctly delimited reasoning segment followed by exactly the requested value after trimming whitespace and then EOS. Raw success permits only the value and EOS. Neither response met that stricter rule. Both emitted the reasoning delimiters. Count complete entry copies and isolated six-digit strings across the response, using one-based generated token numbers for the first complete entry. Counts cannot rescue a failed answer.

| Position | Tokens | TTFT s | Entry copies | First complete entry | Requested codes | Distractor codes | Unlisted codes | Max sparse error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| middle | 92 | 75.893 | 2 | 38 | 4 | 0 | 0 | 0.0078125 |
| early | 90 | 72.843 | 2 | 36 | 4 | 0 | 0 | 0.0078125 |

Job 13042 completed 0:0 at private integration `963c93132d0063af2b294d4e051f1d6d81b2c050` based on d9e61d8. Wheel SHA-256 `d69bfd288b886e9c209bf7560cd57374e05d4a51984002de34e95b89100724ce`. Both prompt runs recorded 57,730,468,864 peak allocated bytes. The rollback worker recorded 58,152,810,496 bytes. Preserve the earlier raw and visible failures. No timing or serving promotion follows.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The model runs used checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
