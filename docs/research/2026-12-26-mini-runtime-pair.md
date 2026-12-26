# Mini runtime comparison · 26 December 2026

Job 12336, single MI210, `0dcb48535faa49eafc7c0abf7cf74e51550ff75f`.
The first pinned control used image
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel `9e27b7d39be1a54ffae8b6d863b1151da8975341ff0faac01a5361f820511469`.
The isolated launcher loaded Torch first in the Mini server and its
spawn children. Both startup markers appeared in all five server logs.

## First 0.35 control

The target probe completed decode, paired requests and seven chunk cases.
Each eager server ran three warmups and five measured requests. Greedy
tokens and finish reasons matched between target and official DSpark.
The three recovery outputs also matched in both pairs.

| Prompt | Launch order | Target decode tokens/s | DSpark decode tokens/s |
| --- | --- | ---: | ---: |
| 0 | Target then DSpark | 8.212 (8.210–8.222) | 45.902 (43.863–46.115) |
| 1 | DSpark then target | 8.258 (8.255–8.264) | 50.259 (49.625–50.332) |

Values are medians (range). Across the ten measured pairs the benchmark
reported 5.813× paired decode speedup. DSpark accepted 1,065 of 1,505
proposals over 215 steps (70.76%). Median total time fell from 16.087 to
3.332 seconds. Median TTFT was 0.672 and 0.676 seconds respectively.
Peak device memory was 59.797 and 59.889 GiB.

All five servers logged application shutdown followed by a resource
tracker warning about one shared-memory object each. These diagnostics
do not establish clean resource release. Candidate comparison and the
final pinned control remain open. Keep the production runtime on 0.35.

## Candidate startup failure

Job 12336 stopped after 41m23s. The first 0.36 target probe and prompt
zero matched the pinned control, but DSpark failed in dummy warmup before
serving a request. Wheel `1f2c7a0a3cd790a3ac69ae7b70ce3e2b713906f89edca280270b429e27499d4f`.
The Triton metadata lacked `slot_mapping`. The 0.36 DFlash speculator
passes padded per-layer query mappings through `set_forward_context`.
Read the current draft layer's view when metadata lacks that tensor.
Preserve the pinned metadata path and separate context KV writes.
Require both CPU suites and a fresh paired Mini run before promotion.
