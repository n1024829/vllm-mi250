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

## Query-slot compatibility checks

At `21560bb435b3f7f2e2d5caff22b7751b476498f9`, the runtime test checks
the pinned metadata tensor, per-layer selection on a fresh forward,
padding and rejection of missing or undersized mappings.

| Job | Runtime | CPU / draft / runtime tests passed | Wheel SHA-256 |
| --- | --- | --- | --- |
| 12345 | 0.35 | 927 / 519 / 338 | `e4fd2e01723e8cb9584fd08817ece03039d27365965805a7f19d8ead592d7ed9` |
| 12346 | 0.36 | — / 519 / 338 | `0f2fd6f70b4d40abcace4f9f5d63949fb34bd6330dff1f499b06d079d0180402` |

Both jobs exited 0:0. In 12336 the first candidate target probe showed
the same resource tracker warning as the control. Device usage fell to
0.012 GiB within 3–5 seconds of subsequent pinned benchmark launches;
excluding samples before that drop did not change the recorded peaks.

Job 12349 repeats the paired run. After each server exits, allow up to
30 seconds for at least 60 GiB free on the device and for newly observed
Python shared-memory names to disappear. Check recovery outputs against
the first pinned control across both versions. Keep these checks outside
request timing and report shutdown warnings separately.

## Paired Mini retry and rollback

Job 12349 completed 0:0 in 1h40m09s on one MI210 at
`21560bb435b3f7f2e2d5caff22b7751b476498f9`. Wheel SHA-256 by image:

- Old (0.35): `520d986ae107930cab9205952c967fed4075a7817da417b14f89903803b36bdd`.
- New (0.36): `f6f4979b22f64e59fb522ba019e9d7a0b7c45bbf2ca9d6e03a89e78134bfecc1`.

All four runs passed target parity, greedy output and recovery checks.
The final run restored the original image and wheel. Each run included
both target-first (0) and DSpark-first (1) launches. Each launch had
three warmups and five measured requests. The second table reports medians
(minimum–maximum). Ratios compare DSpark with its paired target within
the same runtime. None denotes target only. TTFT is in seconds.

| Arm | Accepted/proposed | Paired speedup | Target peak GiB | DSpark peak GiB | Max release s | Tracker warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| old-1 | 1065/1505 | 5.411 | 59.797 | 59.889 | 3.5 | 5 |
| new-1 | 1065/1505 | 5.766 | 59.951 | 60.034 | 3.0 | 5 |
| new-2 | 1065/1505 | 5.243 | 59.951 | 60.034 | 3.5 | 5 |
| old-2 | 1065/1505 | 5.535 | 59.797 | 59.889 | 3.5 | 5 |

| Arm | Order | Method | Decode tokens/s | TTFT s | Median paired decode ratio |
| --- | --- | --- | ---: | ---: | ---: |
| old-1 | 0 | none | 8.735 (8.665–9.113) | 0.671 (0.671–0.671) | — |
| old-1 | 0 | dspark | 42.346 (42.222–42.481) | 0.675 (0.674–0.675) | 4.836 (4.661–4.887) |
| old-1 | 1 | none | 8.273 (8.258–8.275) | 0.673 (0.673–0.675) | — |
| old-1 | 1 | dspark | 49.130 (49.051–49.326) | 0.676 (0.676–0.677) | 5.949 (5.936–5.962) |
| new-1 | 0 | none | 9.085 (9.062–9.086) | 0.671 (0.671–0.671) | — |
| new-1 | 0 | dspark | 47.423 (44.941–47.566) | 0.674 (0.673–0.674) | 5.220 (4.947–5.246) |
| new-1 | 1 | none | 8.347 (8.341–8.386) | 0.674 (0.674–0.677) | — |
| new-1 | 1 | dspark | 54.274 (52.481–55.039) | 0.676 (0.675–0.679) | 6.507 (6.286–6.576) |
| new-2 | 0 | none | 9.195 (9.176–9.214) | 0.672 (0.671–0.672) | — |
| new-2 | 0 | dspark | 43.071 (42.971–44.544) | 0.675 (0.674–0.675) | 4.684 (4.681–4.835) |
| new-2 | 1 | none | 8.732 (8.347–8.741) | 0.673 (0.672–0.673) | — |
| new-2 | 1 | dspark | 49.414 (49.343–49.546) | 0.676 (0.676–0.676) | 5.674 (5.652–5.920) |
| old-2 | 0 | none | 8.227 (8.200–8.264) | 0.672 (0.671–0.673) | — |
| old-2 | 0 | dspark | 42.096 (42.081–42.127) | 0.674 (0.674–0.674) | 5.115 (5.097–5.132) |
| old-2 | 1 | none | 8.202 (8.190–8.208) | 0.673 (0.672–0.673) | — |
| old-2 | 1 | dspark | 48.893 (48.703–49.113) | 0.676 (0.676–0.677) | 5.962 (5.938–5.984) |

Each of 20 servers logged a shared-memory tracker warning. All shut down
without forced termination. Within 3.5 seconds each had at least 60 GiB
free and no additional Python shared-memory names relative to startup.
These checks ran outside request timing.

The second 0.36 run decoded about 9% slower with DSpark than the first
in both orders. The compatibility fix passed this workload. Keep 0.35
pinned pending release review and the [Nano comparison](2026-12-26-nano-prompt-order.md),
which found no repeatable runtime advantage.
