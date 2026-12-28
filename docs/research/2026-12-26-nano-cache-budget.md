# Nano mapped cache budget, 26 December

Job 12297 at `59faeff79b35bdc416f3f1cf295498689574fcf6` on one MI210
provided two forward-worker measurements for the packed target-only cache.
Image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `3953c9facbc5e07494fb5285daba62a696c42d1a065b52b8efee456e712607e5`.

| Worker | Cache-pool capacity (blocks) | Packed bytes | Physically mapped bytes |
| --- | ---: | ---: | ---: |
| Four-slot eager | 700 | 5,203,968,000 | 5,205,131,264 |
| Four-slot graph | 664 | 4,936,335,360 | 4,936,695,808 |

The pinned vLLM `ExtensibleKVCache.physical_bytes_for` rounds each segment
to the buffer granule. Both measurements fit one segment with a 2 MiB
granule and 1,408 × 5,280 bytes per block. Rounding to 4 KiB underestimates
both mappings. The granule is inferred; verify it and the segment layout
on runtime changes. The offline calculator accepts `--granule` in bytes.

At 262,144 positions per user, the target-only model predicts 1,428,160,512
mapped bytes for one user and 5,687,476,224 for four. At the graph worker's
observed cache budget, that leaves 472 spare blocks for one user or a
101-block deficit for four. These figures describe cache demand only.
Long-context workspace, graph pools and model correctness still require
device checks. Keep the 4K configuration and qualify one user first.

## Offline validation

Job 12324 at `57c8d0c114550253bcad133e5e49e2234f470bbc` completed in 12m09s
with exit 0:0 on the pinned image above. Ruff and wheel build passed;
956 CPU, 526 draft CPU and 332 runtime CPU tests passed.
Wheel SHA-256: `91e3a0092b982e5ac89f0505d8b635e3129752396afd45284909b3d12eed9e7a`.
The tests cover both observed allocation boundaries and a one-byte
shortfall. Job 12317 had aborted during runtime collection on duplicate
LLVM option registration. The retry used the Torch-first test imports
from #51. Job 12324 did not run long-context inference.

## Single-request consistency at 8K

Job 12399 completed in 13m47s on one MI210 at
`a9acd30ab5f13cefe06380842cec7f5f99a9f8e2` with the pinned image above
and wheel `5ae198f634b2085ac500e7bf8a17287b155107296834a06a9aa8e9664449383f`.
Job 12388 passed 1,123 CPU, 571 draft and 368 runtime tests.
Both ordered TP1 eager workers passed the five short controls before
processing the same 8,184-token synthetic survey and eight forced outputs.
Greedy tokens and length stops matched across chunks, with chosen log
probabilities within 0.10 nat. Speculation, graphs and fused prefill were off.

| Prefill chunk | Peak allocated bytes | Mapped cache bytes | Cache-pool capacity (blocks) |
| ---: | ---: | ---: | ---: |
| 512 | 57,869,929,472 | 5,278,531,584 | 710 |
| 256 | 57,482,099,712 | 6,224,347,136 | 837 |

This checks consistency only. Independent long-history output parity and
longer lengths remain open. Clear `VLLM_CDNA2_NANO_LONG_CONTEXT` and
restart with the 4,096-position profile to roll back.
