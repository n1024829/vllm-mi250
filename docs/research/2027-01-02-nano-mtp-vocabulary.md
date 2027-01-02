# Nano depth-one vocabulary capacity, 2 January 2027

[Issue #467](https://github.com/n1024829/vllm-mi250/issues/467) asks whether one
target-owned FP32 projection can avoid repeated BF16 conversions for both
the two-row verifier and the native draft. The control is the
[ordinary M worker](2026-12-30-nano-native-short.md) with scalar indexing,
batched GDP, verification graphs, TP1, a 4096-token context, 512-token chunks,
two slots and one active request. All comparisons retain the publisher weights.

## Full cache rejected

At `762b4535f78aa6516f0f7d02d40045d92ac6d9ec`, synthetic job
[13450](https://github.com/n1024829/vllm-mi250/pull/481#issuecomment-8305085218)
passed. Installed job [13453](https://github.com/n1024829/vllm-mi250/pull/481#issuecomment-8305748781)
failed during the uncached control. That verdict stands.

The [separate scheduler comparison](https://github.com/n1024829/vllm-mi250/pull/481#issuecomment-8306800149)
used the same build. Exclusive MI210 job [13476](https://github.com/n1024829/vllm-mi250/pull/481#issuecomment-8308124570)
ran from 13:19:20 to 13:36:59 UTC and exited 1. Both natural stops were
observed on the target. M1 completed its five refill checks. The short
English input had six target windows with five proposals. The scheduler
requested zero draft depth on the last window. These are partial observations
from a stopped job. B1 never generated. No parity, rollback or speed verdict
is available.

| Metric at 0.94 memory utilization | M1 off | B1 full |
| --- | ---: | ---: |
| Loaded model (GiB) | 54.75 | 57.75 |
| KV estimate before warmup (GiB) | 4.98 | 1.98 |
| Free device memory after warmup (GiB) | 7.93 | 4.98 |
| Transient allowance (GiB) | 1.79 | 1.81 |
| Admitted KV blocks | 405 | 0 |

The full cache exceeded the 60.15 GiB budget after warmup. Free device
memory alone overestimated usable KV space. Retire `mtp_cached_fp32`.

The gfx90a MI210 reported 63.98 GiB. Runtime SHA-256 was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `9dfde7fce38867aadd15233bd5c632ffb54592d4a8ddade1311417faee9eb911`,
and stopped evidence manifest
`81a86ec6716c67afd334319d81cbb2ad0a1026f9148f7f0811826cd9149a474d`.

## Partial cache hypothesis

The [next comparison](https://github.com/n1024829/vllm-mi250/pull/481#issuecomment-8308124570)
uses `VLLM_CDNA2_NANO_VOCAB_HEAD=mtp_prefix_fp32` to cache the first
32 complete tiles of 4096 rows. Convert the remaining 32 from BF16 on each
call in the original order. Derived storage is 1536 MiB in addition to the
1536 MiB BF16 output weights, excluding the separate embedding, graph pools,
KV and temporary buffers. Both roles must share one allocation. A change to
any source row invalidates the binding.

Keep the same budget. Require fresh device checks, installed exact logits,
both slots, natural stops, recovery and cold rollback before timing. Unset
the selector and rebuild the workers and graphs to restore M. The target-only
`cached_fp32` path and defaults are unchanged.
