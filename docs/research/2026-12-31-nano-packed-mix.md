# Record the ordered Nano packed value mix screen at 2048 keys

31 December 2026 UTC · [Issue #319](https://github.com/n1024829/vllm-mi250/issues/319)

**Stop at the component screen.** All variants improved isolated latency, but each missed the predeclared 50 µs threshold in at least one order. The best minimum saving was 43.16 µs per layer. At eight layers this is about 0.35 ms of the 67 ms interval from [#296](https://github.com/n1024829/vllm-mi250/pull/318) if fully exposed. Keep the positive observations without inferring an end-to-end gain.

## Reproduction and checks

Use [0ca2a4f](https://github.com/n1024829/vllm-mi250/commit/0ca2a4f23d3e4c1e7a1d0c4f0feb68fa1a621cc7) on one MI210 with the [packed page fixture](2026-12-29-nano-packed-decode.md). Run `tests/gpu/test_nano_packed_decode_device.py` with the GPU tier. The two original and three additional graph checks passed. Test both page orders, short tails, 255–257 keys, page transitions, 2,047–2,049 keys and long histories. Keep poisoned unused data and return to the first case on the same captured graph. Verify live scores, masks, probabilities and output words. Every output digest and rollback matched job 12827.

At 2,048 live keys test unrolling 8, 16 or 32 iterations of the ordered value mix per wave with 64 output columns. Keep the shorter branch, selection, pages, softmax, FP32 accumulation order and final BF16 conversion. Check grid, instruction sequence, no private scratch and zero spills. The first three kernels were identical across each comparison. The control mix used 17 VGPRs. The load burst is the largest static count of 32-bit loads between vector memory waits. It does not measure overlap.

For each candidate time a 4,096-token history after selection. Use fresh A1 B1 B2 A2 graphs. Discard one batch then take seven device-event samples of 32 complete replays. Report median (minimum–maximum). Require disjoint faster ranges, no extra peak and at least 50 µs saved in each order. The minimum saving across orders determines selection, then smaller unroll.

| Unroll | Order | A µs | B µs | Saved µs | Peak bytes each | VGPRs B | Load burst B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | AB | 858.031 (857.516–869.161) | 817.861 (817.491–828.231) | 40.170 | 4142080 | 22 | 16 |
| 8 | BA | 851.886 (851.146–863.571) | 809.476 (809.251–820.066) | 42.410 | 4142080 | 22 | 16 |
| 16 | AB | 851.936 (851.651–861.661) | 811.941 (811.471–820.241) | 39.995 | 4142080 | 22 | 16 |
| 16 | BA | 862.071 (861.751–872.831) | 818.736 (817.976–829.886) | 43.335 | 4142080 | 22 | 16 |
| 32 | AB | 854.371 (853.756–865.251) | 811.216 (810.501–820.801) | 43.155 | 4142080 | 39 | 32 |
| 32 | BA | 860.911 (860.631–870.486) | 798.771 (798.101–809.806) | 62.140 | 4142080 | 39 | 32 |

The 8- and 16-way variants both have a burst of 16. The 32-way variant alone cleared 50 µs in one order. The later packed softmax comparison retains the original mix. Job 13050 completed 0:0 with wheel SHA-256 `14298361c5744f43433d3d0608fb64dd0a9c0c9c919cd71eaede172494c69e95`. The [rejected study](https://github.com/n1024829/vllm-mi250/blob/0ca2a4f/scripts/nano_packed_mix.py) is preserved at the measured revision.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
