# Reject serial accumulation for the Nano vocabulary head

31 December 2026 UTC · [Issue #322](https://github.com/n1024829/vllm-mi250/issues/322)

**Reject all four layouts.** Changing the accumulation order altered FP32 logits. All three top choices survived, which is insufficient for this exact comparison. Keep the existing vocabulary projection. The earlier tiled result in #77 also stands.

## Numerical screen

Run [dcb265b](https://github.com/n1024829/vllm-mi250/commit/dcb265b2492a281723a67caf29c970ccc3efd1a6) on a single MI210 with device RNG seed 322. Draw a 262,144 × 3,072 FP32 normal matrix and convert to BF16. Pack adjacent vocabulary rows for wave64 reads, with one or two logits per lane and 16 or 32 reads per iteration. Accumulate in increasing column order. Preserve the source tensor. Compare every FP32 word against the cached FP32 reference. Check the original uncached path and verify the source and both reversible layouts in 4,096-row slices.

Zero the first twelve weight rows. In each, place 2²⁴, 1 and −2²⁴ at the following zero-based column triples, in order.

```text
(0,1,2) (0,2,1) (3,4,5) (7,8,9) (15,16,17) (31,32,33)
(0,8,16) (0,16,32) (0,32,64) (0,128,256) (0,1536,3071) (3069,3070,3071)
```

Feed one all-ones input and two further BF16 draws of one row each. Every candidate gave the same result. Both original modes agreed bit for bit.

| Input | Different words of 262144 | Max absolute difference | Winning index |
| --- | ---: | ---: | ---: |
| Ones | 4,688 | 1.0 | 367 |
| Seeded row 1 | 236,284 | 0.5 | 9 |
| Seeded row 2 | 236,860 | 0.000396728515625 | 7 |

For columns 3, 4 and 5, serial FP32 rounds 2²⁴ + 1 back to 2²⁴ before subtracting 2²⁴. This gives zero. The reference returned one. The first four probe results were [0, 1, 1, 1] for the reference and [0, 1, 0, 0] for the candidate. The example distinguishes accumulation orders without inferring the complete library reduction tree.

## Resources and decision

| Outputs × reads | VGPRs | Loads before wait | Spills |
| --- | ---: | ---: | ---: |
| 1x16 | 36 | 16 | 0 |
| 1x32 | 61 | 24 | 0 |
| 2x16 | 60 | 13 | 0 |
| 2x32 | 60 | 29 | 0 |

All four binaries were distinct. The layouts used 1.5 GiB of derived storage each compared with 3 GiB for the FP32 cache. Staging took 9.803 and 10.284 ms of device time for one and two outputs respectively. The BF16 source remains resident.

The exact gate failed before the planned paired graph trials. No throughput, replay or 400 µs saving claim follows. Restoring the original input reproduced its cached output. Job 13062 completed 0:0 with wheel SHA-256 `799576be76fc0285943c63302351c58b6560a0d98141402aded7381fb8ccbfac`. The [rejected implementation](https://github.com/n1024829/vllm-mi250/blob/dcb265b/scripts/nano_head_layout.py) remains available at the screened revision.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
