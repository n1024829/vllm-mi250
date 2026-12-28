# Ordered Nano recurrence and sparse attention on MI210

## Component decision, 28 December 2026

[Issue #71](https://github.com/n1024829/vllm-mi250/issues/71) tracks two independent
decode experiments. The wave64 GDP reload produced identical words but took
51–52% longer, so we removed it. Fusing the ordered masked softmax cut time
at all three measured widths. Only softmax advances to the model check.
The reference remains the default. These are diagnostic component results.

[Predeclared comparison](https://github.com/n1024829/vllm-mi250/issues/71#issuecomment-8144492245)
and [tested source](https://github.com/n1024829/vllm-mi250/commit/a5356a286b4b93ea43f3e41aa0ab48b5e14079ec).
Slurm step `12703.5` completed 0:0 in 10m42s on one MI210 (gfx90a) in a
two-device allocation with separate work on the other GPU. The parent job
failed on the subsequent independent step `12703.6`. PyTorch
`2.13.0+rocm10.1.0`, HIP `7.16.26385`. Runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256 `8861e4f387195343b968f1f014f457aec23e6800b447e5f224c2787f1a8f6b5e`.
The two CPU test groups passed 28 and 10 tests respectively.

### Correctness before timing

- With Torch seed 71, compare the ordinary divided recurrence to the single-step
  `RELOAD=True` specialization of the ordered prefill kernel. Across eight steps
  use state slots 1, 1, 2, 1, 2, 2, 1, 2 and zero the selected slot before
  steps 3, 4 and 8. Compare readouts, FP32 state, all three slots after writing
  back, and the original inputs before writing back, byte for byte. Verify the
  four-snapshot fallback still uses the original path. All passed with exactly
  eight reload dispatches. The compiler reported zero spills. A launch has
  only 24 independent programs. Limited parallelism is a plausible explanation
  for the loss, but these timings cannot establish its cause.
- For each power of two from 16 to 2,048, compare the ordered exponential
  and eight-lane reduction with one wave per head. Use 16 heads and live
  lengths 1, 7, 8, 9, width minus one, full width, and 255 and 257 clipped
  to the width. Include ties, underflow, extreme finite scores and masked
  NaNs. Check exact FP32 probability bytes, zero padding and BF16 value mix.
  Then remove every third live column starting at index 1 and repeat the
  probability comparison on fresh inputs. All passed, two fused dispatches
  per width. The width-2,048 compilation used 4,096 bytes of LDS and reported
  zero spills. Retain the compiler check against reassociation that previously
  changed 30 probabilities at width 16.

### Graph measurements

Use three warmups and a fresh graph for each arm on a non-default stream.
Compare outputs to eager control before and after timing. Take seven device
event samples of 32 replays each. Recheck the ordered path after both orders.
For GDP use one row with 24 heads and FP32 state of shape 24 × 64 × 128.
For softmax use one row, 16 heads and a live prefix three columns shorter
than the width. No model weights or speculative decoding enter these timings.

Median microseconds per replay with min–max in parentheses, in launch order.
A is the ordered control and B is the proposed kernel.

| Operation | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| GDP update | 29.605 (29.545–29.960) | 44.675 (44.635–45.535) | 44.890 (44.865–45.225) | 29.570 (29.530–29.700) |
| Softmax 16 | 171.580 (171.335–185.255) | 8.240 (7.925–8.630) | 7.905 (7.825–8.355) | 171.555 (171.360–176.320) |
| Softmax 128 | 243.331 (243.281–245.966) | 8.050 (7.890–9.005) | 7.955 (7.775–8.325) | 244.776 (244.711–252.031) |
| Softmax 2,048 | 582.532 (582.392–590.207) | 21.695 (21.690–22.020) | 21.670 (21.625–21.775) | 582.317 (582.192–590.202) |

Peak allocated bytes above the per-arm starting allocation, including graph capture.

| Operation | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| GDP update | 2,166,784 | 1,380,352 | 1,380,352 | 1,623,040 |
| Softmax 16 | 16,896 | 3,584 | 3,584 | 16,896 |
| Softmax 128 | 118,784 | 15,360 | 15,360 | 118,784 |
| Softmax 2,048 | 1,869,824 | 230,400 | 230,400 | 1,869,824 |

Both orders required at least 5% lower median latency for the target case
(single-row GDP or 2,048 keys), with at most 5% regression at 128 keys.
At 128 keys the difference was 235–237 µs per call. Eight calls at that
rate would save about 1.9 ms per decode step if the isolated difference
transfers in full. Only a paired model measurement can test that assumption.
The slower recurrence rules out a combined trial.
