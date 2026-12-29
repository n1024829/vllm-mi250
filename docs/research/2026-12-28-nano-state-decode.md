# Ordered Nano recurrence and sparse attention on MI210

## Component decision, 28 December 2026

[Issue #71](https://github.com/n1024829/vllm-mi250/issues/71) tracks two independent
decode experiments. The wave64 GDP reload produced identical words but took
51–52% longer, so we removed it. Fusing the ordered masked softmax cut time
at all three measured widths. Softmax alone advanced to the model check, which failed the first-token gate.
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

## Single-request diagnostic, 29 December 2026

[Job 12711 criteria](https://github.com/n1024829/vllm-mi250/issues/71#issuecomment-8157642409)
required faster median decode on both short inputs and the 4K boundary in
each order. Median time to first token (TTFT) and total time could rise
by at most 5%, peak allocation by at most 4 MiB. The first pair missed
the TTFT limit on **both** short prompts. Reject the one-row change.

Slurm job `12711` completed 0:0 in 25m15s without visible overlap.
Use the same tested revision and runtime as the components above, model
revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` and wheel SHA-256
`a6a27eb95e3349fc6abf286a8cb6f377da53bbe40607c9bb50e497d81436b62b`.
Run one MI210, TP1, no prefix reuse or MTP, one request, scalar index,
4,096 context, 512 batched tokens and 0.94 memory fraction. Hold the #64 convolution/SiLU and
gated RMS fusions, divided recurrence and #65 ordered prefill fixed.
A uses the reference softmax. C substitutes only the fused softmax in
single-row graph warm-up and capture. The prompt dispatch is unchanged.

1. Run the five short controls, then trace English (6 + 64), code
   (7 + 64), boundary (4,088 + 8) and English again. Only the boundary
   forces all eight outputs. Check widths 128 → 2,048 → 128, including
   graph replacement. Require 320 prefill calls on the boundary.
2. Compare each step's residual and recurrent digests, selected sparse
   indices and mixed BF16 attention outputs. Compare route history,
   scores, top two, IDs and stops. All agreed exactly, including return
   to English. Verify 128 ordinary recurrence launches and eight softmax
   sites for each graph build. C launched the fused kernel eight times,
   with zero reported spills. Keep instrumentation outside timing.
3. Use a single engine and a fresh graph for each arm. Clear state per
   request. Warm each workload once per arm, then measure three trials
   without capture, in the order shown. Check 530 replays per arm
   including warm-ups. After removing the hook, repeat the five controls
   and all three timed workloads as rollback.

Medians with min–max. Decode counts only tokens after the first.
Peak is the maximum allocated for the entire arm, repeated for each row.

| Arm | Input | Decode tokens/s | TTFT s | Elapsed s | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | English | 15.1271 (15.1267–15.1292) | 0.6965 (0.6845–0.6978) | 4.8613 (4.8492–4.8619) | 57,899,314,176 |
| C1 | English | 15.7433 (15.7390–15.7462) | 0.7877 (0.7844–0.7893) | 4.7894 (4.7872–4.7902) | 57,899,314,176 |
| C2 | English | 15.7377 (15.7359–15.7408) | 0.7838 (0.7831–0.7863) | 4.7873 (4.7854–4.7894) | 57,899,314,176 |
| A2 | English | 15.0962 (15.0960–15.0994) | 0.7818 (0.7814–0.7821) | 4.9547 (4.9545–4.9551) | 57,899,314,176 |
| A1 | Code | 15.1295 (15.1275–15.1307) | 0.8012 (0.8000–0.8036) | 4.9649 (4.9640–4.9682) | 57,899,314,176 |
| C1 | Code | 15.7426 (15.7405–15.7471) | 0.9106 (0.9062–0.9112) | 4.9119 (4.9081–4.9130) | 57,899,314,176 |
| C2 | Code | 15.7423 (15.7423–15.7452) | 0.9043 (0.9033–0.9044) | 4.9055 (4.9053–4.9064) | 57,899,314,176 |
| A2 | Code | 15.0950 (15.0947–15.0964) | 0.9013 (0.8977–0.9067) | 5.0748 (5.0708–5.0803) | 57,899,314,176 |
| A1 | Boundary | 12.4805 (12.4714–12.4885) | 47.8112 (47.8026–47.8333) | 48.3717 (48.3635–48.3945) | 57,899,314,176 |
| C1 | Boundary | 13.5045 (13.5029–13.5045) | 47.8101 (47.7863–47.8116) | 48.3285 (48.3046–48.3300) | 57,899,314,176 |
| C2 | Boundary | 13.4943 (13.4883–13.4997) | 47.8703 (47.8698–47.8854) | 48.3888 (48.3885–48.4044) | 57,899,314,176 |
| A2 | Boundary | 12.4810 (12.4805–12.4816) | 47.8557 (47.8492–47.8559) | 48.4165 (48.4100–48.4168) | 57,899,314,176 |

On the short prompts, median decode improved 4.05–4.29%, saving
2.57–2.72 ms per step. At the boundary the saving was 6.02–6.08 ms
(8.12–8.21% higher decode). The boundary has only seven measured
intervals per trial. These differences are larger than the isolated
component estimate. The two measurements use different dispatch and
timing boundaries. We cannot attribute the entire difference to
softmax arithmetic.

Short TTFT rose 13.10% on English and 13.66% on code in the first
order, versus 0.25% and 0.34% in reverse. The unchanged English control
itself shifted from 697 to 782 ms. The candidate had lower median
total time in all six pairs and the same peak allocation. Neither
observation overrides the TTFT gate. [The independent host
study](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8169140388)
tests one possible source of variation with fixed kernels.

Remove the trial and retain the reference. The scoped hook ran only in
the one-row graph. The four-slot #69 path has no corresponding change
to qualify. No combination, #104 threshold, four-request performance
or serving claim follows from this rejection.
