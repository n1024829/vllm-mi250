# Screen a derived BF16 Nano vocabulary head for capacity

**Stop at the memory gate.** Against cached FP32, both orders saved 0.750 GiB of sampled free memory and 0.755 GiB at peak allocation. Each had to save at least 1 GiB. The head ran faster in isolation. Keep the original paths and the [earlier exact rejection](2026-12-31-nano-head-layout.md). No model speed claim or new default.

31 December 2026 UTC · AMD MI210 · TP1 · target only · no prefix reuse

- Checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`
- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Job 13227, source `ce1feba26261cf8e7be6181c6e9fabfff4b9857c` with the unchanged [study kernel](https://github.com/n1024829/vllm-mi250/blob/dcb265b/scripts/nano_head_layout.py)
- Wheel SHA-256 `e973e9a902da9c3aae3e7ded77e4d2c3944abce08a1a0f8f15f3f299beb1be4c`
- [Registration and decision rules](https://github.com/n1024829/vllm-mi250/issues/412#issuecomment-8261476473)

## Numerical checks

Reversed both layouts and replayed all four serial variants with seed 322, the 12 cancellation triples and all-ones input. All four agreed and reproduced 4,688 different words against cached FP32. Both controls agreed. The independent CPU left-to-right FP32 sum reproduced every serial word. Dropping the first accumulated term failed the check. FP64 returned one on all triples. In columns 3, 4 and 5, serial FP32 loses the unit before cancellation and returns zero where the control returns one. This explains the serial result without identifying the library tree. All three projections stayed within the sum of absolute products times 3072 / (2²⁴ − 3072) from the FP64 sum.

Capture 40 reference rows from the five eight-token Nano controls. Check tokens, scores and length stops. Use two outputs per lane and 32 reads. Check every vocabulary entry on the first English row, last code row and closest top two (code row five, gap 0.05936 nat). Winners matched both controls and FP64. Serial words matched CPU accumulation. Compare log probabilities in nats. The tail uses the lowest 1% by cached probability as a proxy for rare tokens. EOS is checked separately. Require p99 ≤0.01 and maximum ≤0.10. The reference English request passed again after discarding all derived copies.

| Row | Changed logits vs cached | Winner | Comparator | p99 | Maximum | Tail maximum | EOS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English 1 | 247538 | 13125 | cached | 1.17e-05 | 2.63e-05 | 2.63e-05 | 3.77e-06 |
| English 1 | 247538 | 13125 | original | 1.17e-05 | 2.63e-05 | 2.63e-05 | 3.77e-06 |
| English 1 | 247538 | 13125 | fp64 | 8.33e-06 | 2.51e-05 | 2.51e-05 | 5.06e-06 |
| Code 8 | 245435 | 1044 | cached | 1.59e-05 | 2.95e-05 | 2.48e-05 | 1.76e-05 |
| Code 8 | 245435 | 1044 | original | 1.59e-05 | 2.95e-05 | 2.48e-05 | 1.76e-05 |
| Code 8 | 245435 | 1044 | fp64 | 5.73e-06 | 1.9e-05 | 1.62e-05 | 6.41e-06 |
| Code 5 | 242105 | 2348 | cached | 6.63e-06 | 1.9e-05 | 1.9e-05 | 4.73e-06 |
| Code 5 | 242105 | 2348 | original | 6.63e-06 | 1.9e-05 | 1.9e-05 | 4.73e-06 |
| Code 5 | 242105 | 2348 | fp64 | 5.83e-06 | 2.05e-05 | 1.73e-05 | 2.82e-07 |

## Diagnostic head calls

Retain the 1.5 GiB BF16 source throughout. Stage each arm separately, check dispatch and repeated outputs, warm three times then synchronize nine single-row calls cycling the three rows. Median (minimum–maximum) includes host launch and synchronization. Both orders beat uncached and cleared the 5% regression limit against cached FP32. Free memory was 5.223 GiB before each arm. Device free memory is sampled after the calls. Peak is the allocator maximum including staging. The BF16 stage includes a full tensor reversibility check. Its temporary allocations were not isolated, so the 1.5 GiB difference in derived storage cannot be claimed as usable capacity.

| Order | Head | Derived GiB | Stage ms | Call µs | Peak GiB | Reserved GiB | Free GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | off | 0.0 | 0.01 | 8902.0 (8857.4–9361.9) | 53.219 | 53.297 | 5.170 |
| 1 | cached_fp32 | 3.0 | 4.10 | 3566.9 (3540.6–3637.2) | 56.172 | 56.250 | 2.217 |
| 1 | BF16 | 1.5 | 133.37 | 1436.4 (1411.8–1482.0) | 55.417 | 55.500 | 2.967 |
| 2 | BF16 | 1.5 | 32.02 | 1574.3 (1542.3–1621.4) | 55.417 | 55.500 | 2.967 |
| 2 | cached_fp32 | 3.0 | 56.15 | 4064.3 (3571.5–4123.6) | 56.172 | 56.250 | 2.217 |
| 2 | off | 0.0 | 0.01 | 9372.4 (8902.4–9395.7) | 53.219 | 53.297 | 5.170 |

No end-to-end prefill, decode, elapsed, workload capacity or fresh #105 qualification followed the failed gate. Any future comparison needs a new registration separating verification scratch from staging. No INT8 or format conclusion follows.
