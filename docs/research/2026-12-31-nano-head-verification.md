# Measure verification memory for the Nano BF16 head

31 December 2026 UTC · [#427](https://github.com/n1024829/vllm-mi250/issues/427) · MI210 job 13238

Order 1 passed the registered diagnostic. Verifying in slices reduced extra verification peak from 768.01 to 12.00 MiB. Relative to cached FP32, sliced BF16 saved 1.493 GiB of peak allocation and left 1.500 GiB more device memory free after calls.

Order 2 passed the registered diagnostic. Verifying in slices reduced extra verification peak from 768.01 to 12.00 MiB. Relative to cached FP32, sliced BF16 saved 1.493 GiB of peak allocation and left 1.500 GiB more device memory free after calls.

## Method and limits

Keep the [13227 rejection](https://github.com/n1024829/vllm-mi250/pull/425) and the [serial exact failure](2026-12-31-nano-head-layout.md). Use one TP1 target on MI210, no MTP or prefix reuse, the original BF16 weight and the [same serial kernel](https://github.com/n1024829/vllm-mi250/blob/dcb265b/scripts/nano_head_layout.py). Preserve the source in every arm. Include packing, verification and the isolated calls. The host also ran a four-CPU allocation without a GPU. Treat latency as diagnostic.

- Source `ce1feba26261cf8e7be6181c6e9fabfff4b9857c`, checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`
- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `e973e9a902da9c3aae3e7ded77e4d2c3944abce08a1a0f8f15f3f299beb1be4c`

Reshape the source into blocks of 128 output rows. Compare all BF16 words against the transposed packed view with one equality call or 64 calls of 4,096 rows each. Both cover 262,144 × 3,072 entries. Flipping the last word failed the sliced check. Restoring it passed. Require at least 0.5 GiB lower verification peak than the full check, 1 GiB more free and 1 GiB lower allocator peak than cached FP32. Require a faster median than uncached and at most 5% slower than cached in both orders.

Both layouts produced identical logits on the three selected rows. The seed 322 synthetic and real numerical receipts matched 13227 byte for byte. All serial layouts reproduced 4,688 different words on the all-ones input, matched the CPU FP32 order and rejected a lost accumulator. The five reference controls passed. Winners agreed with both controls and FP64 on the first English, last code and closest code row. The largest log probability difference was under 0.000030 nat over the full vocabulary, including the lowest 1% and EOS. Fresh uncached projection and English rollback passed.

## Memory and time

Free memory is sampled, with no interpolation between points. Each sequence runs from entry to preparation, verification and the end of calls. Peak allocation and peak reservation are cumulative since entry to each arm. Units are GiB. Three warm-ups precede nine synchronized one-row calls. Report median (minimum–maximum) in microseconds.

| Order | Head | Free | Peak allocated | Peak reserved | Staging ms | Call µs |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Uncached | 5.219 → 5.219 → 5.219 → 5.166 | 53.170 → 53.170 → 53.170 → 53.222 | 53.248 → 53.248 → 53.248 → 53.301 | 0.44 | 8906.8 (8879.4–8974.3) |
| 1 | Cached FP32 | 5.219 → 2.219 → 2.219 → 2.215 | 53.170 → 56.170 → 56.170 → 56.175 | 53.248 → 56.248 → 56.248 → 56.252 | 4.53 | 3575.3 (3545.1–3591.2) |
| 1 | Full BF16 | 5.219 → 3.719 → 2.969 → 2.965 | 53.170 → 54.670 → 55.420 → 55.420 | 53.248 → 54.748 → 55.498 → 55.502 | 136.44 | 1436.4 (1421.1–1457.8) |
| 1 | Sliced BF16 | 5.219 → 3.719 → 3.719 → 3.715 | 53.170 → 54.670 → 54.682 → 54.682 | 53.248 → 54.748 → 54.748 → 54.752 | 36.78 | 1567.6 (1559.6–1589.2) |
| 2 | Sliced BF16 | 5.219 → 3.719 → 3.719 → 3.715 | 53.170 → 54.670 → 54.682 → 54.682 | 53.248 → 54.748 → 54.748 → 54.752 | 36.64 | 1566.7 (1559.1–1583.8) |
| 2 | Full BF16 | 5.219 → 3.719 → 2.969 → 2.965 | 53.170 → 54.670 → 55.420 → 55.420 | 53.248 → 54.748 → 55.498 → 55.502 | 34.07 | 1563.1 (1536.7–1580.6) |
| 2 | Cached FP32 | 5.219 → 2.219 → 2.219 → 2.215 | 53.170 → 56.170 → 56.170 → 56.175 | 53.248 → 56.248 → 56.248 → 56.252 | 39.44 | 4058.3 (3573.1–4093.9) |
| 2 | Uncached | 5.219 → 5.219 → 5.219 → 5.166 | 53.170 → 53.170 → 53.170 → 53.222 | 53.248 → 53.248 → 53.248 → 53.301 | 0.45 | 8963.0 (8426.9–9087.4) |

No end-to-end throughput, usable workload capacity or quality qualification follows from an isolated projection. Keep the existing graph and cached FP32 control. Any workload candidate needs its own dispatch, state, rollback and fresh [#105](https://github.com/n1024829/vllm-mi250/issues/105) checks.
