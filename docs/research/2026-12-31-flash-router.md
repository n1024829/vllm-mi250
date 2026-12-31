# Flash first-token route diagnostics · 31 December 2026

[Job 12837 on PR #245](https://github.com/n1024829/vllm-mi250/pull/245) failed exact routing on input ID 1. All eight rank reports matched. Seven of 36 ordered lists differed and two acquired a different member. The final hidden relative L2 of 0.00631614 does not clear a route failure. Keep the resident graph disabled.

## Identical residuals

I checked all eight reports against the original failure manifest, then replayed the CPU input **before** each failing block from 12837.20. I used the original shortcut reader, RMS weight, 512 gate rows and logit biases, with range hashes checked against the four-position history. All 3,584 FP32 ranking scores exactly reproduced the frozen CPU scores. Every alternate reduction below kept all ten experts in order.

| Layer | Integrated failure | Smallest adjacent gap in top ten | Tenth minus eleventh | Largest absolute score delta across controls |
| ---: | --- | ---: | ---: | ---: |
| 7 | 432 and 82 reversed | 0.00066209 | 0.00813913 | 7.153e-7 |
| 58 | 407 replaced 422 | 0.00455666 | 0.00076199 | 1.908e-6 |
| 65 | 120 replaced 395 | 0.00560027 | 0.00410336 | 4.769e-7 |
| 49 | Order | 0.00476909 | 0.09907103 | 1.021e-6 |
| 51 | Order | 0.00043416 | 0.02025080 | 9.537e-7 |
| 53 | Order | 0.00174952 | 0.01237202 | 1.431e-6 |
| 63 | Order | 0.00105256 | 1.91878545 | 9.948e-7 |

To reproduce, use the CPU wide read on the three residual streams. Keep its BF16 output fixed. Compare the original FP32 linear projection plus bias to three controls.

1. Accumulate matrix-vector products and add the bias in FP64.
2. Sum FP32 products into 128 lanes over successive 128-column blocks, reduce the lanes with PyTorch and add bias.
3. Split both operands into eight equal contiguous column ranges. Add their FP32 matrix-vector products in rank order, then add bias once.

Use stable descending order throughout. The third control measures sensitivity to partitioning. The integrated gate is replicated. These controls cannot establish what the device saw at the block input.

## Expert reductions after selection

I held the original IDs and normalized gains fixed. Project the same shortcut to the latent width, then compare the ten original BF16 expert slots with the [#103 logical TP8 control](https://github.com/n1024829/vllm-mi250/blob/b6a83ac0f2b4e9d747659b54f2b9c832cfe221aa/src/vllm_cdna2/models/mistral5_flash/tp8.py). Gather W1 rows, confirm identical MX activations across rank slices and sum eight W2 partials in FP32 before rounding. The tree pairs adjacent ranks recursively. Weight slots by their original gains and reduce in slot order.

| Layer | Peak W2 delta, serial / tree vs full FP32 | Changed BF16 slot words, serial / tree vs full FP32 rounded | Changed mixed BF16 words, serial / tree vs original CPU |
| ---: | ---: | ---: | ---: |
| 7 | 9.314e-10 / 9.314e-10 | 2 / 2 | 0 / 0 |
| 58 | 1.193e-7 / 5.961e-8 | 1 / 1 | 0 / 0 |
| 65 | 1.863e-9 / 1.863e-9 | 2 / 1 | 1 / 0 |

Rounding the unsharded FP32 result changed one slot word per layer against the original BF16 calculation. All three mixed vectors matched the original CPU calculation. The serial difference at 65 occurs after selection and cannot explain the changed membership at that layer. Neither simulated order establishes the RCCL reduction order. No default changes follow from this comparison.

## Reproduction and limits

- Target source `4602d050311362d4d6c91e03bc0137418fef442c`. CPU controls used source imports in the pinned runtime, PyTorch 2.13.0+rocm10.1.0, four threads, AVX2, one OpenBLAS thread. No new GPU timings.
- Runtime SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Checkpoint `418b84aa0a1f4c912fe220f544f515a44b259389`.
- Failure manifest SHA256 `bc2d0f44bf348c2bc0e44899afc70f1d3568886e5c7cdb7d364de08ad230f018`. CPU trace manifest SHA256 `c1df4b3006f1a9abca37ea1ce0c6e7287d7e8bd15b9d4392323abe415ff59f3d`.
- Private seven-layer operands SHA256 `3bf35302316449f38cac5ad3e0c156e4b26fc0653be8ef9a8a225edb3d7192cd`. No checkpoint tensors are committed.

## One-MI210 replay · 31 December 2026 and 1 January 2027

Jobs 13269 and 13278 used the same target source and operands above, wheel SHA256 `eab5c3fb1fc68bf6d8b027d147125aede380635e2357e635de9fa5f9b5d38e66`, HIP 7.16.26385 and one MI210. The first run failed at layer 7, gain index 7, absolute error 1.221895e-6 against 1e-6. The second collected each independent input before failing on the same check. It replayed 7, 58, 65, 49, 51, 53, 63 and 7. Peak allocation was 5,977,088 bytes and reservation 25,165,824 bytes for this isolated probe.

All seven ordered ID lists matched, including both previously changed memberships. At layer 7, selection from CPU logits was exact. Projecting CPU-normalized input changed gains by at most 8.941e-8. Starting instead with the reference residual changed one BF16 normalized word (relative L2 1.143e-5). The mixed input and FP32 mean square plus epsilon were exact. The inverse differed by 1.9073486328125e-6, one FP32 step. Supplying the CPU inverse restored the exact normalized vector. Reducing the CPU inverse by one step changed coordinate 2770 alone and reproduced the relative error. Layers 65, 51 and 53 had small mean square differences that left the normalized BF16 output unchanged.

The independent [layer-five reduction check](https://github.com/n1024829/vllm-mi250/pull/227#issuecomment-8268062759) retained the layer-seven order in both trees. Neither that result nor matching same-input IDs explains the accumulated distributed failure. The original manifest and the gain failures remain part of the record.

## Split root control

On 1 January 2027 job 13280 changed only the shortcut RMS operation to FP32 square root followed by a separate reciprocal. The component replay called `shortcut_rms(..., split_root=True)` from `b94dabf589c3d2efd66a97c3dfdf0dce596014b6`, wheel SHA256 `4d43673b06511ce1a306fa2e133604e88403b7432ad2a4289540635a616d4b75`. All 43 focused CPU tests passed. The same MI210, runtime, graph stages, seven rows and repeated layer 7 gave identical normalized BF16 words and ordered IDs in all eight replays. Maximum layer-seven gain error dropped to 8.941e-8. Worst gain error across layers was 2.683e-7 at 51 against the original 1e-6 limit. Memory peaks matched 13278.

Only this isolated arithmetic failure is resolved. The integrated `Target` constructor keeps `split_root=False` for rollback. No distributed execution or throughput claim follows from the replay.
