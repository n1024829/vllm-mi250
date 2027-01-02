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

## Propagating the first-token error · 1 January 2027

A CPU experiment reproduced the exact layer-seven order reported by all eight ranks in 12837. **Changing just one projection at layer two was sufficient.** The stored rank reports lack the distributed intermediate operands. This experiment identifies a mechanism that can produce the swap. Verifying its role in the device failure still requires those operands.

Use source `8f8ca9942a67b158cf668612968b68416cb10004`, the runtime and checkpoint above, two CPU threads, AVX2 and one OpenBLAS thread. The trace and failure manifests above were unchanged. Match each mapped range against the four-position history (`cf550859e375507a8cc9e50fe51a11e6c07563b60e8b60a025f01e5a734eef34`). Replay token 1 with fresh state. Require the native chronological control to reproduce every stored residual through layer five and all 512 layer-seven scores exactly.

For the comparison, replace each unscaled BF16 projection in the first six blocks with FP32 products accumulated by column modulo the [decode kernel width](../../src/vllm_cdna2/models/mistral5/mistral5.py). Use 128 lanes when the width divides evenly by 128 and 64 otherwise. Sum lanes with CPU PyTorch. For logical TP8, split the GDP output and dense and shared W2 inputs and weights into eight contiguous pieces before choosing the lane count. Sum FP32 partials before rounding, either in rank order or by pairing adjacent ranks recursively. Keep chronological attention, recurrent updates, gates, packed experts and writes on the CPU control. Recompute the layer-five decision, requiring its original order, then score layer seven on the resulting residual.

### Two rounding boundaries

- **Layer two, recurrent key output 8326.** On identical normalized input the native dot was 30.9375, exactly the BF16 midpoint. The lane sum was 30.9374961853 and the FP64 control was 30.9374953373. BF16 stored 31 versus 30.875. This was the only changed key word. Changing only this projection and returning to native arithmetic for every subsequent projection changed 17 residual words at layer two, 544 at three, 1,027 at four and 6,400 at five. The layer-seven score gap for 432 minus 82 became −0.00116813. Changing only query or value left the layer-two residual exact. Restoring only the key projection in the unsharded lane comparison restored the layer-seven order.
- **Layer one, dense W2 output 2687.** With identical local projections, adding the eight contributions in rank order gave 0.0100402841344. Pairwise addition gave 0.010040283203125, exactly a BF16 midpoint. The stored values were 0.01007080078125 and 0.010009765625. Only the second residual stream changed at that coordinate. The altered layer-two input changed its key even with the native projection.

### Component comparison

The table gives the signed layer-seven score gap. A negative sign reproduces the complete failed list with 82 ahead of 432. A positive sign retained the complete CPU list. The native gap was +0.00066209.

| Projection order before the first MoE | Serial TP8 | Pairwise TP8 |
| --- | ---: | ---: |
| Decode lane simulation | −0.00114620 | −0.00160372 |
| Eight key lanes without a panel restart | −0.00114620 | −0.00160372 |
| Eight key lanes with a restart at column 4096 | +0.00068545 | −0.00160372 |
| Eight lanes for each dense W2 partial alone | −0.00114942 | −0.00114942 |
| Key restart and ordered dense W2 partials together | +0.00068545 | +0.00068545 |

The combined control restored all residuals through layer two. Layer five still had 2,280 changed BF16 words and relative L2 0.00032542 for both orders. The maximum absolute layer-seven score error was 0.00235009. Independently starting each preceding block at its exact reference input kept all three orders at layers 7, 58 and 65. The projected layer-63 residual differed in 424 words, moving the 395 versus 120 gap from 0.00410336 to 0.00365788. The two later membership failures remain open.

The standalone target check exposes the combined experiment with `--ordered-prefix`. It reuses Nano's eight-lane FP32 kernel for the two contiguous key panels and each local dense W2 before the first MoE. Round keys after adding the two panels and dense W2 after the existing reduction. Keep weights and routing rules intact. Omit the flag and rebuild the graph to roll back.

The pinned CPU Triton interpreter matched an independent NumPy FP32 cumulative sum for eight output rows per panel around 8326 and per rank around 2687. The key sum was 30.9375 and both W2 sums were 0.0100402841344. No GPU ran this change. The earlier unpanelled six-layer device experiment 12837.19 still failed on code position one. Keep the candidate opt-in pending graph dispatch, all positions, eight-rank reductions, reset and the original numerical checks. No capacity or timing claim.

## Accumulation before layers 58 and 65 · 1 January 2027

CPU job 13310 used source `cfd56c8682ef5ce77970d8d1c29272545e6d428e`, two threads, the same pinned runtime, checkpoint, trace and failure manifests as the first-token experiment above. Source imports only. Native execution from the reference input reproduced every stored output in the two windows. All 76 accessed ranges matched the four-position history.

Start independently at each block listed below, with its exact three input streams and fresh state for token 1. Propagate the decode lane simulation through the block preceding the gate under study. Compare both logical TP8 summation orders. Recompute the route before loading the selected experts. Stop a trajectory on the first changed list or residual relative L2 over 0.01. No trajectory changed an earlier route. Serial and pairwise sums gave identical entries in this table.

| Gate | Starting layer | Changed residual words | Residual relative L2 | Normalized relative L2 | Peak score error | Tenth ID | Reference winner minus distributed replacement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 58 | 49 | 7,100 | 0.002241 | 0.004090 | 0.011726 | 441 | −0.002633 |
| 58 | 51 | 5,207 | 0.001707 | 0.002895 | 0.005142 | 422 | +0.000653 |
| 58 | 53, 55, 56 | 0 | 0 | 0 | 0 | 422 | +0.002271 |
| 65 | 58, 60 | 19 | 0.000104 | 0.000273 | 0.000450 | 395 | +0.004136 |
| 65 | 62, 63 | 424 | 0.000301 | 0.000670 | 0.000847 | 395 | +0.003658 |

At 58 the original CPU ranks ten through thirteen were 422, 441, 93 and 407. The gap between 422 and 441 was 0.000762. The last column compares 422 to 407 at 58 and 395 to 120 at 65. Starting at 49 reversed the 422 versus 407 comparison but **441** won the last slot. This is a new failed order. Neither distributed membership change was reproduced. The window for 65 starts with the original input to 58 and its original route. It cannot establish the downstream consequences of the distributed substitution.

### Isolating layer 49

Job 13313 repeated the serial comparison using the same build and settings, verifying 45 ranges. On native inputs five projections changed BF16 words. For each, substitute just that projection into the native block, then repeat in reverse by restoring just that projection in the simulated block. In both tests use the serial simulation from layer 51 onward. Preserve all exact route checks.

Only the recurrent key projection changed the layer-49 output. The simulated key alone changed 1,170 residual words (relative L2 0.001133) and reproduced the 7,100 changes at 58. The score gap for 422 minus 441 was −0.002923. Restoring only the key projection restored the exact layer-49 residual and the original layer-58 ordered list with gap +0.002744. The residual at 58 still differed in 5,207 words. The routed down projection, query, value and output projection each had no effect on that choice in either direction.

A separate two-thread CPU check of the same key operands with eight lanes and a restart at column 4096 reproduced all 15,360 native BF16 words. The ordinary decode simulation changed two.

| Output | FP64 control | Native BF16 | Simulated BF16 |
| ---: | ---: | ---: | ---: |
| 5175 | −0.00000308118945 | −0.00000298023224 | −0.00000312924385 |
| 6475 | −0.26660156567 | −0.267578125 | −0.265625 |

The existing `--ordered-prefix` ends before the first MoE. These results do not extend its coverage to layer 49. Compare the actual key and convolution outputs and all rank residuals before attributing the 407 or 120 substitutions to this mechanism. No GPU ran these CPU diagnostics. There is no new peak HBM, latency or serving claim.

## Captured key and dense projections on MI210 · 2 January 2027

Job 13462 tested `922ea22b1d2e081417e517dfde88cc928b7664d1` on one exclusive MI210. This isolates projection arithmetic on fixed token-one inputs from 12837.20. No rank communication or target traversal occurs here.

Use the CPU trace tensors and scores with SHA256 `317f7de67f57822ddb69ccb79a76c79b0570ce89deb1ea80f36fc5edbc8fe517` and `86baa4fb06343225d68fac47128667cf399432515da0f90893750dabc68ee475`. Check the mapped weight ranges against the four-position manifest above. For each graph warm up three times, capture both implementations, then replay on the real input, zeros and the original input. Require finite values, zeros and exact restoration.

- For layers 2 and 49 use CPU `wide_read` on the saved input. Compare fused GPU QKV with `OrderedKeys`. Require identical GPU query and value outputs, BF16 keys equal to native CPU and both FP32 panel results equal to an independent CPU calculation. Restart at column 4096 for the remaining 1536 terms.
- For layer 1 apply the CPU decode lane simulation to W1 and activate the BF16 result. Split the input and W2 into eight matching slices. Capture `target_graph.fp32` and `gdp_graph.ordered_partial` for each slice separately. Compare the ordered FP32 outputs before summation. Combine the returned contributions on CPU in serial and balanced order.
- For each independent FP32 control, multiply in FP32, group successive columns in eights and take NumPy cumulative sums down the groups. Add lanes 0–3 to 4–7, then sum adjacent pairs and the final two values. Use the same order within each panel or rank.

The 46 focused CPU tests passed. PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, AVX2 ATen, two OpenMP threads and one OpenBLAS thread. Same runtime image and checkpoint as under Reproduction and limits. Installed 0.2.0 wheel SHA256 `f8e83d4a62be54e4a6bbd8f92675fbbaca1bbe4bf5958283a915e4a12a8c160d`. Private probe SHA256 `696232a6720ea83fe0e37138232c20c038c4d8eda3b36dcc747fabbbbe4f26d4`.

### Results

All four verified ranges matched. Both graphs for keys preserved Q and V exactly. The ordered implementation matched every native BF16 key and all four independent FP32 panels. All ten graphs passed the zero and restore checks.

| Layer | Key words | Fused GPU differences from CPU | Changed indices | Ordered differences |
| ---: | ---: | ---: | --- | ---: |
| 2 | 15,360 | 2 | 8326, 14219 | 0 |
| 49 | 15,360 | 3 | 5175, 6475, 12196 | 0 |

At 8326 the GPU baseline stored 30.875 and the ordered result was 31. At 5175 the baseline was −3.15904617e-6 and the ordered result was −2.98023224e-6. At 6475 the values were −0.265625 and −0.267578125. The CPU lane simulation above missed 14219 and 12196 and gave a different baseline value at 5175.

Each of the eight ordered GPU W2 contributions matched its independent FP32 control exactly. For both addition orders the baseline at 2687 was 0.0100402869284 and the ordered output was 0.0100402841344. After the BF16 store **zero** words differed between the two implementations in either comparison. The simulated W2 rounding change did not reproduce on these device partials.

Startup and all-user accounting showed no other allocation on the node from 11:59:20 to 12:01:18 UTC. Peak allocated / reserved bytes were 810,549,248 / 819,986,432 for the probe. Report SHA256 `d2cdcdbeb4b3b58d64e84a13d61ea5ce917c91d5cd3d2d1ce1ac560ae1b94470`.

Keep `--ordered-prefix` opt-in. Omit it and rebuild the graph to roll back. Layer 49 was tested separately and remains outside that flag. Preserve the integrated failure in 12837. Actual distributed inputs, convolutions and residuals are still needed to explain the changes to experts 407 and 120 at layers 58 and 65. No timing, distributed capacity or serving qualification.
