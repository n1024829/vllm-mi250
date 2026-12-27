# Flash arithmetic for the pinned Linux history · 27 December 2026

[Job 12458](2026-12-27-flash-stream.md#ordered-retry-result) stopped at position zero, checkpoint layer 23 in ordered mode and layer 56 in assisted mode. The ordered draft exceeded the 0.01 hidden relative L2 limit at step 2. That log cannot identify which operation first diverged. Keep the original failures and limits.

The [MI210 parity results](#mi210-parity-results) below cover the repaired mode. Serving remains disabled.

## Candidate

Commit `85afde954dfb20e89aeba433481a7b3098400859` adds the final packed reduction to the [aligned mode](../../src/vllm_cdna2/models/mistral5_flash/aligned.py) introduced in `5b5b181`. The candidate wheel SHA256 is `6fe58518dd95a36ab0a9ff66317214eff64348c748686ad86c2844ca175fe52b`. The pinned image SHA256 is `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The original Flash revision is `418b84aa0a1f4c912fe220f544f515a44b259389`. Checkpoint bytes and locks are unchanged.

- The [gate experiment](2026-12-27-flash-cpu.md#reproducing-the-layer-56-swap-on-cpu) showed that identical IDs can mask different gains. Accumulate the gate with 16 panels of 320 columns and two of 256. Apply bias only when ranking, keep ties stable and normalize the ten original sigmoid scores in the measured order. Dense products retain their 4,096-column panels.
- Apply the ordered RMS and recurrent operations to the Flash dimensions. Short attention uses 16 lanes and an adjacent-pair reduction. Limit this experiment to eight chronological positions. Static tables for BF16 inputs use the scalar functions and checkpoint parameters. All live candidate state and projections stay on the device.
- Use the existing packed reader and panel kernel for both expert projections. The [staging operation](../../src/vllm_cdna2/models/mistral5_flash/expert_panel.py) reverses adjacent activations and their corresponding weight nibbles together. Each scale still covers the same 32 values. Pad only the end of the 1,536-wide reduction with zeros. Round once after accumulating the FP32 panels.

## Isolating the expert products

The first CPU rehearsal used the reference expert operation. Replacing it with an explicit simulation of the previous four FP32 accumulators changed 45 BF16 expert outputs over 30 calls before the stop. The largest absolute difference was 0.00006103515625. The first changed residual was at position 1, checkpoint layer 19. Four words differed. Position 3, layer 30 selected the same ten experts in a different order. This isolates an additional failure mechanism in the replay. It does not explain the earlier device failure by itself.

With PyTorch 2.13.0+rocm10.1.0, `ATEN_CPU_CAPABILITY=avx2` and one OpenBLAS thread, the oneDNN trace on the EPYC 9534 still reported `brg_matmul:avx512_core_bf16` for the BF16 batched products. The accumulation restarts every 1,024 columns at one, three, six and eight threads. Within each pair, the odd column contributes first. Reproduce the measurement with a BF16 matrix of 256 rows at each width and a column of ones.

1. In separate zero rows put +1 at the first column of the suspected panel, −1 at a later odd column and 2⁻²⁸ at the preceding even column. Move the pair forward. The small term survives when the large terms cancel in the same partial sum. Repeat from the first pair where it disappears.
2. At width 7,168 place +1, −1 and 2⁻²⁸ in three distinct panels. All 210 permutations agreed with serial addition of the seven partial sums. The small term survived in 70 cases.
3. Independently decode the staged experts. Visit adjacent products in the measured order and apply FP32 cumulative sums within each panel. Add partials in order. Compare all ten output slots against `cpu.expert_slots` on identical live inputs and feed the computed slots forward.

## Verification

With the measured order, the six-thread host replay matched all 1,470 selected expert outputs across the draft and target. All 144 ordered target gates, 224 residual tensors and four final hidden rows matched exactly. This first check used the CPU vocabulary scorer and matrix-vector operations inside the dense panels.

To repeat the target comparison, start with the verified input IDs and carry each residual forward. Visit each physical layer once, processing its four chronological positions with the same cache or recurrent memory. At each gate, compare both logits and normalized gains to the single-row CPU operation on the candidate's live input. Check the ordered list before loading its ten experts. Compare against the private capture after each physical layer. This loop uses the recorded input IDs. The device command below must feed back its own predictions.

A second CPU rehearsal installed the candidate wheel and used its actual packed staging operation. For each dense and vocabulary panel, accumulate eight lanes in FP32, add lanes 0–3 to lanes 4–7, then reduce adjacent pairs. Keep the vocabulary scores in FP32. Every slot, gate, residual and final hidden comparison above still matched. The three synthetic draft steps also matched all ordered experts, hidden states and KV rows. All six full-vocabulary greedy decisions matched.

| CPU simulation | Peak logit relative L2 | Peak absolute logit difference |
| --- | ---: | ---: |
| Three synthetic draft steps | 1.713 × 10⁻⁷ | 0.000008584 |
| Three target decisions | 3.422 × 10⁻⁷ | 0.000004054 |

Values are rounded up. The largest target selected log-probability error against the independent scan was below 0.00005922 nat. No device execution or acceptance measurement is implied by these simulations.

Ruff, wheel build, 86 focused Flash tests and 428 pinned runtime CPU tests passed on the candidate. A separate run including the shared Nano ordered tests passed 114 tests. All ten GitHub checks passed, including the CPU and draft CPU tiers.

The [offline driver](../../src/vllm_cdna2/models/mistral5_flash/offline.py) compiled 15 gfx90a specialisations. Each full-width expert direction used 70 VGPRs and 23 SGPRs with no reported spills, scratch or LDS. The Triton interpreter matched the independent FP32 sums for two routes on one tile per direction, including the padded tail. It also checked the gate, TP8 tiles, normalization and recurrent operations.

## MI210 check and rollback

Use the [bounded target procedure](2026-12-27-flash-stream.md#bounded-target-generation) and the original `ref` array with fresh private report paths. Job 12510 requests one MI210 and eight CPU threads for up to 40 minutes. Job 12508 was cancelled while pending after the four-accumulator replay failed. It consumed no GPU time.

~~~sh
module=vllm_cdna2.models.mistral5_flash
export ATEN_CPU_CAPABILITY=avx2 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -m "$module.mi210" "$FLASH" "$PRIVATE/draft-aligned.json" --mi210 --mode aligned
python -m "$module.stream" "$FLASH" "$HISTORY" "$PRIVATE/target-aligned.json" --mode aligned "${ref[@]}"
~~~

Check the draft and target independently. Require three draft steps with growing KV, four target positions, 224 residuals, 144 target gates, 48 attention calls and 160 recurrent updates. Require exact ordered experts and greedy IDs, finite tensors, relative L2 ≤ 0.01, peak absolute logit error ≤ 0.1 and selected log-probability error ≤ 0.1 nat. Record the first changed residual and distinguish expert order changes from membership changes.

Rollback consists of omitting the device commands and returning to the offline CPU procedure. Serving remains disabled. There is no timing comparison. The short screen cannot establish representative acceptance, throughput or MI250 readiness.

## Device diagnosis

Job 12510 used the candidate wheel above on an MI210. The aligned draft matched every ordered ID and the KV cache. At step 2 the hidden relative L2 was again 0.01282112 against 0.01. The first logged difference was 90 residual values before expert mixing. The target process received signal 9 after the draft failure. Slurm recorded 4m18s for the job and supplied no further cause. There was no target result.

Job 12515 isolated the three draft steps on an MI210 with the same commit, wheel and settings. It took 1m32s. On identical inputs the initial, query and attention output projections were exact against the compute host. At step 2 four of 8,192 BF16 attention values differed, by at most 0.001953125. The resulting hidden row differed in 4,574 places and peak logit error reached 0.134766. The diagnostic collected operands independently and continued after measuring the error. It cannot count as a pass.

The captured GPU queries, keys and values were identical to the login CPU's. The GPU attention calculation matched the 16-lane specification. The control in the same job used the EPYC 7F52 host's Zen BLAS dispatch. With the same pinned runtime, identical operands and `OPENBLAS_CORETYPE=Zen` on the login CPU, short query-key products accumulated serially and reproduced those four changed values. The login host's SkylakeX dispatch used 16 lanes. Setting the ATen capability alone did not choose the BLAS reduction.

## Live draft repair

Commit `288863cbd3691b54952d3b16b768cfbf4234591d` uses a fixed synthetic CPU query and strided key views to identify the live draft control's reduction before executing the model. The probe checks two and three rows, accepts only the two measured orders and fails on an unknown result. The first step has one key with unit softmax weight. The candidate computes all live dots on the device. It receives no reference operands or outputs. Target replay retains the 16-lane reduction of the original frozen Linux history.

Both measured reductions reproduced every captured attention value against their own host controls. A full CPU simulation of the new wheel under Zen dispatch reproduced the three compute-host draft steps. KV, residual, shared and shortcut inputs, every normalized gain, ordered route, hidden row and greedy ID matched exactly. The wheel SHA256 is `a9903b1c1388754e63384420c5c60fa4d3a3c1da1fe2fd97a5b0fc1291d2a905`. Job 12517 repeats both device commands sequentially with the same image, reference hashes, limits and 40-minute budget.

## MI210 parity results

Job 12517 ran the draft followed by the target on one AMD Instinct MI210 with HIP 7.16.26385 and PyTorch 2.13.0+rocm10.1.0. It completed successfully in 7m12s. The installed wheel from `288863c` passed Ruff, 90 focused Flash tests, 428 pinned runtime CPU tests and all ten GitHub checks. The expanded run including shared ordered tests passed 118 tests.

| Device check | Exact comparisons | Maximum absolute logit difference | Peak allocated bytes |
| --- | --- | ---: | ---: |
| Synthetic draft | 3 hidden rows, growing KV, 30 ordered experts and 3 predicted IDs | 0.000008584 | 12,747,964,928 |
| Streamed target | 224 residuals, 4 final hidden rows, 144 ordered routes and 3 generated IDs | 0.000004054 | 4,046,120,960 |

The draft selected the serial reduction. Step 2 hidden relative L2 fell from 0.01282112 to zero. The target passed layers 23 and 56 at every position with no changed residual. The largest selected log-probability error was below 0.000000805 nat. Target dispatch included 1,920 dense calls, 48 attention calls, 160 recurrent updates, 144 gates, 144 expert banks and three vocabulary calls. Peak allocations cover PyTorch tensors in separate processes. The streamed target staged only the selected experts after computing each full gate.

The result clears these failures for this opt-in workload. The original modes and the separate sampled-vocabulary discrepancy remain unresolved. Longer histories and draft acceptance on live target states require their own checks. Keep the offline CPU fallback and leave serving disabled.
