# Flash draft arithmetic and live verification · 31 December 2026

The [earlier failures](2026-12-27-flash-cpu.md) still fail their original exact checks. The vocabulary difference follows the projection operation. The sampled draft also has a platform-dependent attention difference, but both measured hosts reverse the same two experts at the second step. Keep serving disabled.

## Identical full-vocabulary inputs

Use the three frozen CPU hidden rows from the [aligned draft study](2026-12-27-flash-aligned.md), tensor file SHA256 `bd9809744ffefc42947b902d02c8c34a6703f93ce672322de4a980494083b3e2`. Each has 5,632 BF16 words. Score all 262,144 rows at TP8 with the unchanged vocabulary head and independently concatenate FP32 matrix-vector products over 2,048-row chunks. Use FP64 matrix-vector products on the original BF16 operands as a third control.

| Step | Greedy ID | Unequal FP32 scores | Peak difference | Head vs FP64 | Matrix-vector vs FP64 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1380 | 214,764 | 4.769e-6 | 3.775e-6 | 3.190e-6 |
| 2 | 1110 | 213,397 | 8.584e-6 | 8.779e-6 | 3.188e-6 |
| 3 | 1061 | 202,193 | 4.292e-6 | 3.397e-6 | 2.539e-6 |

All three methods agreed on all ten ordered winners at each step. For each tile size of 512, 2,048 and 4,096, independently compute both `x.float().mm(tile.float().T)[0]` and `tile.float().mv(x.float()[0])`. Compare concatenated words as int32. All nine matrix-matrix scans exactly reproduced the head. All nine matrix-vector scans exactly reproduced the independent scan. The different FP32 reductions account for the original comparison failure on these inputs. Changing tile size alone had zero effect. The historical bitwise check remains unchanged.

## Sampled prefix

Use the original 1,024-row fixture, seed 512 and token 512. Record both RMS inputs, each dense projection, both MX inputs, the ten slots, gains, ordered IDs and feedback. The second step expects 18 before 509. Both machines returned 509 before 18. The third step below is diagnostic only. The original verifier stops on the first mismatch.

- The EPYC 9534 and 7543 had identical initial BF16 inputs, step-one routes, attention and gains. One of 15,360 expert output words differed by 0.0000076294. The routed normalization, first hidden row, KV and token 1009 matched exactly.
- The first difference that reached a later decision appeared at step two. With the same queries and the same two chronological keys and values, selecting Zen OpenBLAS on the 9534 reproduced the 7543 output projection, all subsequent captured tensors and the third route. It retained the original 9534 step-one expert output. The two attention reductions are described in the [earlier isolation](2026-12-27-flash-aligned.md#live-draft-repair).
- On the 9534, switching just flattened attention word 2768 to its adjacent lower BF16 value reproduced all 138 changed output-projection words, then 36 changed normalized words. This sensitivity check is not a correction. The biased score gap for 18 minus 509 moved from −0.00059235 to −0.00099504. The third list ended in 150 on the original host and 463 under Zen. Neither reproduced the locked order.
- In an independent FP64 dense control, the first different BF16 result occurred at output 5328 of the initial MTP projection. The original FP32 dot was −0.17041014135, the midpoint was −0.17041015625 and the FP64 dot was −0.17041016415. Changing only that projection to FP64 before its BF16 store changed 4,236 first hidden words. The second-step gap became −0.00380385, the same as when recomputing every dense projection in FP64. Reject this as a repair.

The lock contains token and route IDs without intermediate activations. These tests establish causes of drift between measured controls. They cannot identify the original lock-producing arithmetic from IDs alone. No expert is forced or reordered.

## Bounded live draft

Commit `b6a83ac0f2b4e9d747659b54f2b9c832cfe221aa` adds optional `--draft-reference` and `--draft-sha256` to the [stream driver](../../src/vllm_cdna2/models/mistral5_flash/stream.py). Supply the [independently captured controls](2026-12-27-flash-real-draft.md) for the same manifest. Omit both flags to return to target-only streaming.

The target still generates every row greedily. Each depth proposes before the next target call. Only actual target pairs may advance the committed draft cache. Check the first rejection or bonus as rows arrive, replay every rejected prefix to the end without speculation, and compare the emitted sequence against the independent verifier. This is a correctness experiment with no skipped target work.

The four-position oracle emitted 1046, 1638 and 1072 in its original CPU reference. A fresh CPU draft capture verified one rejected single-slot proposal at each requested depth. The continuation is too short for wider proposals. Draft reference SHA256 `8a96a0e0ae004fad3f3d2d223488fa00035040220a588712cd896868e98e4cd4`.

Job 13264 verified the initial code position and stopped at the next position requesting a missing 11,698,176-byte expert range. Every range in the frozen manifest was present. Do not fetch a replacement or claim that this capture passed. The [frozen code and French result](2026-12-28-flash-draft-results.md) remains separate.

## Identity and limits

- Flash revision `418b84aa0a1f4c912fe220f544f515a44b259389`. Runtime SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. PyTorch 2.13.0+rocm10.1.0, AVX2, one OpenBLAS thread. Two PyTorch threads for full projection and four for the cross-host trace.
- The paired trace used source `7a084e1`. The completed vocabulary scan and follow-up controls used `b6a83ac`. The installed live candidate wheel SHA256 was `0a8784c04883321fb90dc4c8fc4f5f8decac9df7dcf7bd7f469e9a40670b1036`. All 103 focused CPU tests passed. Job 13264 used the earlier 17f7132 wheel from the frozen result.
- 13262 ended on signal 9, 13263 stopped during AVX512, and 13265 was cancelled after saving the CPU trace. Full projection counts above come from a separate completed scan. No performance, capacity increase or device qualification follows from the CPU checks.

## Rebuilding CPU controls on a different BLAS host

The optional `stream --mode capture-pinned` uses chronological CPU attention with 16-lane query-key dots and CPU softmax. It accumulates decoded expert pairs odd column first in 1,024-column panels. Only use it on the bounded, already verified histories. It requires the exact original per-position hidden tensors, route digests and complete range set before writing any layer reference. Compare the four-position capture tensor by tensor with the original oracle before extending the history. Use the original `--mode capture` to return to the native two-path reference.

Forcing Zen BLAS dispatch on the EPYC 9534 and using this order in the sampled two-step rehearsal restored both saved SkylakeX hidden rows bit for bit. The second ordered list still differed from the historical lock. Keep the two findings separate.

## MI210 live replay · job 13270

On 31 December 2026 the aligned stream at `b6a83ac0f2b4e9d747659b54f2b9c832cfe221aa` used the live candidate wheel and runtime above with HIP 7.16.26385 on one MI210. The four-position prompt and continuation matched all three reference decisions (1046, 1638, 1072), 224 layer outputs and 144 ordered routes. Maximum absolute target logit error was 4.054e-6 or less. Draft hidden states and KV matched exactly. Each depth rejected its single eligible slot, fell back once and ended with four committed positions. These are three replays of the same rejection. No accepted prefix or second proposal slot was exercised.

Peak allocation was 13,557,856,256 bytes and peak reservation was 15,305,015,296 bytes. Report SHA256 `cd9e5d4ec34fbadf8e45b60790b82e89c088605a34684b4ca3521d74965661fb`. Omit both draft flags for target-only rollback. Serving stayed disabled. The stream still evaluates every target position and supplies no resident throughput estimate.

## Live code and French · job 13273

On 1 January 2027 the one-MI210 run completed on `473095b4533d1f11f9027f09b75ab9665191991c`, wheel SHA256 `048a9f8350db1dcf0da451d2db23a32c1da8967a305d1558026f1b2170458702`, same image and HIP as 13270. Pinned capture first reproduced all 368 oracle tensors and the original file SHA256. Fresh CPU captures verified the two history manifests before aligned streaming. All 840 target layer outputs matched exactly. The six target decisions per history follow.

- Code emitted 1049, 1046, 1049, 1046, 1049, 1046.
- French emitted 1856, 10504, 5468, 13040, 21725, 1424.

Cells give accepted/proposed per round at each requested depth.

| History | Depth 1 | Depth 2 | Depth 3 | Committed positions per depth |
| --- | --- | --- | --- | ---: |
| Code | 0/1, 0/1, 1/1 | 0/2, 0/2, 2/2 | 0/3, 0/3, 2/2 | 8 |
| French | 1/1, 1/1 | 1/2, 1/2 | 1/3, 1/2 | 7 |

All ten fallback prefixes and the final committed draft KV matched the clean reference. Draft hidden states were exact and maximum absolute draft logit error stayed below 1.288e-5. No round reached an eligible third slot. These short histories exercise rejection, partial and full acceptance with live target decisions. They cannot establish production acceptance rates or speed. The peak across both was 13,558,022,144 allocated and 15,305,015,296 reserved bytes. The target-only rollback above remains available.

| History | Layer reference SHA256 | Report SHA256 |
| --- | --- | --- |
| Code | `f7264d67c9c8dbdcde21ca799a98e9685c75afea346f523eb96434fd90607e28` | `6259107abd5b00a03dff87f81adae263a4c096d1ab770dae73941123f4f0dd4a` |
| French | `c52bc6b59e283fd1dabf3c7a3ef0f50327a0f60e70421abf97e393ca46178e2c` | `af715f7b4f9ea4bbce3248ae945fef430c6c06a1203641d3a2ad51be8bc2aebb` |

## Reproducing the sampled lock on CPU · 1 January 2027

The unchanged [sampled draft probe](../../src/vllm_cdna2/models/mistral5/mistral5_probe.py) at `a35e36e3a28cb06494f63e6a2072c0e5089618dc` reproduced **all 30 ordered expert IDs** with PyTorch 2.16.0+cpu and MKL 2026.2. It emitted 1009 three times, grew the cache from one to three rows and checked each prior prefix. The pinned OpenBLAS runtime above still fails at step two. This isolates a cause of the disagreement between two measured runs. No intermediate tensors survive from the original lock capture.

Both runs used the same EPYC 9534, two PyTorch threads, AVX2, seed and input ID 512, the original 1,024 vocabulary rows and the same Flash revision. Use the source checkout on both builds with the same staged ranges. Set `MKL_ENABLE_INSTRUCTIONS=AVX2` for the CPU build. Use a fresh private output file each time.

~~~sh
export PYTHONPATH=src ATEN_CPU_CAPABILITY=avx2 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m vllm_cdna2.models.mistral5.mistral5_probe flash "$FLASH" "$report" --draft
~~~

The draft lock SHA256 was `11eeb4a1a568f94051f1f47c5a7a4a738cfbb3760728572220c0867aebbddc1c`. The unmodified MKL probe report SHA256 was `3922a81464cd2419c3dfab1b17ab9f16c545903ea11aa127b9a8d5de395c44f0`. These CPU tests used source imports without an installed project wheel or GPU.

### Which rounding difference reached the router?

The seed and both input normalizations matched exactly. The first BF16 differences were outputs 4078 and 4663 of the initial MTP projection. Exchanging them individually or together left both first hidden rows unchanged. First-step attention has just one value per head, so the differing queries also produced identical attention inputs to the output projection.

For that projection, multiply the first value row repeated across 32 heads by the 5,632 × 8,192 BF16 output matrix using the usual FP32 matrix-vector operation. Three BF16 outputs differed. Only **output 802** affected the next selection. The FP64 dot on the same operands was −0.09643548714166172. Its neighboring BF16 values have midpoint −0.096435546875.

| CPU build | FP32 dot at 802 | BF16 output | BF16 residual | Step-two score 18 minus 509 | Tenth minus eleventh |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenBLAS | −0.09643551707 | −0.09619140625 | 0.337890625 | −0.00059235 | 0.03164864 |
| MKL | −0.09643558413 | −0.0966796875 | 0.3359375 | +0.00382435 | 0.01723182 |

For the sensitivity check, substitute only the other build's BF16 output at one coordinate of the **first** `attention.wo` call. Recompute the residual, normalization, gates, expert projections and hidden feedback normally. Do not inject a route, gain or token. The check continues past a failed order only to inspect its consequences.

- Changing 802 alone in either direction reproduced the other build's five changed normalized words and reversed the second-step order without changing membership. The score gap became +0.00611794 on OpenBLAS and −0.00058472 on MKL. The first hidden row then differed from the other build by one word and zero words respectively. The third ordered list also switched in both directions.
- Changing 4785 or 5034 alone left the first hidden row and the second-step order unchanged on both builds.

The tiny projection difference propagated through four changed MX input words and 3,973 changed first hidden words in the native runs. The lock-matching dot was farther from FP64 at this coordinate. Keep both CPU controls and the exact failure. No coordinate substitution, route override or backend change belongs in inference. The full-vocabulary live histories above remain separate.

## Extending the code history · 1 January 2027

At `0b243085cae0ca4a9a67dc0fc0d443b8b04e8a43` the verifier accepts ten target positions. With a reserved bonus, the latest speculative query can attend to eight pairs. The last two teacher pairs are only appended. Both frozen and incremental verification still rebuild committed KV and replay each rejected prefix to the end. Use the existing eight-position manifest to restore the previous workload.

The aligned target needs the entire chronological prefix. At `180ded1bd99509084037072a517a12d14b0fceb6`, pad nine or ten scores to two vectors of eight lanes, mask all padding and run the unchanged shared softmax. On the EPYC 9534 with the pinned AVX2 runtime and two threads, the FP32 scores, probabilities and accumulated values and the stored BF16 output matched the native CPU calculation exactly in all 256 comparisons. For each length 7 through 10 and each seed 0 through 31, draw a 32 × 256 BF16 query and a length × 512 BF16 cache from FP32 standard normals in order. Test the cache converted directly to FP32 and again after the FP8 row round trip. Split it into strided key and value views. Compare with `((q @ k.T) / 16).softmax(-1) @ v` on FP32 operands. All 114 focused tests passed.

### One new target decision

CPU job 13308 used the first revision above. The original code manifest `b629e468971f7171375f76e028626a54a6d9f5247825f9976969085b6ae8c620` covers eight positions. Restore its private journal (identity `9f499217b3d16d4352c9c2a3d8105a6f154dcd1439ec8e6947f09f7793251fe0`) with its original generation settings. Verify the tokens, rows, hidden words and all existing range hashes against the history. Feed token 1046 to `Flash.step` at zero-based position 8. Keep schema 1 and six PyTorch threads.

Attempts 13299 and 13302 stopped on signal 9. Job 13307 restored the prefix but could not resolve the checkpoint host. For 13308 an external CPU stager served the 52 additional requested expert ranges (608,305,152 bytes). Check requested offsets against hash-verified headers for the pinned revision, validate partial responses and hash the resulting bytes. Keep the original history unchanged.

All 56 new block outputs agreed exactly between prepared and chronological execution, including the 36 ordered routes. Both full vocabulary scans selected **1049**. The chosen log probabilities were −1.3657488823 and −1.3657491234. Maximum absolute error over the vocabulary was 0.000004056 against 0.0001. The seven greedy IDs after the prompt were 1049, 1046, 1049, 1046, 1049, 1046, 1049.

- Nine-position manifest SHA256 `f481ad1478466093e7bc53a9b673401828ce5a583f06aef27d37aac82049f165`.
- Hidden tensor file SHA256 `670f1b3aec1fc251d41629488fbbe7124cbf1d07e74c346bb52328fe7707f691`.
- Native CPU draft capture SHA256 `409f858c77af20da8277d443d99e1fbe4f15f0e3480e16da6e42e3faff2cf870`. Retain this cross-host failure separately.

### First eligible third proposal on the code history

Job 13308 compared the frozen verifier with independent prepared and mutable sparse replay. The committed draft cache contained nine pairs. Each depth rejected its first two rounds. The three-proposal windows were 1860 / 1032 / 1048, 1032 / 1050 / 1046 and 1046 / 1049 / 1046. The first two corrections were 1046 and 1049. All three final proposals matched, so the final target decision 1049 served as the bonus.

| Depth | Accepted / proposed per round | Eligible by slot | Rejected prefixes rebuilt |
| --- | --- | --- | ---: |
| 1 | 0/1, 0/1, 1/1, 1/1 | 4 | 2 |
| 2 | 0/2, 0/2, 2/2 | 3, 1 | 2 |
| 3 | 0/3, 0/3, 3/3 | 3, 1, 1 | 2 |

### Cross-host draft discrepancy

Compare all 75 tensors in the earlier eight-position code control, SHA256 `8de7f58de68a07b0659d4d9f79356d0b01e34e2bc48f6ed1558b530f2f27d989`, against the identically named entries in 13308, taking the first eight rows of teacher KV. The 17 ordered routes, all 23 greedy decisions, six target logit rows and the committed cache agreed exactly. Fourteen draft hidden rows, fourteen logit rows and six provisional caches changed. Peak hidden relative L2 was **0.0325258** at draft depth 3, position 4, slot 2 (zero-based slot). Maximum absolute logit difference was **0.262064** at depth 3, position 3, slot 2. Both exceed the original limits of 0.01 and 0.10. Preserve the failure even though the greedy output agreed.

Job 13311 at `180ded1` consumed the nine frozen target rows incrementally through `LiveDraft`. The proposals, target-only tail at depth two, corrections, bonus, six recovery paths and final cache reproduced the native capture. The 84 checks had zero numerical error. Comparison against the older control then stopped at `draft.1.4.0.hidden` with relative L2 0.01276362 and maximum absolute error 0.1875. This job failed. The cross-host maxima above came from separately scanning the saved tensors.

### Replaying the same four KV rows

Job 13312 used the same `180ded1` source. The first proposal at depth two, position three agreed exactly across hosts. Feed that proposal's token 1860, hidden state and KV into the next proposal. Use identical input weights, native experts and vocabulary head. Compare native attention against `pinned_cpu.Arithmetic.attention` on the same query and four KV rows. Just **two BF16 attention outputs** differed. Native arithmetic reproduced the new hidden vector exactly, 4,740 words away from the earlier capture. Changing only the attention reduction restored every earlier hidden word. Both routes and KV matched in all three trials, including the additional trial with pinned expert arithmetic.

Run the following on the manifest-verified nine-row data, with `previous` the first return value from `real_draft.controls` using the original code digests above. The short excerpt shows the arithmetic and comparison. No saved proposal tensors enter the calculation.

~~~python
import torch
from vllm_cdna2.models.mistral5 import mistral5_vocab
from vllm_cdna2.models.mistral5_flash import pinned_cpu, verification

class PinnedDraft(pinned_cpu.PinnedCPU):
    logits = staticmethod(mistral5_vocab.logits)

trial = verification.Checks()
result = verification.verify(*data[:4], trial, ops=PinnedDraft)
for key, expected in previous.reference.items():
    actual = trial.values[key]
    if key == "teacher.kv":
        actual = actual[:8]
    assert torch.equal(actual, expected)
~~~

The pinned calculation reproduced all 75 earlier tensors exactly. On all nine rows it reproduced the new capture's ordered IDs, target scores, greedy decisions, teacher KV and verification summary digest. The new pinned control file with 84 tensors has SHA256 `979c7009dd19b2805575f688e3200962427a48db1a0f1656c4522014265977fd`. Keep both controls. These are CPU draft results on frozen target states.

The subsequent pinned target check in 13312 failed. Starting from the original eight-position journal, the ninth step requested an extra 11,698,176 bytes outside the verified offline cache. No missing expert was downloaded.

### Separating target drift from missing data

CPU job 13314 restored the journal and retained the original state of each chronological mixer. Native execution first reproduced the new hidden tensor exactly with the expected digest of all routes and the complete verified range set, offline. The saved 828 layer tensors comprise 736 earlier tensors from 13273 and 92 new ones. File SHA256 `7ae9d7bba7797cd798b5fb6626b358ad466b0b78370d72f3c5c7af8b8a59ee18`. This is a continuation from eight previously verified positions. A single native host did not regenerate all nine positions from scratch.

In the diagnostic comparison, recompute each pinned gate from its own propagated residual and stop before loading experts on the first order change. The aligned short attention matched pinned CPU attention at layer 5. One BF16 attention output differed from native execution, with no change in that block's residual. The first changed residual came at layer 7 with 377 changed words and relative L2 0.00032549. Relative L2 reached 0.00771977 at layer 9 and failed at layer 14 with 0.01805003. Continuing only to inspect the first changed list, the top ten at 16 had identical membership. The 485 minus 275 score gap moved from +0.00237113 to −0.00123197, moving 275 from ninth to seventh. Maximum absolute score change was 0.00943303. Stop here. The later offline cache miss cannot explain this earlier divergence.

### Layer 7 on the ninth position

Job 13316 isolated the block using its native saved input, restored mixer state, verified weights and the ten selected experts. With native arithmetic everywhere except the pinned expert projections the 377 changed words and relative L2 reproduced exactly. With native experts and pinned arithmetic elsewhere the residual matched the native capture bit for bit.

All 71,680 W1 outputs and all 71,680 quantized W2 inputs agreed. Of 15,360 W2 outputs only **slot 0, expert 371, output 689** changed. The native value was −0.0111083984375 and the pinned value was −0.01104736328125. The mixed word at 689 moved from −0.01220703125 to −0.01214599609375. The FP64 dot on the original operands was −0.011077879869844764, about 9.90e-10 above the BF16 midpoint −0.011077880859375.

On the EPYC 9534 repeat the isolated projection with the same PyTorch build, AVX2 ATen capability, two threads and a single OpenBLAS thread. Both `OPENBLAS_CORETYPE=SkylakeX` and `Zen` reproduced the pinned value. Then isolate the [packed CPU BF16 matrix product](../../src/vllm_cdna2/kernels/common/reference/packed_cpu.py). Decode W2 rows 512 through 767, run `torch.bmm(w[None], x[:, :, None])` on BF16 operands and inspect row 177. In fresh processes set both `ONEDNN_MAX_CPU_ISA` and `DNNL_MAX_CPU_ISA` to the limit below. On one and two threads the results agreed.

| CPU instruction limit | PyTorch MKLDNN enabled | Disabled |
| --- | ---: | ---: |
| AVX2 | −0.0111083984375 | −0.0111083984375 |
| AVX512_CORE_BF16 | −0.01104736328125 | −0.0111083984375 |

The input and tile byte hashes matched in both processes, respectively `fc670ca67ba52422d8f4f054be84b8e9b4a601b2cfc35654f6b25eed1c866281` and `2b12ba85f48cb5f0be02c6d53c744eba0223635d0842b24a5c3a7bb17a51984e`. Only this one output differed from the pinned panel control in the three failing combinations. These settings are diagnostic. Do not select an expert or a reduction based on the position.

The jobs in this section used CPU only, source imports without an installed project wheel, checkpoint `418b84aa0a1f4c912fe220f544f515a44b259389`, runtime SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, PyTorch 2.13.0+rocm10.1.0, six PyTorch threads and one OpenBLAS thread unless noted otherwise. The new nine-position CPU continuation is diagnostic. Keep the eight-position code control for rollback. Generate a separate, consistent nine-position reference on a host matching the original attention and BF16 reductions before claiming aligned target agreement. One-MI210 replay and production qualification remain open. No new GPU timing, memory or serving claim.

## First eligible third proposal on MI210 · 2 January 2027

Job 13461 replayed both **frozen** code histories with `real_draft --mode mi210` at `ba2d091610a2481bbea7f2d9a3f7994a7b245dfe`. Use the original eight-position manifest and control above, then the nine-position manifest from 13308 with the pinned draft control from 13312. Check the SHA256 of each input and the complete depth summary against its own CPU control. Neither run executed the target transformer.

One exclusive MI210, 11:55:20–11:58:18 UTC. Startup placement and all-user accounting showed no other allocation on the node. Checkpoint `418b84aa0a1f4c912fe220f544f515a44b259389`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, installed 0.2.0 wheel SHA256 `af28d6d4fe71cb69afddc60c6641c967f1136fd9f75a926d35b1fc70e48dd966`. PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, AVX2 ATen, two OpenMP threads and one OpenBLAS thread. All 114 focused CPU tests passed.

| Frozen positions | Checked tensors | Accepted / proposed at depths 1, 2, 3 | Target decisions | Vocabulary calls | Peak allocated / reserved bytes |
| ---: | ---: | --- | ---: | ---: | ---: |
| 8 | 75 | 1/3, 2/6, 2/8 | 6 | 23 | 12,749,130,240 / 14,373,879,808 |
| 9 | 84 | 2/4, 2/6, 3/9 | 7 | 26 | 12,749,145,600 / 14,373,879,808 |

Gate, attention and expert dispatch counts each matched the proposal totals of 17 and 19. Ordered routes and all greedy IDs agreed. On nine rows the emitted continuation was **1049 1046 1049 1046 1049 1046 1049**. At depth three, two rejected windows produced corrections 1046 and 1049. The final window accepted 1046, 1049 and 1046 with bonus 1049. The third slot was eligible once. Depth two ended with one target-only token.

For each history all six rejection fallbacks rebuilt the clean cache exactly. Hidden and KV errors were zero, including provisional pairs and the final committed cache at all depths. Both histories had peak absolute logit error 1.04905e-5, logit relative L2 2.01613e-7, selected log probability error 3.01663e-4 and target score error against the trace 5.02863e-7 (rounded up).

Report SHA256 for eight positions `77369b0efa2d5ca1ff5aa1c7be5a7976ffc136287f0784f4244130b7ea4de8e1` and nine positions `ec1263883c449e42486fab40cab7e0699923b94157bf2a323d6134f173a99892`.

Keep the original eight-position control and target-only fallback. The ninth target state still has the cross-host discrepancy above. Preserve failures 13311 and 13312 and require a consistent nine-position CPU target reference before retrying aligned live verification. Serving remains disabled. No throughput or live capacity claim.
