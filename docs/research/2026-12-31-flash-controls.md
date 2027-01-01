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
