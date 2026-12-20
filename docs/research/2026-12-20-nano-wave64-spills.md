# M2.9 · Scalar spills in wave64 decode · 20 December 2026

**Offline finding.** A change to integer key addressing eliminated the 60 reported scalar spills for single-token GDP on the pinned gfx90a compiler. Keep the [original M2.9 experiment](2026-12-20-nano-wave64-decode.md) and its screening kit at `6f7a1f3`. The candidate was tested separately. There is no device timing.

## Why the compiler spills

For each head, 64 lanes each hold 128 FP32 memory words. Every lane uses the same normalized key. The [shared kernel](../../src/vllm_cdna2/models/mistral5_nano/prefill.py) loads each key coordinate for the ordered dot and again for the update after the error becomes available. The compiler reuses scalar loads across those two operations. That keeps too many coordinates live together.

The baseline assembly saves 12 scalar words outside the update loop and 48 inside it, in lanes of `v192`. The 48 come from the three 16-word loads at byte offsets 0x100, 0x140 and 0x180. Across three iterations, each wave executes 12 + 3 × 48 = 156 lane writes and as many reads. This explains how 60 scalar spill slots coexist with zero scratch.

## Candidate

Add a default-false compile-time parameter to the same kernel. Only the one-token caller sets it. Keep the dot unchanged. In the update, widen the row index to 64 bits before multiplying by 128 for columns 0–79. Use the original index for columns 80–127. The largest one-token element offset is 71 × 128 + 127 = 9,215. Both integer calculations address the same immutable normalized FP32 values. All floating-point expressions, their order and the cache commit stay unchanged.

Triton 3.8.0 emits five additional 16-word scalar loads per update and retains the remaining 48 coordinates. This depends on the compiler's optimization decisions. Recheck the generated code after compiler or kernel changes. Other split points could perform better.

| Offline measure | Original | Candidate |
|---|---:|---:|
| SGPRs / VGPRs | 100 / 193 | 98 / 192 |
| SGPR / VGPR spills | 60 / 0 | 0 / 0 |
| Private scratch / LDS, bytes | 0 / 0 | 0 / 0 |
| Compiler occupancy estimate | 2 | 2 |
| Code length, bytes | 5,020 | 4,100 |
| Lane transfers per wave | 312 | 0 |
| Scalar loads per wave | 40 | 55 |
| Wait instructions per wave | 48 | 54 |

Counts expand the three-iteration loop once per update. The 15 extra loads request 960 bytes per head, or 22.5 KiB per layer across 24 waves. Cache behavior and wait latency are unknown. Both variants still launch only 24 waves. Fewer lane transfers do not establish a speedup.

## Checks and alternatives

The disconnected pinned container used two CPUs, a HIP gfx90a wave64 target, one warp, one stage and disabled implicit FP fusion. Both unspecified and 16-byte pointer alignment produced the candidate counts above. A register trace confirmed both 128-column FMA chains read columns in order and all 128 separate multiply/add updates used the corresponding state registers.

With the new parameter disabled, both the constant-one decode and dynamic-length prefill controls reproduced their original instruction streams. The [five-step interpreter fixture](../../tests/helpers/nano_wave64.py) passed with the candidate enabled. It compared all FP32 state words and BF16 readouts to ordered execution, including two slots, resets and snapshot fallback. The separate nearest-even check on the FP32 readout passed. Exact-product fixtures and the interpreter's truncating BF16 conversion limit extrapolation to general inputs.

The local patch is `runs/spills/m29-reload.patch`. It includes an offline compiler check for both scalar and vector spills. It applies to `6f7a1f3` and was evaluated in an isolated overlay. No change to the published branch or the frozen kit is needed to reproduce the original screen.

Two stages, a two-wave preference, reversing independent updates, volatile loads and a cache hint each left 60 scalar spills. Using a separate pointer or runtime stride for the final 64 coordinates gave 16. A dynamic token count removed scalar spills but used 270 vector registers including 14 accumulator registers. The selected change needs no extra pointer, data copy or second kernel.

Before adoption, repeat device parity and compare both launch orders against the original single-token kernel under separate approval. Inspect load latency and occupancy. Retain the original if either order regresses, the arithmetic differs or code generation changes unexpectedly.
