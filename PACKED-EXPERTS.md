# Shared CDNA2 expert projections

15 December 2026 · [Initial review](SMALL-ERGO-REVIEW.md) · [API](cdna2/packed.py) · [Triton kernel](cdna2/packed_ops.py) · [CPU reference](cdna2/packed_cpu.py)

**Ready for a single-device correctness check.** The new backend is opt-in. The installed vLLM profiles, checkpoint locks and serving defaults are unchanged. All results here came from the desktop CPU. There are no device timings for this kernel yet.

The [16 December follow-up](EXPERT-FEEDBACK.md) checks the Mini scale range, signed zeros, column order, larger prefill tiles and the cost of changing Ergo activation precision.

## What can be reused

The grouped multiply reads a contiguous local expert bank, decodes only the current tile, accumulates in FP32 and writes BF16 outputs in original route-slot order. It widens indices before multiplying by expert strides. Model code still owns routing decisions, nonlinearities, gain placement, shared branches and collectives.

| Adapter | Weight values | Block scale | Activation and output rules |
|---|---|---|---|
| Inkling Mini and Small NVFP4 | E2M1, low nibble first | E4M3FN per 16 | Four-or-six rounding into FP16. Apply the row maximum, expert maximum and denominator after the dot. |
| Inkling Mini and Small MXFP8 | E4M3FN | E8M0 per 32 | Round activations to the Inkling MX recipe, then use BF16 operands. |
| Native Ergo MXFP4 | E2M1, low nibble first | E8M0 per 32 | Use BF16 inputs directly. Squared ReLU and the separate RMS merges stay with Ergo. |
| Mistral Large 4 Quark MXFP4 | E2M1, low nibble first | E8M0 per 32 | Round each activation group to MXFP4 before both projections. Multiply W2 by the route gain before BF16 storage. |
| Mistral Large 4 ModelOpt NVFP4 | E2M1, low nibble first | E4M3FN per 16 plus a global weight scale | Use the calibrated input scale. Apply the weight scale before the BF16 dot and route gain before BF16 storage. |

Use `Projection(fmt, experts, n, k, repeat)` and `project` for already prepared Inkling or Ergo activations. Pass `inkling_project` the same arguments as the stock projection, optionally supplying `prepared` row maxima for pre-quantised W2. The GPU adapter imports the installed Inkling quantiser. `ergo_project` handles only the routed up or down projection. [Mistral tests and results](MISTRAL-LARGE-4.md) use `cdna2.quark.project` by default and `cdna2.modelopt.project` for comparison. The results below cover Inkling and Ergo.

- Weights have shape `[E, N, K / pack]`. Scales have shape `[E, N, K / group]`. Require complete groups and contiguous buffers. Both raw bytes and native E4M3FN views are accepted where appropriate.
- The routing tuple holds int32 sorted slots, one local expert ID per 16 slots, and the padded length. The source row is `slot // repeat`. Use repeat eight for the tested up projections and one for down. Remote slots stay zero. The CPU reference checks duplicate writes. Device dispatch trusts the aligner to produce unique live slots and never reads routing values back to the host.
- The default experimental variant is `lookup`. The arithmetic `direct` path handles incomplete tiles and unaligned pointers. The separate `packed` NVFP4 experiment relies on FP16 subnormal behaviour. CPU tensor calls select the PyTorch reference. The Triton interpreter and offline compiler test the actual variants separately.

## Desktop evidence

| Test | Result and scope |
|---|---|
| Regression suites | 1,071 CPU tests plus three subtests and 166 PyTorch CPU tests passed. A first full run failed the Mini handoff file inventory check during concurrent edits. A clean rerun passed. The two new modules contribute 100 tests. |
| Full-width sparse rehearsal | Ten up/down projections, eight sampled experts per bank and two tokens with reversed routing. All 638,976 outputs matched the independent analytic reference. This uses the full input and output widths with compacted banks. |
| Tiny Inkling | Both formats across 12 layers. Pair, reversed pair and solo matched all 4,001,160 logits. Cached checks for 4, 6 and 8 users had zero changed logits. Splitting 96 experts into eight logical shards and reassembling disjoint slots matched another 1,600,464 logits across 192 local calls. This leaves collective rounding untested. |
| Tiny Ergo | All seven saved projection cases matched. With the existing corrected shared branch and RMS merge, all six sequences matched routed outputs, activations, MLP results and 5,767,168 selected logits. Held-out lengths were 1, 17, 257 and 513. |
| Triton operand checks | Every packed byte paired with every scale byte for seven format and variant combinations. 786,432 decoded words checked, comparing non-NaNs bitwise and NaNs by position. |
| Triton dense inputs | 21 synthetic cases including tails, misalignment, empty routes and stale allocation. Six authenticated Small and Ergo samples exercised the complete expert-zero rows, including the real NVFP4 outer factors. Twelve Mini cases used first, middle and last output tiles, eight expert IDs, and 1, 8 and 16 tokens. The Mini checkpoint was hashed before sampling. |
| Large addresses | Both MXFP4 paths read expert 255 at byte offsets up to 4,278,255,615 in a 4 GiB virtual bank. The test touches one tile and checks untouched output sentinels. |
| Loader comparisons | 22 shared variants across ten tensors, including archived MXFP8 layouts. 909,312 distinct decoded values across 240 complete rows. The one-hot comparison neutralises NVFP4 outer scales. The dense test above checks those factors separately. |
| Offline gfx90a compilation | 46 aligned and unaligned cases with matrix instructions, 64-bit indexing, wave64, zero register spills and zero scratch operations. The compiled code hashes matched across all 46 cases before and after the concurrent ModelOpt change. |
| Stock and Mini parity | Both staged offline and passed compatibility checks against the 3,745 pinned vLLM files and 82 imports. |

Two findings changed the implementation. A generic CPU FP32 matrix multiply changed one Tiny Ergo up value and 28 down values. The CPU oracle now follows eager BF16 matrix-vector evaluation. The Triton interpreter uses a defined increasing-K FP32 sum. Real matrix instruction reduction order remains a device question. Five unaligned MXFP8 builds spilled scalar registers at K tile 64. Reducing that fallback tile to 32 eliminated the spills. The compile check now reports and fails on spills or scratch use.

## Repeat offline

Use fresh report paths from the repository root. The local Windows PyTorch environment has the pinned tiny models' dependencies. The model check also reads the existing verified reference under `runs/tiny-ergo/verified`.

```powershell
$env:PYTHONPATH = "$PWD"
$env:HF_HUB_OFFLINE = "1"
$python = "staging/dflash-cpu/Scripts/python.exe"
.\.venv\Scripts\python.exe -B -m pytest --tier cpu -q
& $python -B -m pytest --tier draft_cpu -q
& $python -B -m cdna2.packed_probe runs/packed-repeat/probe.json
& $python -B scripts/packed_models.py runs/packed-repeat/models.json
```

In Ubuntu with the cached Triton environment, omit `--mini` or `--samples` to skip unavailable checkpoints. The last command uses the five-source archive and the optional Mini verifier. For the active samples alone, use `staging/official-prefixes` and omit `--historical --verifier`.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=runs/packed-repeat
export TRITON_CACHE_DIR="$PWD/$r/triton"
py=(uv run --offline --no-project --with triton==3.9.0 --with numpy python -B)
TRITON_INTERPRET=0 "${py[@]}" scripts/packed_check.py compile "$r/compile.json"
TRITON_INTERPRET=1 "${py[@]}" scripts/packed_check.py interpret "$r/interpret.json" \
    --samples staging/official-prefixes --mini staging/mini-fcd43a4
TRITON_INTERPRET=1 "${py[@]}" scripts/expert_loader_replay.py \
    staging/official-prefixes-53ce4efc "$r/rows.json" --historical --verifier --shared
```

The local reports under `runs/packed-1215/` are `cpu2.log`, `draft-final.log`, `probe-joint.json`, `models-final.json`, `samples-joint.json`, `interpret-joint.json` and `compile-joint.json`. The initial rounding and spill results are in `models-v1.json` and `gfx90a.json`. These files stay outside Git.

## First MI210 check

Use a checkout containing these files, the verified stock plugin site and the existing pinned ROCm image. The [probe](cdna2/packed_probe.py) needs no full model weights. On gfx90a it adds the existing Inkling and Ergo control kernels and exercises the actual shared variants. It records the first differing slot and column if a numerical check fails.

```bash
CDNA2_RESULTS=runs/packed-mi210 bash scripts/rocm-python.sh \
    -m cdna2.packed_probe /results/sparse.json --device gfx90a
```

After the sparse check, compare dense real rows, subnormals, row maxima and BF16 results with stock on the device before timing. Test Small W13 and W2 separately at decode, verification and prefill sizes. Keep Ergo at component level until its corrected shared projection and RMS merge pass on device. A live Small TP8 run still needs all eight ranks, the complete checkpoint and a real collective.
