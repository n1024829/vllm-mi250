# Mistral Large 4 component tests on CDNA2

**AMD Quark MXFP4 is the default for Mistral Large 4.** Select `--format nvfp4` to compare with Mistral’s original ModelOpt checkpoint. Both use the [shared CDNA2 projection](PACKED-EXPERTS.md). These are desktop component tests. The plugin, serving defaults and Mini device queue are unchanged. There is no Mistral GPU timing or full-model accuracy result.

## Checkpoints and scope

| | [AMD Quark MXFP4](https://huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4/tree/e38443c119ce7dbbd98c7d5a5857fc5f283a59c2) | [Mistral ModelOpt NVFP4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/tree/b8897f6fc5e86fadd6ebd0bddf08fe99591790db) |
|---|---:|---:|
| All shard files, including headers | 538.19 GiB | 568.15 GiB |
| Routed expert tensors | 509.20 GiB | 539.16 GiB |
| One routed layer | 7.17 GiB | 7.59 GiB |
| Scale per output row | E8M0 per 32 | E4M3FN per 16 plus FP32 global weight and input scales |
| Activation quantisation | Dynamic MXFP4 | Calibrated NVFP4 |
| [AMD sample lock](cdna2/data/ml4-mxfp4.lock.json) and [Mistral sample lock](cdna2/data/ml4.lock.json) | 24 ranges, 1,253,376 bytes | 26 ranges, 1,333,248 bytes |

The files differ by **29.96 GiB**. An ideal 16-die split saves 1.87 GiB per die. Even the smaller checkpoint exceeds eight 64 GiB dies before runtime allocations. AMD’s [published results](https://huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4#evaluation) compare with the base model on newer hardware. Neither the size reduction nor those results establish a CDNA2 speed or quality advantage.

On 16 December 2026 the 54 AMD shard headers (6,201,528 bytes) reconciled with 56,563 index entries and file sizes. All 27,264 routed matrices have U8 weights [6144, 3072] and U8 scales [6144, 192]. The [pinned configuration](https://huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4/blob/e38443c119ce7dbbd98c7d5a5857fc5f283a59c2/params.json) specifies group size 32, E8M0, even scale calculation and half-even rounding. Both samples cover the first 32 complete rows of W1, W3 and W2 for experts 0 and 127 in layers 1 and 71. The locks verify repeat reads of those ranges only. No whole shard was downloaded or authenticated.

## What the implementations share

Both [adapters](cdna2/ml4.py) concatenate gate and up, apply SiLU times up, prepare activations again before W2, multiply FP32 W2 sums by the route probabilities, store BF16 slots and sum locally in FP32 before returning BF16. The benchmark generates top-four softmax routes among 128 experts. The caller owns shared experts and collectives.

- [Quark](cdna2/quark.py) uses Ergo’s low-nibble-first E2M1 decoder, E8M0 scale handling and 64-bit expert addressing. The [activation kernel](cdna2/quark_ops.py) selects a power-of-two scale independently for every 32 values. A block peak of 7 changes the scale from 1 to 2. Round scaled values to nearest E2M1 with ties to even, then rescale into BF16. The implementation follows the [Quark 0.14](https://pypi.org/project/amd-quark/0.14/) HIP rounding rules. Ergo continues to consume unquantised BF16 inputs. Quark supports direct and lookup schedules.
- [ModelOpt](cdna2/modelopt.py) keeps the checkpoint input calibration and folds the global weight scale into the block scale before rounding weights to BF16. Its packed FP16 schedule remains available alongside direct and lookup. The [separate audit](cdna2/data/ml4-calibration.lock.json) checked all 54,528 positive finite scalars across 9,088 experts. Gate/up factors matched and each projection had common input calibration across experts. See the [original review](MISTRAL-LARGE-4-REVIEW.md) for layout, numerical controls and attention constraints.

Construct each bank once with contiguous immutable buffers before capture. Use the matching adapter’s `prepare` and `project`. Only set `prepared=True` for inputs already prepared for that projection. Supply unique live slots, one expert ID per 16 sorted slots and the padded length. The branch excludes attention, KV, block FP8 layers, shared experts, DSpark and vision. The sparse attention and multi-die serving questions remain open.

## Desktop verification

Each checkpoint is compared with its own numerical reference. Different quantisations can legitimately produce different outputs.

| Check | Quark MXFP4 | ModelOpt NVFP4 |
|---|---:|---:|
| Sampled rows / BF16 output words including inactive slots | 384 / 6,144 | 384 / 6,144 |
| Activation values checked against independent tables | 983,040 | 983,040 |
| Synthetic full-width and sliced output words | 202,752 | 202,752 |
| Isolated nibble results in the CPU probe | 128,512 | 65,024 |
| Sampled dense weight operands / live results per Triton schedule | 2,359,296 / 1,536 | 2,359,296 / 1,536 |
| Offline gfx90a projection builds | 25 | 32 |

All listed checks passed. The CPU probe uses four compacted logical experts for the full-width synthetic cases. W13 and W2 have output × input dimensions 12,288 × 6,144 and 6,144 × 6,144. One intermediate slice of 16 uses 768 × 6,144 and 6,144 × 384. No communication is simulated.

The MXFP4 CPU dot check pairs all packed bytes with scale bytes 2 through 252 to keep nonzero operands normal and finite. The Triton interpreter also checks every byte against all 256 scale bytes before the dot, including subnormals, overflow and reserved NaN encodings. The interpreter emulates BF16 nearest-even conversion and an ordered FP32 sum. Both formats test skew, stale tiles, remote slots, tails and expert 127 above 4 GiB. The offline projection builds emitted matrix instructions with no spills or scratch operations. The dynamic MXFP4 activation kernel also compiled without spills or scratch. The 46 shared Inkling and Ergo builds and their replay passed.

## Reproduce on CPU

Use separate sample directories and fresh report paths. Only the fetch commands enable network reads. Skip them for staged samples. Run the probes and the `draft_cpu` tests with CPU PyTorch.

```bash
mx=staging/ml4-mxfp4-e38443c
nv=staging/ml4-rows-b8897f6
python -B -m cdna2.ml4 "$mx" --fetch-cap-bytes 1253376
python -B -m cdna2.ml4 "$nv" --format nvfp4 --fetch-cap-bytes 1333248
python -B -m cdna2.ml4_probe runs/ml4/mx.json --samples "$mx"
python -B -m cdna2.ml4_probe runs/ml4/nv.json --samples "$nv" --format nvfp4
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_ml4.py
python -B -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_ml4_quark.py tests/tiers/draft_cpu/test_modelopt.py
```

For the optional NVFP4 scalar audit, omit the fetch flag when the additional ranges are staged.

```bash
python -B -m cdna2.ml4 "$nv" --format nvfp4 \
  --extra-calibration staging/ml4-calibration-b8897f6 --fetch-extra-cap-bytes 211968
```

Run the offline checks in Linux or WSL with cached packages. Stage the pinned vLLM 0.35.0 sources under `staging/vllm-0.35.0/vllm`. Both checkers verify upstream source hashes before extracting kernels. The [Quark checker](scripts/quark_check.py) compares sampled projections against independent NumPy tables and vLLM’s routed dequantiser and BF16 multiply. It needs no Quark installation. The [ModelOpt checker](scripts/modelopt_check.py) retains its calibrated vLLM emulation control.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/runs/ml4/cache"
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
TRITON_INTERPRET=0 "${py[@]}" scripts/quark_check.py compile runs/ml4/mx-build.json
TRITON_INTERPRET=1 "${py[@]}" scripts/quark_check.py interpret runs/ml4/mx-replay.json --samples "$mx"
TRITON_INTERPRET=0 "${py[@]}" scripts/modelopt_check.py compile runs/ml4/nv-build.json
TRITON_INTERPRET=1 "${py[@]}" scripts/modelopt_check.py interpret runs/ml4/nv-replay.json --samples "$nv"
```

## Deferred single-device comparison

The [current queue](TASKS.md) excludes Mistral. The following commands only build a source archive and print plans. The archive includes both probes, locks and notices. Keep the private row samples separate.

```bash
python -B scripts/ml4_bundle.py runs/ml4-mi210.tar.gz
bash scripts/ml4-mi210.sh "$mx" runs/ml4-mx-check
bash scripts/ml4-mi210.sh "$nv" runs/ml4-nv-check --format nvfp4
```

For a separately authorised MI210 run, verify the archive with `sha256sum -c ml4-mi210.tar.gz.sha256`, extract it and work from `ml4-mi210`. Set the sample paths, expose one die via `ROCR_VISIBLE_DEVICES` and pre-stage the [stock image](cdna2/data/runtime.lock.json). The launcher disables pulls and networking. Add `--execute` to check correctness and use fresh result directories with `--benchmark --execute` for timed checks.

Compare the same schedule, shape, token count and routing pattern across reports. MXFP4 uses the pinned vLLM routed weight dequantiser followed by BF16 MoE as its device control. The control and candidates share the independently checked Quark activation kernel. NVFP4 keeps the pinned fused ModelOpt emulation control. Compare absolute timings across formats since the controls do different work.

A complete timed report needs `status=passed`, `device_execution=true` and eight cases on one gfx90a device. Each case checks eager outputs and graph replays, including changed routes in the combined branch. It records 12 rotating event samples for prepared W13, prepared W2 and the combined branch. Synthetic cases use 1, 4, 16 and 512 tokens with concentrated routing at 16. The combined timing includes top-four selection, softmax, alignment, both activation preparations, SiLU and reduction. It excludes router-logit generation and serving overhead.
