# Mistral Large 4 MXFP4 component tests on CDNA2

Desktop work uses [AMD Quark MXFP4](https://huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4/tree/e38443c119ce7dbbd98c7d5a5857fc5f283a59c2). The [device queue](TASKS.md) excludes Mistral. There are no GPU timings or full-model accuracy results. Serving defaults are unchanged.

The [archived comparison](https://github.com/n1024829/vllm-mi250/blob/76c187242374e94c7695825ee9843ffd0806d67c/MISTRAL-LARGE-4.md) preserves the retired Mistral NVFP4 adapter, calibration audit, comparison tools and review. Use `git show 76c1872:MISTRAL-LARGE-4.md` to inspect the previous workflow. The [shared Inkling NVFP4 path](PACKED-EXPERTS.md) remains active.

## Checkpoint and scope

All 54 shard files total **538.19 GiB** including headers. The routed experts take 509.20 GiB, or 7.17 GiB per routed layer. Eight 64 GiB dies cannot hold this checkpoint. An ideal 16-way split requires 33.64 GiB per die before replication, workspaces and KV cache. Sparse attention on CDNA2 and multi-die serving remain open questions.

On 16 December 2026 the 54 AMD shard headers (6,201,528 bytes) reconciled with 56,563 index entries and file sizes. All 27,264 routed matrices have U8 weights [6144, 3072] and U8 scales [6144, 192]. The [pinned configuration](https://huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4/blob/e38443c119ce7dbbd98c7d5a5857fc5f283a59c2/params.json) specifies group size 32, E8M0, even scale calculation and half-even rounding. The samples cover the first 32 complete rows of W1, W3 and W2 for experts 0 and 127 in layers 1 and 71. The lock verifies repeat reads of those ranges only. No whole shard was downloaded or authenticated.

The [sample lock](cdna2/data/ml4-mxfp4.lock.json) covers 24 ranges totalling 1,253,376 bytes. The [Quark adapter](cdna2/quark.py) concatenates gate and up, applies SiLU times up, prepares activations again before W2, multiplies FP32 W2 sums by the route probabilities and stores BF16 slots. It sums local slots in FP32 before returning BF16. Shared experts, collectives, attention, vision and DSpark are outside this component.

For each 32-value group, the [activation kernel](cdna2/quark_ops.py) chooses a power-of-two scale. A peak of 7 changes the scale from 1 to 2. Round the scaled values to nearest E2M1 with ties to even, then rescale into BF16. This follows the [Quark 0.14](https://pypi.org/project/amd-quark/0.14/) HIP rounding rules. Ergo continues to use unquantised BF16 inputs.

## Desktop optimisations

Construct each bank once with immutable contiguous buffers before capture. The default `quark.routed` uses `variant="lookup"`, aligned route slots and separate activation operations. Pass `prepared=True` to `quark.project` only for the matching bank's `prepare` or `prepare_down` result.

| Experiment | How it works | What still needs hardware validation |
|---|---|---|
| `variant="packed"` | Decode two nibbles through FP16, restore E2M1 before applying E8M0 in FP32, then extract exact BF16 words. The K tile is 128. Unaligned pointers and incomplete tiles use direct arithmetic. | Check FP16 subnormals, especially ±0.5, and the device's reduction order. |
| `fuse=True` | Combine SiLU, multiplication and W2 activation quantisation. Keep the intermediate BF16 conversion in registers before choosing the scale. | Compare device exp and rounding with the pinned SiLU kernel. This removes one launch and the logical write and read of 96 KiB per unsplit top-four token, or 6 KiB at 1/16 width. |
| Flat four-element int32 routing tensor | One token can pass four local expert IDs directly in slot order. Each program handles one route for its output tile. Remote IDs leave zero slots. This skips sorting and padding the route list and keeps the same 16-row matrix instruction tile. | Measure the saved alignment work against utilisation and register cost. Larger batches keep the grouped layout. |

For aligned full-width and sliced W13 and W2, the offline checker normalises each loop to 128 input columns. Every row below performs eight BF16 matrix instructions per wave for the same 16 × 32 output tile. Memory stalls, occupancy and overlap determine wall time.

| Schedule | Vector instructions per 128 columns | Vector registers per lane | Shared memory per workgroup |
|---|---:|---:|---:|
| Grouped lookup | 554 | 60 | 2 KiB |
| Grouped packed | 208 | 74 | 4 KiB |
| Single-token packed | 202 | 76 | 4 KiB |

## Desktop verification

| Check | Result |
|---|---:|
| Sampled rows / output words including inactive slots | 384 / 6,144 |
| Activation values checked against independent tables | 983,040 |
| Full-width and sliced synthetic output words | 202,752 |
| Isolated nibble results through the CPU dot | 128,512 |
| All packed bytes × all scale bytes, per decoder | 131,072 BF16 words |
| Sampled grouped operands / live outputs per schedule | 2,359,296 / 1,536 |
| Fused SiLU and quantisation at widths 96, 384 and 6,144 | 52,992 BF16 words |
| Offline gfx90a builds | 32 grouped, 28 compact, 4 activation |

The CPU probe uses four compacted logical experts. The W13 and W2 output × input shapes are 12,288 × 6,144 and 6,144 × 6,144. A 1/16 intermediate slice uses 768 × 6,144 and 6,144 × 384. No communication is simulated.

The CPU dot check limits E8M0 to codes 2 through 252 for finite normal nonzero operands. The interpreter checks all 256 codes before the dot, including subnormals, overflow and reserved NaN positions. Bank construction rejects code 255. The interpreter emulates BF16 nearest-even conversion and an ordered FP32 sum. Tests exercise skew, remote and stale slots, tails, compact routes, expert 127 above 4 GiB and a SiLU product just below 7 that rounds to 7 before quantisation. Sample checks use independent NumPy tables and the pinned vLLM routed dequantiser plus BF16 multiply. All builds passed the spill and scratch checks. The 46 shared Inkling and Ergo builds retained their executable hashes.

## Reproduce on CPU

Use fresh result files. The first command after setting the paths enables bounded network reads. Omit it for staged samples. Use CPU PyTorch for the probe and draft tests.

```bash
mx=staging/ml4-mxfp4-e38443c
r=runs/ml4
python -B -m cdna2.ml4 "$mx" --fetch-cap-bytes 1253376
python -B -m cdna2.ml4_probe "$r/probe.json" --samples "$mx"
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_ml4.py tests/tiers/cpu/test_packed.py
python -B -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_ml4_quark.py
```

Use Linux or WSL with cached packages and staged vLLM 0.35.0 sources under `staging/vllm-0.35.0/vllm`. The [offline checker](scripts/quark_check.py) verifies the upstream hashes before extracting the control kernels.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/$r/cache"
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
TRITON_INTERPRET=0 "${py[@]}" scripts/quark_check.py compile "$r/mx-build.json"
TRITON_INTERPRET=1 "${py[@]}" scripts/quark_check.py interpret "$r/mx-replay.json" --samples "$mx"
```

## Deferred single-device comparison

The following commands build a source archive and print a plan. Keep the private row samples separate.

```bash
python -B scripts/ml4_bundle.py runs/ml4-mi210.tar.gz
bash scripts/ml4-mi210.sh "$mx" runs/ml4-mx-check
```

For a separately authorised MI210 run, verify the archive with `sha256sum -c ml4-mi210.tar.gz.sha256`, extract it and work from `ml4-mi210`. Set the sample paths, expose one die via `ROCR_VISIBLE_DEVICES` and pre-stage the [stock image](cdna2/data/runtime.lock.json). The launcher disables pulls and networking. Add `--execute` to check correctness and use fresh result directories with `--benchmark --execute` for timed checks.

The control uses pinned vLLM routed weight dequantisation followed by BF16 MoE. A complete timed report needs `status=passed`, `device_execution=true` and eight synthetic cases on one gfx90a die. Use 1, 4, 16 and 512 tokens for each of two splits, with concentrated routing at 16. Each case checks eager results, graph replay and changed routes. It records 12 rotating event samples for prepared W13, prepared W2 and the combined branch. The combined timing includes top-four selection, softmax, route preparation, both activation preparations, SiLU and reduction. Compare `packed_fused` with `packed`, and for one token compare `packed_one` with `packed_fused`. Router-logit generation and serving overhead are excluded.
