# Mistral Large 4 component tests on CDNA2

**Ready for a single MI210 correctness run.** The [ModelOpt adapter](cdna2/modelopt.py) runs calibrated W4A4 routed experts through the [shared projection](cdna2/packed.py). The CPU checks and offline gfx90a build passed. No hardware timing, full-model accuracy or serving result is available. The plugin and default queue keep their existing behaviour.

## Reuse across model families

The [kernel](cdna2/packed_ops.py) reuses Mini's packed loads, low-nibble-first E2M1 decoding, E4M3 conversion, 64-bit expert offsets, alignment checks and slot-order writes. Three schedules are available. Direct arithmetic uses K tiles of 64. Lookup uses Mini's nibble table and exponent adjustment. Packed expands each byte into two FP16 lanes and depends on FP16 subnormal handling. Lookup and packed use K tiles of 128. Incomplete tiles or unaligned buffers fall back to direct.

Use the adapter for another checkpoint only after verifying these properties.

- A `Bank` takes contiguous U8 weights `[E,N,K/2]`, E4M3FN scales `[E,N,K/16]` as bytes or native FP8, FP32 `weight_scale_2` per expert and FP32 `input_scale` from the checkpoint. Keep these buffers immutable. Build once before graph capture. Reject nonfinite, negative or invalid scales, mismatched gate/up factors and varying input calibration within a bank.
- `Bank.gate_up(gate, up)` combines separate W1 and W3 in contiguous gate then up order. A fused bank may supply matching pairs of global scales. For each weight, form `BF16(E2M1 × (E4M3 × weight_scale_2))` before the dot. Inkling keeps its own activation recipe and post-dot scaling.
- `prepare` applies calibrated activation quantisation and dequantisation in blocks of 16 using the inverse input scale. On ROCm it calls the pinned vLLM emulation function. `project` accepts BF16 activation rows or the output of `prepare` with `prepared=True`. The route consists of sorted int32 slots, expert IDs per 16 slots and the padded count. Use a trusted aligner and unique live slots.
- `routed` computes W13, SiLU times up, W2, FP32 route gains before BF16 slot storage, then a local FP32 sum rounded to BF16. The caller supplies routing and owns shared experts, collectives and any model-specific merge. The test excludes attention, KV, DSpark and the separate block FP8 layers. Mistral supplies no MXFP8 fixture. See the [architecture review](MISTRAL-LARGE-4-REVIEW.md).

## Desktop evidence

The [pinned checkpoint](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/tree/b8897f6fc5e86fadd6ebd0bddf08fe99591790db) contributed 26 ranges totalling **1,333,248 bytes**. The [sample lock](cdna2/data/ml4.lock.json) records the revision, source shard sizes, offsets, lengths and SHA-256 hashes from the first capture. These hashes verify repeat reads. They do not authenticate whole shards.

**All 9,088 routed experts passed the scale compatibility checks.** The [optional calibration audit](cdna2/data/ml4-calibration.lock.json) checked the remaining 69 layers with 211,968 additional bytes. Across all 71 layers, the 54,528 FP32 scalars were finite and positive. Gate and up factors matched within each expert. Each projection had a common input calibration across its 128 experts. The row tests cover layers 1 and 71 only. They use the first 32 complete rows of W1, W3 and W2 with all block scales from experts 0 and 127 in both layers.

| Check | Result |
|---|---|
| PyTorch CPU | 384 sampled rows, 6,144 output words including inactive slots and 983,040 activation words matched independent references. All 65,024 nibble results matched for 256 packed bytes × 127 permitted scale bytes. |
| Synthetic full width | 202,752 BF16 outputs matched on four logical experts packed into four local slots per projection. The geometry table gives full widths. |
| Triton CPU interpreter | Direct, lookup, packed and the pinned stock kernel matched the same reference on real rows with synthetic dense activations. Each shared variant checked 2,359,296 BF16 weight operands and 1,536 live results across the four sampled projections. Additional cases cover all byte pairs, skew, empty and stale tiles, remote experts, tails and expert 127 beyond 4 GiB in a sparse virtual bank. |
| Offline gfx90a | 32 shared projection builds emitted matrix instructions with zero register spills and zero scratch operations. Seven stock control builds and four activation widths also compiled. The 46 existing shared Inkling and Ergo projection builds and their offline replays passed. |

Triton 3.9's host interpreter mishandled E4M3 rounding at values including 126 and 168. The replay emulates E4M3 and BF16 nearest-even rounding and uses an ordered FP32 sum. Separate tables check the conversion. The MI210 probe uses the actual device conversion and matrix instructions. It compares BF16 words, including zero signs, and rejects nonfinite outputs.

| Single-rank geometry | W13 output × input | W2 output × input |
|---|---|---|
| Full | 12,288 × 6,144 | 6,144 × 6,144 |
| One intermediate slice of 16 | 768 × 6,144 | 6,144 × 384 |

The full synthetic 128-expert layer takes about 7.59 GiB for weights and scales. A slice exercises local dimensions only. There is no multi-rank communication.

## Reproduce on CPU from the checkout

The first command explicitly enables bounded reads. Skip it when the sample is already staged. Further commands work offline. Use fresh report paths. Use a CPU PyTorch environment for the probe and the `draft_cpu` tier.

```bash
rows=staging/ml4-rows-b8897f6
python -B -m cdna2.ml4 "$rows" --fetch-cap-bytes 1333248
python -B -m cdna2.ml4 "$rows"
python -B -m cdna2.ml4_probe runs/ml4/cpu.json --samples "$rows"
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_ml4.py
python -B -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_modelopt.py
```

To reproduce the optional all-layer scalar audit, use the existing row sample and a separate directory. Omit the fetch option for offline verification. The MI210 probe requires only the row sample.

```bash
python -B -m cdna2.ml4 staging/ml4-rows-b8897f6 \
  --extra-calibration staging/ml4-calibration-b8897f6 --fetch-extra-cap-bytes 211968
```

For Linux or WSL, stage the pinned vLLM 0.35.0 sources in `staging/vllm-0.35.0/vllm`. The [offline checker](scripts/modelopt_check.py) verifies the three upstream source files before extracting the Triton functions. The following commands assume the packages are cached in uv.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/runs/ml4/cache"
check=(uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/modelopt_check.py)
TRITON_INTERPRET=0 "${check[@]}" compile runs/ml4/compile.json
TRITON_INTERPRET=1 "${check[@]}" interpret runs/ml4/interpret.json --samples staging/ml4-rows-b8897f6
```

## Run on one MI210

Use the checkout or build a source-only transfer with `python -B scripts/ml4_bundle.py runs/ml4-mi210.tar.gz`. Transfer the archive and its `.sha256` file together. On the target run `sha256sum -c ml4-mi210.tar.gz.sha256` and `tar -xzf ml4-mi210.tar.gz`, then change to `ml4-mi210`. The bundle contains the runtime probe, locks, launcher and notices. The desktop checks require the full checkout. Copy the private row directory separately or use the bounded fetch command. Pre-stage the [stock image](cdna2/data/runtime.lock.json) by digest. The launcher disables network access and image pulls, mounts inputs read-only and needs a fresh result directory.

```bash
export ROCR_VISIBLE_DEVICES=0
rows=staging/ml4-rows-b8897f6
bash scripts/ml4-mi210.sh "$rows" runs/ml4-check
bash scripts/ml4-mi210.sh "$rows" runs/ml4-check --execute
bash scripts/ml4-mi210.sh "$rows" runs/ml4-timed --benchmark --execute
```

The first command verifies samples and prints the Docker invocation. The second compares stock and all three schedules on every byte pair, sampled rows and all four geometries with full 128-expert storage. The timed run repeats correctness, then uses synthetic 128-way logits and dense banks for 1, 4, 16 and 512 tokens. The 16-token case concentrates traffic on three experts. Each case compares eager results and graph replays, including changed routes for the combined branch.

Inspect `report.json`. Require `status` equal to `passed`, `device_execution` true, one gfx90a device and eight complete cases for a timed run. Each case reports 12 rotating GPU-event samples and medians for prepared W13, prepared W2 and the combined branch including top-four selection, softmax, alignment, activation preparation, SiLU and reduction. The comparator is the pinned vLLM emulation kernel with a fixed 16 × 32 × 128 tile. It measures a component baseline. It excludes router-logit generation, shared experts and serving overhead. Check repeatability and Mini/Small regressions on hardware before changing any dispatch default.
