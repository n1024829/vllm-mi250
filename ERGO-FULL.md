# Complete Ergo layer 1 on the desktop CPU

The [offline kernel comparison](ERGO-KERNELS.md) uses this complete bank to check decoded weights, reduction order, fused activations and gfx90a code generation.

**16 December 2026. All 256 experts ran.** The packed CPU forward matched eager Transformers on all 14,761,920 values checked, including 491,520 final BF16 outputs. Across six cases, 60 input rows produced 480 routes. No GPU or model server ran.

The [eight-expert experiment](ERGO-LAYER.md) now extends to the complete trained feed-forward block of [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26). The full bank permits arbitrary router selections, multiple tokens per expert and checks of the last expert in each 4 GiB projection. The scope ends at the MoE output, before the decoder's outer normalisation and residual. Inputs are synthetic hidden states. This test does not measure prompt quality, serving speed, GPU arithmetic or multi-device communication.

## Weights and memory

The ten tensors total **9,407,857,664 bytes (8.76 GiB)**. Both packed projections contain 256 experts at their original offsets, with E8M0 scales per 32 weights. The other tensors hold the full router, bias, shared BF16 matrices and shared and per-expert RMS scales. The observed up scale codes range from 99 to 123 and the down codes from 113 to 125.

The [downloader](cdna2/ergo_shard.py) reused 558,138,368 verified local bytes and retrieved the other 9,152,955,400 bytes of shard 3 of 65 in 2,196 HTTP ranges. This includes the non-MoE bytes needed to validate the complete file against the [publisher's LFS metadata](https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/model-00003-of-00065.safetensors). The 9,711,093,768-byte file matched SHA-256 `9420f98fc352b18fba6f41684ad1286e483f291dc83058353be47cc76ce11f2b`. The ten entries matched the [pinned header](cdna2/data/headers.lock.json) in name, type, dimensions and location.

The [CPU driver](cdna2/ergo_full.py) maps these tensors read-only. PyTorch warns that it cannot enforce read-only access to NumPy storage. All calculations on the mapped weights are out of place. The [eager reference](cdna2/ergo_full_reference.py) replaces only the storage of the two routed matrices with indexed readers. Each read produces one transposed BF16 expert projection, avoiding a 32 GiB expansion of the entire routed bank. Eager Transformers computes the real gate, selects global IDs, dispatches to experts and merges both branches. It checks the sequence of up and down reads against the unique selected IDs.

The reference uses a scalar-derived table of two BF16 words per packed byte and scale. All 65,280 combinations of a packed byte and a non-reserved E8M0 code were checked against the packed decoder, including signed zero. The comparison path uses the existing [grouped CPU projections](cdna2/packed_cpu.py) and [16-row routing layout](cdna2/packed.py). It preserves the BF16 rounding boundary before squared ReLU and applies expert RMS scales before weighting each route.

## Test design

| Input | Rows | Distinct experts | Purpose |
|---|---:|---:|---|
| Sparse | 1 | 8 | Reproduce the first slice with the original global addresses |
| Perturbed tail | 1 | 8 | Reproduce its changed route order |
| Dense | 1 | 8 | Allow a fresh, untargeted selection |
| Mixed | 8 | 49 | Check 64 routes, including experts selected by several rows |
| Repeated | 17 | 8 | Cross the 16-row tile boundary at every selected expert |
| Coverage | 32 | 256 | Exercise every expert once with disjoint selected sets |

For coverage, seed 1216 partitions the 256 IDs into groups of eight. A least-squares construction with the real gate matrix targets logits of −4 outside each group and 2.25 to 4 inside it. After converting the inputs to BF16, both forwards rerun the unchanged trained gate and bias. The check fails if the actual groups differ or any expert is missed or repeated. This is deliberately balanced test data. Use separate prompt traces to estimate real load imbalance.

## Results and checks

Each of the six cases matched at 13 stages. These cover the router logits, global IDs and gains, both routed projections, squared ReLU, per-expert normalisation, weighted sum, the four shared stages and the merged result. The two original cases also reproduced all common arrays from the earlier eight-expert archive. The full run uses global addresses throughout, so it has no compact-ID stage.

The coverage batch selected every expert exactly once. Its smallest score gap between ranks eight and nine was 0.17042. Across all cases, individual experts received 1 to 24 rows. The [independent NumPy check](scripts/ergo_full_audit.py) recomputed the router products in FP64 and recovered the same eight IDs for every row. It also verified the six saved archives, all per-expert counts and the publisher's file hash again after execution.

**Batch size matters for the logits.** Comparing the same dense input alone and in a 17-row batch changed 244 of 256 FP32 scores on the first row, by at most 4.06 × 10⁻⁶. The selected IDs, gains and every downstream array were unchanged across all 17 copies. The packed and eager paths still agreed exactly at each fixed batch size.

Local evidence is in `runs/ergo-complete-1216/first/report.json` and `runs/ergo-complete-1216/audit.json`. The CPU report SHA-256 was `53e14f570eccf7f8d737216e4f084535a011d6ccccf13fbab0e44558afde149a`. The desktop suites passed 1,322 CPU tests, three subtests and 264 draft CPU tests. The full-bank CPU result leaves the [earlier Tiny Ergo GPU discrepancy](TINY-ERGO.md#mi210-replay-on-13-december-2026) open.

## Reproduce

Use the repository's test and draft extras. The recorded Windows environment used PyTorch 2.15.0+cpu with four threads, NumPy 2.5.4 and Transformers 5.25.1. The weights, range journal and reference archives remain local under Git-ignored directories.

The installed shard can be checked offline with the first command below. Use a fresh output directory for a new run. Omit `--previous` when the original eight-expert CPU report is unavailable.

~~~sh
python -B -m cdna2.ergo_shard staging/ergo-complete-6c3135e
python -B -m cdna2.ergo_full staging/ergo-complete-6c3135e runs/ergo-new/full --previous runs/ergo-layer1-1216/verified
python -B -m scripts.ergo_full_audit staging/ergo-complete-6c3135e runs/ergo-new/full runs/ergo-new/audit.json
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_ergo_shard.py
python -B -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_ergo_full.py
~~~

Only a new machine or an incomplete transfer needs the following network step. Run it before the offline commands. Without the earlier slices, omit `--reuse` and set the transfer cap to 9,711,093,768. To resume, reissue the same command. The journal records completed byte ranges and each is rehashed before reuse.

~~~sh
python -B -m cdna2.ergo_shard staging/ergo-complete-6c3135e --reuse staging/ergo-layer1-6c3135e --fetch-cap-bytes 9152955400
~~~
