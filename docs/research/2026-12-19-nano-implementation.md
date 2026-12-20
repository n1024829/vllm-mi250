# Nano on gfx90a

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**MI210 · 19 December 2026.** The [ordered GPU target](2026-12-19-nano-ordered-mi210.md) matched all 40 greedy decisions and all five stops twice against the original CPU reference. The largest score gap was 0.093875 nats. Graph replay matched eager execution on the short checks. Separate 64-token diagnostics measured 15.32–15.37 tokens/s. [Check the published measurements](2026-12-19-mi210-records/README.md).

The [ordered CPU study](2026-12-19-nano-ordered.md) matched all 44 CPU blocks. The [token 2061 study](2026-12-19-nano-layer0.md) explains the earlier layer-zero investigation. The existing serving defaults are unchanged. Longer independent checks and native rollback validation remain open.

[precision_replay.py](../../src/vllm_cdna2/models/mistral5_nano/precision_replay.py) accepts either `--stable-cpu` for the independent reproducibility diagnostic or `--precise-gdp` to widen recurrent updates on top of precise unscaled projections. The full widened CPU mode is ineligible as a device trace control. recurrent_check.py isolates the first layer, readout_check.py holds hidden rows fixed and cpu_profile.py times a warmed CPU decode row by component. mtp_opportunities.py uses shifted, real hidden states and the native MTP head. Depth zero disables token prediction. The GPU launcher accepts the native depths 1 through 3 with both the untraced target receipt and traced serial control. There is no Nano DSpark path.

The optional `--serial-projections` mode gives prefill the same dense, routed and recurrent projection shapes as one-token decode. It is enabled after the large dummy memory probe. The original batched path remains available. `--trace` captures bounded per-layer fingerprints during the first pass. A traced receipt cannot admit drafts.

### Replaying the original CPU arithmetic

The offline launcher uses the CPU libraries from layers 7 and 8 of the [pinned vLLM image](../../src/vllm_cdna2/data/runtime.lock.json), counted from zero. The original PyTorch 2.13.0+rocm10.1.0 uses ROCm OpenBLAS. The earlier Linux CPU-only build uses MKL. The launcher checks both library hashes, hides the GPU and runs [the serial differential](../../src/vllm_cdna2/models/mistral5_nano/guest_cpu.py) on all five frozen histories. It compares every block, route and cache snapshot against the independent one-token implementation before scoring. Only the original sealed CPU reference can admit a GPU test.

Run from the project root in Ubuntu under WSL with Python 3.14, zstd and the offline uv cache for safetensors 0.8.0. The two verified image layers are in `runs/nano-cpu19`. Use the existing isolated runtime or supply a fresh path on the Linux disk with about 9 GiB free for extraction. The command rechecks the checkpoint hashes by default. Use a fresh output directory each time.

~~~bash
bash nano/guest_cpu.sh runs/nano-cpu19 "$(cat runs/nano-cpu19/work.txt)" \
  staging/mistral5/nano/cpu-734979ee runs/overnight1218/kit/nano-plan.json \
  runs/overnight1218/reference.checked.json runs/guest-replay \
  --sha256 eca24800b63b0af3372cf8626158bb222d90caf23e4f44354ab56a6fc11e5239
~~~

rounding_probe.py changes individual arithmetic operations at layer 0 and checks both endpoints against the full traces. [router_probe.py](../../src/vllm_cdna2/models/mistral5_nano/router_probe.py) applies both router calculations to the same captured inputs at the first three MoE blocks. The `--stable-cpu --native-conv-silu` experiment in [precision_replay.py](../../src/vllm_cdna2/models/mistral5_nano/precision_replay.py) changes just the convolution activation across all 44 blocks. It regressed the aggregate score and remains diagnostic.

The optional `--precise-bf16` diagnostic adds FP64 accumulation on unscaled dense projections. It requires both flags above. Reproduce the cross-platform rounding case with `python -B nano/projection_check.py <verified-model> <plan> <output.json>` from the same CPU environment as parity.py. For the full precision check run [precision_replay.py](../../src/vllm_cdna2/models/mistral5_nano/precision_replay.py) with the same arguments as parity.py and a separate output folder. It saves the layer traces and summary before applying the original token and score checks. A failing check exits with an error.

Run [parity.py](../../src/vllm_cdna2/models/mistral5_nano/parity.py) from the repository root with the project and Nano directories on PYTHONPATH, CPU PyTorch and safetensors with pread support. Pass the checkpoint, transfer plan, frozen CPU summary, a fresh output directory and `--sha256` of that summary. It checks every checkpoint file, then compares the independent one-token reference with both adapter modes on identical histories. trace_compare.py reads the resulting directory and a collected traced GPU run. It stops each comparison after the first divergent output token.

For the optional [gfx90a FP16 matrix scorer](2026-12-19-amd-attention.md#nano-sparse-scoring), rebuild the probe below and set `CDNA2_NANO_INDEX=mfma` on ROCm. The scalar scorer remains the default. The archived results and ZIP below describe the original build.

## What we reused

[The source lock](../../src/vllm_cdna2/data/nano-upstream.lock.json) pins [vLLM PR 75400](https://github.com/vllm-project/vllm/pull/75400) at `3632bb0e` and [Mistral PR 13](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/13) at `6a8840df`. The latter uses Mistral's `16916ca8` as its base. The audit checks 30 Git blobs, inventories 20 test functions from the first PR and checks the pinned stock tree. The second PR supplied implementation examples. The local tests exercise the relevant behaviours independently. Imported upstream tests and native gfx950 or Radeon kernels were not run.

| Area | Implementation and evidence |
|---|---|
| Text loader | [Schema](../../src/vllm_cdna2/models/mistral5_nano/layout.py) and [bank](../../src/vllm_cdna2/models/mistral5_nano/weights.py) match all 58,504 target and 2,081 draft tensor headers. Excludes 276 vision tensors. Pairs MXFP8 weights and scales in either order. Slices packed MXFP4 and E8M0 together. Missing, duplicate and wrong-shaped text inputs fail. |
| Model | [Forward pass](../../src/vllm_cdna2/models/mistral5_nano/model.py) follows the 72-entry pattern as 44 blocks with three residual streams, 32 recurrent layers and eight sparse layers. The shared embedding precedes draft projection. Routing uses the pre-attention shortcut. Bias affects selection only. |
| CDNA2 | Reuses [Mini-derived launchers](../../src/vllm_cdna2/models/mistral5/mistral5_launch.py) for dense projections, activation tables, direct and grouped experts and ordered GDP updates. TP2 splits the routed intermediate dimension only. FP32 W2 slots must be summed across ranks **before** BF16 rounding and weighting. The rest, including the vocabulary, stays replicated. |
| Sparse attention | [Pager](../../src/vllm_cdna2/models/mistral5_nano/sparse.py) and [Triton kernels](../../src/vllm_cdna2/models/mistral5_nano/ops.py) use a 128-byte software E4M3FN key and an FP32 scale per token. KV takes 528 bytes for target FP8 or 1,024 bytes for draft BF16. Tiled causal selection retains 2,048 positions with chronological tie breaking. The attention kernel uses FP32 online softmax. |
| vLLM | [Bindings](../../src/vllm_cdna2/models/mistral5_nano/integration.py) opt into the hybrid cache, GDN metadata and a shared-head MTP speculator. Requires eager BF16 on gfx90a, TP1 or TP2, no prefix caching, ReplaySSM, PP, CP or EP. Recurrent dispatch reads metadata on the host. No graph or throughput claims. |

## Desktop results from 18 December

- **36 Nano tests**, 1,459 controller tests and 322 draft CPU tests passed. The binding tests use real Transformers config parsing and stand-ins for vLLM and ROCm. Static checks verified the pinned 3,745-file vLLM Python tree and looked up 22 imported symbols.
- CPU replay matched real target blocks 0 and 5 and all four GDP snapshots. For each of TP1 and simulated TP2 the full 512-expert draft bank reproduced six greedy decisions, routes, hidden states, BF16 KV and all 1,572,864 FP32 logits exactly. The two sequences were `1321 3365 1321` and `1044 1327 1418`. Target hidden inputs were synthetic. No collective ran.
- Long context checks compared one real projected query per length over shuffled synthetic histories at 2,048, 2,054, 8,192, 32,768, 131,072, 262,144 and 1,048,576 positions. IDs and BF16 outputs matched the CPU oracle for both caches, including suffix replacement. This does not establish million-token prefill, memory capacity or generation.
- Triton 3.9.0 compiled 33 HIP wave64 cases for gfx90a without reported scratch or spills. Page sizes were 16, 64, 1,152, 1,216, 1,280 and 1,408. The interpreter passed 17 cases including direct and grouped W2, padded page writes and both 2,054-position projections. All 2,048 selected IDs were in the reference order. Maximum absolute output errors were 2.39 × 10⁻⁷ or less.
- The probe ran from a fresh ZIP extraction on CPU. Both projections matched exactly with a neighbouring layer and a null page protected. It exercises cache write, selection, attention and suffix replacement without checkpoint shards.

Local evidence lives under `runs/nano-port/`. See `tp{1,2}-wheel.json`, `build02/contexts/contexts.json`, `build02/run.Q6NOjnJR/{compile,interpret}.json` and `final/rehearsal/cpu.json`. The probe ZIP has SHA-256 `24b5efb696550cfdc25e4fb0a02d4f9d4b2b33f698a0c0467a607941a4b4ae8e`. All outputs and fixtures stay outside Git.

## Reproduce offline

From the repository root, use the [staged Nano fixtures](2026-12-19-mistral-5.md) including the full draft and vocabulary, the staged vLLM source, the project's draft CPU environment and cached Linux uv tools. The first audit needs the pinned PR files under `staging/nano-port`. Only `audit.py --fetch-source` downloads missing PR source. Keep report paths fresh.

```bash
set -eu
export PYTHONPATH=.:nano HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
r=$(mktemp -d runs/nano-check.XXXXXXXX)
python -B nano/audit.py --config "$r/config.json"
python -B -m pytest nano/tests -q -p no:cacheprovider
for tp in 1 2; do
    python -B nano/replay.py "$r/tp$tp.json" --tp "$tp"
done
python -B nano/context.py "$r/contexts" --million
bash nano/offline.sh "$r"
uv build --offline --wheel --out-dir "$r" nano
python -B nano/bundle.py "$r/nano-probe" "$r"/*.whl "$r/contexts" "$r"/run.*/interpret.json "$r/config.json"
python -B -m zipfile -e "$r/nano-probe.zip" "$r/check"
(cd "$r/check/nano-probe" && sha256sum -c SHA256SUMS && PYTHONPATH="$PWD/site" python -B probe.py)
```

## Next hardware questions

The [current sequence](../../ROADMAP.md) requires an audited Mini result through BF16 256K before the component stages. After the four Nano controls pass, run the stage 8 page probe. Verify the ZIP digest above before extraction. Inside its fresh directory in the [pinned stock image](../../src/vllm_cdna2/data/runtime.lock.json), use one visible gfx90a device.

```bash
set -eu
sha256sum -c SHA256SUMS
export PYTHONPATH="$PWD/site" HF_HUB_OFFLINE=1 CDNA2_NANO=1 VLLM_PLUGINS=cdna2_nano
python -B probe.py --rocm
```

This additionally checks live plugin discovery and config parsing. A failure there should be investigated before allocating target weights. The experimental wheel depends on the project package. The probe carries an extracted wheel, local project sources and projected fixtures.

For stage 9, the [TP1 launcher](../../src/vllm_cdna2/models/mistral5_nano/nano_full.py) uses the single staged copy of revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` with the audited HF sidecar. It supplies frozen Tekken IDs directly to vLLM. Verify the target alone against the independent CPU scores before trying `cdna2_nano_mtp` with one to three proposals. Identical output tokens alone do not verify scheduler rollback.

Build the controller with `python -B -m scripts.mi210.nano_package --launcher <new-directory>`. The 18 December archive has SHA-256 `e2af4838993151a7cc798ff5f672d820179647775e8ceac336dadbc2020dca2b`. It uses the project and plugin from the verified stage 8 probe. It contains no weights.
