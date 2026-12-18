# Nano on gfx90a

**Desktop status · 18 December 2026.** An opt-in text-only vLLM 0.35.0 plugin and a small standalone page replay are ready for device investigation. The original [Nano component package](../prompts/mi210-nano.md) and the [Mini diagnostic plan](../prompts/mini-1218-followup.md) are unchanged. The new replay is separate from the timed stage 7 package. Neither the adapter nor a complete Nano target has run in a live vLLM engine.

## What we reused

[The source lock](upstream.lock.json) pins [vLLM PR 75400](https://github.com/vllm-project/vllm/pull/75400) at `3632bb0e` and [Mistral PR 13](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/13) at `6a8840df`. The latter uses Mistral's `16916ca8` as its base. [The audit](audit.py) checks 30 Git blobs, inventories 20 test functions from the first PR and checks the pinned stock tree. The second PR supplied implementation examples. The local [tests](tests) exercise the relevant behaviours independently. Imported upstream tests and native gfx950 or Radeon kernels were not run.

| Area | Implementation and evidence |
|---|---|
| Text loader | [Schema](cdna2_nano/layout.py) and [bank](cdna2_nano/weights.py) match all 58,504 target and 2,081 draft tensor headers. Excludes 276 vision tensors. Pairs MXFP8 weights and scales in either order. Slices packed MXFP4 and E8M0 together. Missing, duplicate and wrong-shaped text inputs fail. |
| Model | [Forward pass](cdna2_nano/model.py) follows the 72-entry pattern as 44 blocks with three residual streams, 32 recurrent layers and eight sparse layers. The shared embedding precedes draft projection. Routing uses the pre-attention shortcut. Bias affects selection only. |
| CDNA2 | Reuses [Mini-derived launchers](../cdna2/mistral5_launch.py) for dense projections, activation tables, direct and grouped experts and ordered GDP updates. TP2 splits the routed intermediate dimension only. FP32 W2 slots must be summed across ranks **before** BF16 rounding and weighting. The rest, including the vocabulary, stays replicated. |
| Sparse attention | [Pager](cdna2_nano/sparse.py) and [Triton kernels](cdna2_nano/ops.py) use a 128-byte software E4M3FN key and an FP32 scale per token. KV takes 528 bytes for target FP8 or 1,024 bytes for draft BF16. Tiled causal selection retains 2,048 positions with chronological tie breaking. The attention kernel uses FP32 online softmax. |
| vLLM | [Bindings](cdna2_nano/integration.py) opt into the hybrid cache, GDN metadata and a shared-head MTP speculator. Requires eager BF16 on gfx90a, TP1 or TP2, no prefix caching, ReplaySSM, PP, CP or EP. Recurrent dispatch reads metadata on the host. No graph or throughput claims. |

## Desktop results

- **36 Nano tests**, 1,459 controller tests and 322 draft CPU tests passed. The binding tests use real Transformers config parsing and stand-ins for vLLM and ROCm. Static checks verified the pinned 3,745-file vLLM Python tree and looked up 22 imported symbols.
- [CPU replay](replay.py) matched real target blocks 0 and 5 and all four GDP snapshots. For each of TP1 and simulated TP2 the full 512-expert draft bank reproduced six greedy decisions, routes, hidden states, BF16 KV and all 1,572,864 FP32 logits exactly. The two sequences were `1321 3365 1321` and `1044 1327 1418`. Target hidden inputs were synthetic. No collective ran.
- [Long context checks](context.py) compared one real projected query per length over shuffled synthetic histories at 2,048, 2,054, 8,192, 32,768, 131,072, 262,144 and 1,048,576 positions. IDs and BF16 outputs matched the CPU oracle for both caches, including suffix replacement. This does not establish million-token prefill, memory capacity or generation.
- [Triton 3.9.0](offline.py) compiled 33 HIP wave64 cases for gfx90a without reported scratch or spills. Page sizes were 16, 64, 1,152, 1,216, 1,280 and 1,408. The interpreter passed 17 cases including direct and grouped W2, padded page writes and both 2,054-position projections. All 2,048 selected IDs were in the reference order. Maximum absolute output errors were 2.39 × 10⁻⁷ or less.
- The [probe](probe.py) ran from a fresh ZIP extraction on CPU. Both projections matched exactly with a neighbouring layer and a null page protected. It exercises cache write, selection, attention and suffix replacement without checkpoint shards.

Local evidence lives under `runs/nano-port/`. See `tp{1,2}-wheel.json`, `build02/contexts/contexts.json`, `build02/run.Q6NOjnJR/{compile,interpret}.json` and `final/rehearsal/cpu.json`. The [probe ZIP](../runs/nano-port/final/nano-probe.zip) has SHA-256 `24b5efb696550cfdc25e4fb0a02d4f9d4b2b33f698a0c0467a607941a4b4ae8e`. All outputs and fixtures stay outside Git.

## Reproduce offline

From the repository root, use the [staged Nano fixtures](../MISTRAL-5.md) including the full draft and vocabulary, the staged vLLM source, the project's draft CPU environment and cached Linux uv tools. The first audit needs the pinned PR files under `staging/nano-port`. Only `audit.py --fetch-source` downloads missing PR source. Keep report paths fresh.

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

The [current sequence](../TASKS.md#nano-after-small-and-ergo) requires an audited Mini result through BF16 256K before the component stages. The existing four Nano controls cover projection decoding, experts, recurrence and vocabulary. If the additional page probe is included in a future authorised plan, verify the ZIP digest before extraction. Inside its fresh directory in the [pinned stock image](../cdna2/data/runtime.lock.json), use one visible gfx90a device.

```bash
set -eu
sha256sum -c SHA256SUMS
export PYTHONPATH="$PWD/site" HF_HUB_OFFLINE=1 CDNA2_NANO=1 VLLM_PLUGINS=cdna2_nano
python -B probe.py --rocm
```

This additionally checks live plugin discovery and config parsing. A failure there should be investigated before allocating target weights. The experimental wheel depends on the project package. The probe carries an extracted wheel, local project sources and projected fixtures.

For a later full-model trial use a separate model directory for the pinned Nano revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`, complete consolidated shards, index, Tekken tokenizer and an isolated `config.json` from the audit. The intended options include `--config-format hf --load-format mistral --tokenizer-mode mistral --enforce-eager --no-enable-prefix-caching`. Verify the target alone before trying `cdna2_nano_mtp` with one to three proposals. Full loading, actual cache allocation, scheduler rollback, device numerics, distributed reduction, acceptance and serving performance remain open.
