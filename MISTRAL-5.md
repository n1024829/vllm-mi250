# Mistral 5 Nano and Flash on CDNA2

**[Experimental Nano plugin and sparse attention](nano/README.md) · 18 December 2026.** The desktop replay matched all six draft steps at TP1 and simulated TP2. A single projected query over a synthetic million-position history matched both cache references. The separate page probe passed a clean CPU extraction. The existing MI210 stage 7 package and serving defaults are unchanged.

**Desktop CPU results, 18 December 2026.** Both preview checkpoints now have complete three-step draft heads and all 262,144 vocabulary rows. All 512 draft experts per model ran on CPU. The draft replays still use synthetic target hidden states. End-to-end target generation, genuine acceptance rates, GPU correctness and throughput remain unverified.

**MI210 plan.** [Stage one 58.98 GiB checkpoint](prompts/mi210-nano.md#disk-and-gpu-memory) during untimed Mini tests. After Mini qualifies and Small and Ergo finish, [stages 7–9](TASKS.md#nano-after-small-and-ergo) cover the four components, sparse cache and full text target at 4K. Measure draft acceptance only after target parity. The [CPU rehearsal](runs/nano-mi210/final/rehearsal/summary.json) reproduced all four component controls. Flash remains CPU-only.

## Full draft and vocabulary

The [range loader](cdna2/mistral5_store.py) reused the original authenticated prefixes, fetched missing intervals at the pinned revisions, checked HTTP range boundaries and recorded SHA-256 per chunk. The [Nano](cdna2/data/mistral5-nano-full.lock.json) and [Flash](cdna2/data/mistral5-flash-full.lock.json) manifests pin hashes of assembled segments for subsequent offline validation. They cover the draft layers, indexers, input embeddings and output matrices. The tokenizer's hash matches the published LFS digest for both models. The segment hashes are local captures, with no whole-shard verification.

| Full draft check | Nano | Flash |
|---|---:|---:|
| Newly downloaded weight bytes | 4,850,553,344 | 11,639,405,056 |
| Complete draft and vocabulary bytes | 5,099,696,128 | 12,427,241,984 |
| Tensors | 2,083 | 2,074 |
| First seeded three-token draft, starting at ID 512 | 1321, 3365, 1321 | 1380, 1110, 1061 |
| Second draft, seeded with the last ID of “The capital of France is” | 1044, 1327, 1418 | 1263, 1063, 1388 |
| Maximum relative L2 difference across tested W2 splits | 7.21 × 10⁻⁸ | 7.52 × 10⁻⁸ |

The [full replay](cdna2/mistral5_full.py) checked every FP32 logit on all six steps per model. Global stable sorting and the simulated 1-, 2-, 4- and 8-rank top-ten lists agreed exactly, including the top-one and top-five prefixes. [Greedy scoring](cdna2/mistral5_vocab.py) uses bounded 4,096-row tiles and Mini's local winner selection. A separate sweep ran both complete matrices of each draft expert and checked first and last rows against an independent decoder. A representative expert per model was also split along the intermediate dimension with FP32 reduction. The synthetic seed makes these regression IDs unsuitable for quality or language conclusions.

The [cache runner](cdna2/mistral5_context.py) checked one sparse query at 8,192, 32,768, 131,072 and 262,144 positions per model and cache type. The target uses FP8 KV and the draft uses BF16 KV. Both use 132-byte FP8 index rows. Tiled selection matched the full chronological index oracle. Reverting a speculative suffix and appending again restored identical outputs. These use real projection weights and synthetic histories. They do not process a quarter-million-token prompt through every layer.

Both full-draft passes reproduced 1,572,864 FP32 scores per model. All 1,000 control strings and 261,144 mergeable token byte sequences matched their Tekken IDs. Each model passed 45 forced cache recovery cases, covering every accepted prefix for draft depths 1, 2 and 3 on English, code, maths, French and JSON inputs. Each recovery rebuilt the teacher-state prefix and checked BF16 cache values against chronological replay.

Local evidence is under `runs/mistral5-opt/`. The main reports are `{nano,flash}-full-2.json`, `{nano,flash}-scenarios-1.json`, `{nano,flash}-smoke-2.json`, `nano-contexts-1.json`, `flash-context-1.json`, `tekken-roundtrip.json` and `mistral5_opt-{compile,interpret}-v1.json`. The weight files and generated reports are excluded from Git.

## CPU target investigation

The [text target](cdna2/mistral5_target.py) follows the checkpoint layer pattern, retains recurrent and sparse state, shares the two vocabulary matrices with the draft and loads selected expert groups on demand. With network access disabled, independent target layers 0 and 5 matched eager controls on both models. The complete text forward remains experimental. The runner does not load the vision encoder.

| Additional target weights after reusing local samples | Nano | Flash |
|---|---:|---:|
| Shared text tensors | 6.22 GiB | 24.25 GiB |
| All remaining routed experts | 44.59 GiB | 200.70 GiB |
| Upper bound on newly selected expert bytes per target step | 935,854,080 | 4,211,343,360 |

The upper bound assumes ten new experts in every MoE block on every token. Repeated routes reuse cached ranges. A 15 GiB incremental payload budget covers Nano's shared tensors and at least ten target steps even at that upper bound. A short trial would establish a working measurement path. Estimating representative acceptance needs many prompts and more rounds. The budget counts distinct payload bytes and excludes HTTP overhead and retries.

[Verification](cdna2/mistral5_spec.py) replays greedy target trajectories at draft depths one through three and with an experimental top-two margin threshold. Only the contiguous matching prefix is accepted. Every round emits a correction or bonus and rebuilds committed KV from target states. A trailing target-only token does not count as a proposal. The sampled verifier tests normalized probability ratios and positive-residual correction. [Forced cases](cdna2/mistral5_scenarios.py) use synthetic hidden states and explicit target decisions. Their outcomes must never be reported as empirical acceptance. The separate cost helper requires measured conditional acceptance and timings before selecting a deployment depth.

## What the checkpoints contain

The [model registry](cdna2/data/models.lock.json) pins [Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2) and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/418b84aa0a1f4c912fe220f544f515a44b259389). The [audit](cdna2/mistral5.py) checked every header against the tensor index, contiguous byte offsets, dtypes, shapes and published shard sizes. A second download reproduced all config, index and header hashes.

| Checked property | Nano | Flash |
|---|---:|---:|
| Shards / indexed tensors | 4 / 60,861 | 13 / 77,432 |
| Header bytes including length fields | 6,730,832 | 8,594,624 |
| Total shard size, GiB | 58.94 | 240.53 |
| Routed matrices including the draft | 29,696 | 37,888 |
| Model / latent / expert widths | 3,072 / 768 / 4,096 | 5,632 / 1,536 / 7,168 |
| Recurrent / sparse / MoE / dense sublayers | 32 / 8 / 28 / 4 | 40 / 12 / 36 / 4 |
| Matrices with MXFP8 weight scales | 112 | 0 |
| Router bias applied to | Sigmoid scores | Logits |
| Draft routed input | Pre-attention shortcut | Post-attention FFN input |

Both checkpoints store each routed expert as W1 and W2, packed low nibble first with one E8M0 scale per 32 E2M1 values. The routed path compresses to latent width before the experts, normalises their weighted sum and projects back to model width. The shared expert operates at model width. Nano's scaled matrices arrive as BF16 with FP32 power-of-two scales. Its recurrent mixer and latent projections stay BF16. Flash has no such scale sidecars.

The [Nano](cdna2/data/mistral5-nano.lock.json) and [Flash](cdna2/data/mistral5-flash.lock.json) locks cover component ranges. The separate [Nano draft](cdna2/data/mistral5-nano-draft.lock.json) and [Flash draft](cdna2/data/mistral5-flash-draft.lock.json) locks cover the selected draft experts, projections, vocabulary rows and expected routes. SHA-256 values protect the captured ranges on replay. No whole weight shard was downloaded or authenticated. Keep binary samples under ignored `staging/` and observe the publisher's weight licence.

## CPU results

The [PyTorch reference](cdna2/mistral5_cpu.py) and [probe](cdna2/mistral5_probe.py) use the [pinned Mistral fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia) for selected CPU controls. Local checks ran on PyTorch 2.15.0+cpu with two threads.

- **Recurrent mixer, layer 0.** Five tokens exercise width-four causal convolution, three ordered delta updates per token, decay, the gated output and three residual streams. Restoring after zero through three accepted draft tokens reproduced each remaining output and final convolution and FP32 state exactly. Per-token projection and gate calculations keep the summation and rounding consistent across chunk sizes. Against a separate FP64 recurrence using Mistral's expanded update layout, maximum absolute state differences were 1.61 × 10⁻⁸ for Nano and 2.35 × 10⁻⁹ for Flash.
- **Sparse attention, layer 5.** One query selects 2,048 of 2,054 positions from a synthetic history and the current token. A cache row holds 512 FP8 K/V bytes and four FP32 scales. The index key adds 132 bytes. The BF16 result passed comparison against chronological masked FP32 attention at relative tolerance 0.005 and absolute tolerance 0.00002.
- **Shortcut MoE, layer 5.** The real router selected ten of 512 experts. Both ID lists and normalised gains matched the pinned router. Bias affects selection only. Gains sum to 3.16. The test applies MXFP8 activation rounding before each projection and tanh-clamped squared ReLU between them. It checks the full routed matrices, shared path and residual update. Nano's 54,165,504 sampled scaled weight values and their scale codes matched the pinned conversion.
- **Independent dense check.** All 15,360 Flash expert output words matched. One of 7,680 Nano words differed by 3.73 × 10⁻⁹ at expert 487, component 384. The independent unpacker and activation calculation matched every word with the same BF16 matrix multiply. The difference arose with an FP32 matrix-vector reduction. This comparison covers the expert outputs before weighting.
- **[Draft](cdna2/mistral5_draft.py).** Each model uses its own draft projections, one BF16 attention stream, selected experts and shared target embedding and output rows 0–1,023. Starting at ID 512 with a seeded synthetic hidden state, both chose ID 1009 on all three steps. Nano visited 22 distinct experts and Flash visited 21. The three-position history fits below the sparse cutoff, so all positions participate and the draft indexer is omitted. This checks feedback, cache growth and route stability. It cannot establish full-vocabulary tokens, acceptance rate or text quality.

The [offline Triton check](scripts/mistral5_check.py) built 64 gfx90a wave64 projection cases across the two models, W1/W2, full width and 2/4/8-way intermediate slices. All used matrix instructions with zero register spills and zero scratch operations. The interpreter checked 131,072 decoded BF16 words per variant across every packed-byte and scale-byte combination. Direct, lookup and packed schedules each matched 1,536 live results from full-input-width rows of the first and last MoE and draft experts. Padding, remote and stale slots stayed untouched. All 46 shared Inkling and Ergo builds retained their previous executable hashes. These builds give no speed measurements.

## Optimized CPU path

[Preparation and execution](cdna2/mistral5_fast.py) are opt-in. The [comparison runner](cdna2/mistral5_replay.py) keeps the eager path available as an independent control.

| Three-step draft, median CPU seconds | Reference | Prepared | Speedup | Time saved |
|---|---:|---:|---:|---:|
| Nano | 2.734 | 1.320 | 2.07× | 51.7% |
| Flash | 6.675 | 4.043 | 1.65× | 39.4% |

These are local wall-clock results from three paired runs per model after parity checks. The runner alternated execution order, reset the synthetic state for each run and excluded load, preparation and comparison. Both arms used two PyTorch intra-op threads. The prepared path also used one worker to overlap independent branches. This measures the combined changes on this desktop with 1,024 vocabulary rows and three draft positions. The timings cannot predict full-model or GPU throughput. The checked reports are under the ignored local paths `runs/mistral5-opt/{nano,flash}-paired.json`.

- **Nano MXFP8.** Convert each scaled BF16 matrix once, replace the FP32 sidecar with exponent bytes and retain 33 bytes per group of 32 weights. Finite input validation and saturation exclude both E4M3FN NaN codes. Mini's signed half rebias and upper-word conversion apply only when every scale code lies in 10–246. Other legal scales select the general decoder. All 54,165,504 sampled component and 70,778,880 draft values matched the pinned conversion and decoded FP32 bits, including signed zero. These counts include the overlapping prefix of the draft input projection. Packing all 112 scaled matrices would save 1,427,865,600 bytes (1.33 GiB) if each were resident once. That estimate uses authenticated header shapes. Only the samples were converted.
- **BF16 and MXFP4.** The host widens at most 256 output rows per tile. A 255 × 256 table maps an E8M0 byte and a packed E2M1 byte to two BF16 words, including scale code zero. Tests cover every legal pair. The CPU reads mapped experts in route order and decodes repeated experts once per batch. It avoids copying ten complete matrices into a new bank for each draft step.
- **Overlap.** Both target blocks and Nano's draft can submit the routed branch from a pre-attention input. Flash's draft submits after attention and overlaps with the shared expert only. Joining before the residual preserves the model-specific addition order. The target index scan keeps a running stable top-k across 2,048-key tiles. Cache rows retain their separate FP8 layout with FP32 scales.
- **Verification.** Widths 1, 2 and 4 use a reusable convolution history, FP32 state buffers and output scratch. The verifier copies only the selected prefix into the next step. Every live prefix matched the eager state and continuation. The runner compares attention positions, expert slots, residual output, draft routes, hidden states, tokens and KV history. The restricted draft and target checks run independently. They do not measure acceptance.

## Offline kernel coverage

The [launchers](cdna2/mistral5_launch.py) and [kernels](cdna2/mistral5_ops.py) reuse Mini's packed nibble decoder, signed MXFP8 conversion, activation table approach and paired prefill tiles. One to four tokens use direct projections without sorting or 16-row padding. Longer inputs use 16-row MFMA tiles or two tiles sharing the same decoded weights. The grouped path uses [a host routing plan](cdna2/mistral5.py) with one owner per tile. The thresholds are candidates for device measurements. The W2 preparation kernel combines clamped squared ReLU and MXFP8 rounding for routed experts. Shared FFNs use a separate clamp table. The ten gains are applied once during FP32 reduction after W2.

The [offline compiler](scripts/mistral5_opt_check.py) built 171 Nano and 156 Flash cases on Triton 3.9.0 for gfx90a wave64. All 152 prefill builds contained MFMA instructions. No build reported spills, scratch operations or private segments. The [vocabulary kernel](cdna2/mistral5_vocab_ops.py) adds 74 configurations across both models for FP32 greedy projection and global ID reduction. The screen covers 8, 16 and 32 output rows, K tiles of 64 and 128, and TP1/2/4/8. The interpreter checked real output rows at full input width, forced ties and synthetic reductions spanning 262,144 candidates. No fastest device tile is assumed.

The [CPU interpreter](scripts/mistral5_opt_interpret.py) also checked 60,198 eligible signed MXFP8 combinations and all 65,536 byte pairs on the general path, 109,312 activation words, real full-input-width projection slices and a complete synthetic expert chain. It uses Mini's BF16 round-to-nearest-even patch and ordered FP32 dot oracle. Direct GEMV uses a different reduction tree and is checked with tolerances. The fused post-convolution GDP kernel kept the maximum absolute FP32 state difference below 6.2 × 10⁻⁷ against a synthetic FP64 oracle across all three widths. Its three updates and output read share a register tile.

The offline checks leave GPU execution, graph capture, tensor-parallel communication and a serving runtime unverified. Serving defaults are unchanged.

## Memory planning

The table estimates GiB per 64 GiB die for one sequence, including the draft. The first layout splits only routed experts across the intermediate dimension. The second also splits both vocabulary matrices by row and shared and dense FFNs by intermediate dimension. Everything else is replicated. Figures include checkpoint headers, four FP32 recurrent snapshots, BF16 convolution history and lookahead, FP8 target KV and index rows, BF16 draft KV and FP8 draft index rows. Negative headroom means the layout exceeds the budget before workspaces, page rounding, repacking, allocator or runtime overhead.

| Model | Dies | Split | Weights | Free at 8K | Free at 256K | Free at 1,048,576 |
|---|---:|---|---:|---:|---:|---:|
| Nano | 1 | None | 58.94 | 4.91 | 3.38 | −1.33 |
| Nano | 2 | Experts | 35.83 | 28.02 | 26.49 | 21.78 |
| Flash | 4 | Experts, vocabulary and FFNs | 76.02 | −12.30 | −14.44 | −21.09 |
| Flash | 8 | Experts | 59.94 | 3.79 | 1.64 | −5.01 |
| Flash | 8 | Experts, vocabulary and FFNs | 48.60 | 15.12 | 12.97 | 6.33 |

Nano on two dies and Flash on eight with the additional splits are the more promising layouts to investigate. Tensor-parallel collectives, actual device memory and sustained execution still need validation.

## Reproduce

Run from the project root. The audit uses the standard library. Use the project's test and draft extras with CPU PyTorch for the remaining Python checks. The following commands use the staged files and fresh report paths.

```bash
export CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
r=runs/mistral5-repeat
mkdir -p "$r"
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_mistral5*.py
python -B -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_mistral5*.py
for n in nano flash; do
  d=staging/mistral5/$n
  python -B -m cdna2.mistral5 "$n" "$d" --samples --output "$r/$n-audit.json"
  python -B -m cdna2.mistral5 "$n" "$d" --draft --output "$r/$n-draft-audit.json"
  python -B -m cdna2.mistral5_probe "$n" "$d" "$r/$n-blocks.json" --source staging/mistral5/source
  python -B -m cdna2.mistral5_probe "$n" "$d" "$r/$n-draft.json" --draft --source staging/mistral5/source
  python -B -m cdna2.mistral5_replay "$n" "$d" "$r/$n-optimized.json" --source staging/mistral5/source --timings 3
done
```

For a fresh checkout, omit `--source` to run only the local controls or point it at the pinned fork directory linked above containing `model.py`, `moe.py` and `gdp.py`. The probe verifies all three files before extracting functions. Only `--fetch-cap-bytes` enables network access for the fixture command. A metadata-only run omits both `--samples` and `--draft`. The limits below cover a cold start for each command. Subsequent calls verify and reuse common files.

```bash
python -B -m cdna2.mistral5 nano staging/mistral5/nano --samples --fetch-cap-bytes 297441133
python -B -m cdna2.mistral5 nano staging/mistral5/nano --draft --fetch-cap-bytes 261046993
python -B -m cdna2.mistral5 flash staging/mistral5/flash --samples --fetch-cap-bytes 917179459
python -B -m cdna2.mistral5 flash staging/mistral5/flash --draft --fetch-cap-bytes 803009895
```

The full checks also require the `mistral5` extra for tiktoken. This desktop has tiktoken 0.14.0 staged under `staging/mistral5/tokenizer-libs`. For another machine with the original draft fixtures, add `--fetch` to the store command once to obtain the missing ranges and the shared 33,528,416-byte Tekken file. Without the flag all commands below are offline.

```bash
export PYTHONPATH=".:staging/mistral5/tokenizer-libs"
for n in nano flash; do
  python -B -m cdna2.mistral5_store "$n"
  python -B -m cdna2.mistral5_full "$n" "$r/$n-full.json"
  python -B -m cdna2.mistral5_context "$n" "$r/$n-context.json"
  python -B -m cdna2.mistral5_scenarios "$n" "$r/$n-scenarios.json"
  python -B -m cdna2.mistral5_target "$n" "$r/$n-target-smoke.json" --smoke
done
```

Omitting `--smoke` requests a complete text target. The default fails on missing target tensors. Only an explicit `--fetch-target-bytes` budget permits additional target downloads. Target range hashes are recorded locally for subsequent replay.

On Linux or WSL with cached Triton 3.9.0 and NumPy 2.4.6, use the same `r` and environment variables as above. The interpreter reads the component and original draft fixtures. The original grouped compiler uses the locks. The optimized compiler also checks the staged headers, model config and index to enumerate projection shapes.

```bash
export TRITON_CACHE_DIR="$PWD/$r/triton"
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
TRITON_INTERPRET=0 "${py[@]}" scripts/mistral5_check.py compile "$r/build.json"
TRITON_INTERPRET=1 "${py[@]}" scripts/mistral5_check.py interpret "$r/replay.json"
TRITON_INTERPRET=0 "${py[@]}" scripts/mistral5_opt_check.py compile "$r/optimized-build.json"
TRITON_INTERPRET=1 "${py[@]}" scripts/mistral5_opt_check.py interpret "$r/optimized-replay.json"
```
