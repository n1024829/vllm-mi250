# Mini DSpark verifier on gfx90a

**Test the packed NVFP4 loader first among the new kernel candidates.** It eliminated the 40 static conversion instructions counted in each control projection and used one fewer vector register. The path for experts with only one or two rows increased register use, particularly for NVFP4. Only a device run can establish whether either change saves time. The [next queue](prompts/mi210-prefetch.md) tests grouped decode first. Keep [Fusion A](MINI-FUSION.md#combined-dspark-diagnostic) separate.

The [Strata v0.2.31 Inkling HIP implementation](https://github.com/Niko1221/Strata/blob/v0.2.31/engine/src/inkling2/hip/ink_hip_r9700_v2.hip.h#L12390-L12423) handles experts differently by row count. Here one full verification covers the anchor plus seven proposals per request. At one or two requests the target handles 8 or 16 rows, each selecting eight distinct experts. Any one expert therefore needs at most one 16-row matrix tile. With all experts different the tile utilisation is 1/16. At maximum sharing it reaches 8/16 or 16/16. This bounds the padding, without predicting a speedup.

These experiments leave the staged plugin, vLLM scheduler, cache, speculative policy and serving defaults unchanged. No dispatch based on sequence length alone is safe. A short prefill can have the same shape.

## Which widths matter

In the two-client application runs, **60.7% of fully live, decode-only verification calls still served a single request**. The [history check](scripts/verifier_history.py) verifies the four passing archives and reads the [native verifier counts](scripts/dspark_native_proof.py) for measured phases only. The table counts calls by scheduled live rows. It cannot establish the captured graph size or expert IDs.

| Clients | 8 live rows | 16 live rows | Other verified request steps | Total verified request steps |
|---|---:|---:|---:|---:|
| 1 | 6,032 | 0 | 0 | 6,032 |
| 2 | 2,567 | 1,660 | 145 | 6,032 |

A two-request call accounts for two verification steps. The remaining 145 steps fall outside these two complete call categories. Keep mixed calls and calls with retired slots separate. Use actual timing and observed fan-out before weighting any improvement. Run `python -B scripts/verifier_history.py` from this checkout with the original December exports to reproduce the counts.

## CPU results

The [planner](cdna2/verifier_ops.py) assigns one 16-row tile per active expert. Its first routing slot owns the tile. Other occurrences mark their blocks inactive. W13 and W2 share the plan. The sparse variant gathers one or two live activation rows and broadcasts them into the same matrix shape, with zeros for padding. The packed variant expands both NVFP4 nibbles with integer operations and exact power-of-two scaling. It retains native alignment and leaves MXFP8 alone.

The [offline compiler](scripts/verifier_compile.py) produced 304 gfx90a wave64 objects using Triton 3.9.0. They reported zero register spills and scratch use. Matrix instructions remained FP16 or BF16 with FP32 accumulation. Both projections showed the same register counts. The 64-slot and 128-slot planners used 8 and 14 vector registers respectively.

| Expert kernel | Vector registers | Shared bytes | Static conversion instructions |
|---|---:|---:|---:|
| NVFP4 control | 79 | 4,096 | 40 |
| NVFP4 packed | 78 | 4,096 | 0 |
| NVFP4 sparse, 128 input columns | 110 | 4,096 | 40 |
| NVFP4 sparse, 64 input columns | 76 | 2,048 | 20 |
| MXFP8 control | 60 | 2,048 | 16 |
| MXFP8 sparse | 62 | 2,048 | 16 |

The narrower tile needs twice as many iterations. The loop counts above are static. A rejected four-wave attempt reached 144 vector registers and triggered the compiler spill check on both NVFP4 projections. Keep the two-wave variants for timing.

On 15 December the [CPU interpreter](scripts/verifier_interpret.py) passed ten synthetic route layouts, 131,072 unpacked FP16 values including signed zero and NaN checks, and 14 linear cases covering input widths, output tails, split reductions and grouped streams. The verified Mini checkpoint supplied layers 0 and 20 for both projections at both target widths. All 24 cases matched an independent gather and decode reference across 96 executions and 294,912 BF16 output words. Each case samples a 32-column output tile starting at 0, 1,152 or 2,272 and includes all input columns. Activations are synthetic. Ordered CPU FP32 accumulation cannot establish native matrix rounding.

The [PyTorch rehearsal](scripts/verifier_harness.py) exercises actual timing loops with CPU tensors, simulated graph operations and fake events. It covered 90 expert arms and 324 linear launches. [Application rehearsals](scripts/verifier_rehearse.py) used 12 locked inputs, three and five repeats, and simulated engines. They compared 384 request pairs at one and two clients in total. Synthetic timing cannot select a device build. No candidate is enabled by default.

### Reproduce offline

From the checkout, use the cached Linux or WSL environment and new directories. Use the project Python environment for staging and tests and a CPU PyTorch environment for the harness. The private inputs must match the original locked file. Keep all results under ignored runs.

```bash
python -B -m cdna2.stage --offline --profile mini-parity --output runs/verifier/control
python -B -m cdna2.stage --offline --profile mini-parity --mini-fusion A --output runs/verifier/A
python -B -m cdna2.compat staging/vllm-0.35.0 --site runs/verifier/control/site
python -B -m pytest --tier cpu -q
python -B -m scripts.verifier_harness
python -B -m scripts.verifier_rehearse runs/verifier/cpu --inputs "$CDNA2_NATIVE_INPUTS" --repeats 3
python -B -m scripts.verifier_launcher runs/verifier/control/site

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
site=runs/verifier/control/site
uv run --offline --no-project --with triton==3.9.0 --with numpy python \
  scripts/verifier_compile.py "$site" runs/verifier/gfx90a
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy python \
  scripts/verifier_interpret.py "$site" staging/mini-fcd43a4 runs/verifier/interpret
```

Compare the two generated projection source hashes. Each compiler and interpreter run emits a `summary.json`. To rehearse wheel creation, pass `--builds` to the application rehearsal with a disposable copy of the control and A directories. Never use simulated candidates in a hardware study.

## Next MI210 session

Use the [supervised grouped decode queue](prompts/mi210-prefetch.md#grouped-decode-measurements). The [job runner](scripts/mi210/decode_jobs.py) checks the standalone loaders, obtains fresh routing evidence, tests the expert matrix and compares only eligible expert changes against the control. It keeps the original linear plan and seven bundled proposals. The one-client trial uses only the eight-row choices. The two-client trial can exercise both eight and sixteen rows.

### Separate combined study

The commands below describe the broader linear and fusion study. Do not append them to the grouped decode queue.

Use a single idle, authorised gfx90a MI210. Follow the protected-host preflight and shutdown requirements. These diagnostics have their own budget after the existing jobs. No changes to the 24-job queue or seven-proposal policy are required.

Use the matched fixed and fusion archives from the combined handoff from the beginning of the session. Verify both checksums and extract to separate fresh source and builds directories using the overnight runbook. Verify the extracted payload before generating files. The control in the builds directory must match the raw fixed proof-v2 results. Preserve the baseline gates, prior Fusion A comparison, authenticated accuracy checks and isolated caches. Older exports and the original December archive have different build identities.

In the source directory, set absolute paths for `INKLING2_MINI_CHECKPOINT`, `INKLING2_DSPARK_CHECKPOINT`, `CDNA2_NATIVE_INPUTS`, `CDNA2_VERIFIER_CONTROLS` (the original raw 18-gate directory), `FUSION_BUILDS` and a new private `VERIFIER_RESULTS` outside the source. The controller uses the pinned stock image with no container network. It starts no machines. Device commands require `--execute`. Drop that flag for dry plans. The `select` step always runs locally and writes isolated candidate wheels.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/tests" PYTHONDONTWRITEBYTECODE=1
export CDNA2_VERIFIER_CONTROLS="$DSPARK_CONTROLS"
export VERIFIER_RESULTS="$base/verifier-results"
python3 -B -m scripts.verifier_round routes "$FUSION_BUILDS" "$VERIFIER_RESULTS" --execute
python3 -B -m scripts.verifier_round components "$FUSION_BUILDS" "$VERIFIER_RESULTS" --execute
python3 -B -m scripts.verifier_round select "$FUSION_BUILDS" "$VERIFIER_RESULTS"
```

1. **Routes** runs two dedicated untimed graph engines. The [worker](cdna2/verifier_routes.py) copies IDs into a persistent buffer before alignment. It drains outside the replay and clears between calls. Every measured full call must account for all 48 visits. The analyser joins worker order and scheduler returns, includes rejected proposals and excludes partial, mixed, padded, terminal and retired calls from weighting. It persists per-visit histograms without expert IDs. Raw stream evidence remains private.
2. **Components** checks both projections across 2,304 columns on Mini weights with synthetic routes and prequantised activations. The [expert screen](cdna2/verifier_device.py) measures one alignment or plan plus W13 and W2, excluding gating, quantisation and combination. Compare `packed_w13` and `packed_w2` separately against control, `plan` against control, and `thin` and `thin64` against plan. Inspect the [BF16 launch sweep](cdna2/linear_timing.py) at both widths, 11 shapes each. Require changed and restored inputs and bit equality. An invalid reference, route plan or incomplete run stops the study. A mismatching candidate cannot win.
3. **Selection** reconstructs the evidence, verifies provenance and generates `selection.json`. The [selector](scripts/verifier_select.py) uses a provisional 3% median time saving and at least 10 wins in 15 rotations. Each live expert histogram votes for the closest of five synthetic patterns by the absolute difference in assigned rows per bin. These votes weight the median times and wins. Reject any expert arm slower than 1.03 times control on any pattern, or rejected on a single pattern. This approximation needs application confirmation. Linear launches are selected independently per width and shape. Missing winners fall back to the measured control. Published choices are limited to the measured inventory.

### Application comparisons

Run only variants printed by `select`. Prioritise `expert` and `linear` separately. If both qualify, screen `both`. Compare `A-expert`, `A-linear` or `A-both` against A after its own gates pass. Use the original control as an additional baseline for the best combined candidate. The following examples assume those candidates exist.

```bash
python3 -B -m scripts.verifier_round compare "$FUSION_BUILDS" "$VERIFIER_RESULTS" --variant expert --execute
python3 -B -m scripts.verifier_round compare "$FUSION_BUILDS" "$VERIFIER_RESULTS" --variant linear --execute
python3 -B -m scripts.verifier_round compare "$FUSION_BUILDS" "$VERIFIER_RESULTS" --variant both --execute
python3 -B -m scripts.verifier_round compare "$FUSION_BUILDS" "$VERIFIER_RESULTS" --variant A-both --against A --execute
```

Each command defaults to eight starts, control → candidate → candidate → control at one client then two clients. Use `--clients 1` or `--clients 2` for four starts within the available window. Three repeats give 72 paired requests per client count. Use `--repeats 5` for fresh confirmation. Stop before the time reserve. Repeating a command verifies completed legs and reuses them. Preserve any incomplete directory separately before retrying that leg. Use a fresh copy of the builds and a fresh output directory for changed component results.

The [candidate builder](scripts/verifier_stage.py) reconstructs each wheel, RECORD and installed site. The [target guard](cdna2/verifier_dispatch.py) requires explicit enablement, TP1 DSpark, cache off, FULL decode and matching attention metadata. Eager, prefill and draft paths use their existing launches. The [application verifier](scripts/verifier_study.py) checks captured launch keys and replay evidence independently. A missing launch, reused engine, changed output, stop or recovery failure blocks the comparison. Review the per-batch IDs and stops privately. The comparison records caps, counters by position, TTFT, total latency, decode and aggregate throughput and sampled peak HBM. Ratios divide candidate by control. Lower is better for latency and memory.

These are graph-only diagnostic comparisons. A selected shape or a positive timing ratio alone does not establish independent accuracy or a production gain. Repeat the [release gates](TESTING.md) on any proposed serving build. Keep gamma before the W2 input rounding and preserve routing, rejection and KV ownership.
