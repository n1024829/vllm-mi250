# Mini decode on one MI210 with bundled DSpark

**19 December update.** The combined C4 profile accepted an extra fifth proposal and completed 71 steps against the control's 72. The comparison failed. See the [recheck guide](prompts/mi210-recheck.md) for the isolated profile scheduler and new archive. The original release below remains historical evidence.

The goal is **100 output tokens/s for one client on the 12 application prompts**, counting the interval after the first token. The [packed W13 and W2 baseline](MI210-RESULTS-1216.md#application-results) reached 77.93 tokens/s. At unchanged acceptance this needs a 22.07% reduction in time per emitted token, from 12.83 to 10.00 ms. A fixed-output prompt or aggregate throughput across users cannot establish this result.

This CPU study uses the original seven-proposal draft, greedy selection, TP1, BF16 KV, 4K context and packed NVFP4 projections. It changes neither the proposal policy nor the installed plugin. No device result exists for these experiments. The local evidence uses revision `7411b7d` plus the study files. Concurrent changes to the controller during the run were kept separate.

## What to measure

The [wheel builder](scripts/mini100_sites.py) reconstructs and verifies each candidate from the same packed wheel. The original control is `bf16`. Test each change in isolation before interpreting `combined`.

| Trial | Work removed | Main risk |
|---|---|---|
| `epilogue` | Compute capped gate, up and routing product in the packed W13 output tile. Keep the intermediate BF16 rounding and share a 512 KiB activation table constructed with the original device PyTorch operations. Write 1,152 activated values per routed row instead of 2,304 W13 values followed by a separate activation. | More registers and table gathers. Confirm activation rounding, occupancy and W2 inputs on device. |
| `cache` | Convert the recurrent and context projection slices to FP32 once at attachment. Keep the original transposes, addmm operations and all seven state updates. | 15 MiB permanent storage. Rebuild on model load. This trial assumes immutable weights. |
| `pick` | Keep the original BF16 addition and softcap. Replace padding fill, NaN mask, masked copy and greedy argmax with a [two-stage reduction](scripts/mini100_pick.py) over 200,058 valid entries. Store 196 local indices per request and reread only those scores. | Two launches, tiny final reduction, possible latency cost. Test first-index ties and NaNs on device. |

At one full eight-row verification, 64 routed rows × 44 NVFP4 visits × 2,304 BF16 entries gives 12.375 MiB of W13 intermediate results. The fused path writes 6.1875 MiB of activated results and skips the separate activation pass. W2 quantisation, the output sum, MXFP8, router and padding mask stay on the control path. Prefill and unsupported captures fall back through the packed dispatch guard. The cache removes one 768 × 4,608 and seven 768 × 512 FP32 conversion outputs per full round, totalling 24 MiB. These are logical array sizes. Actual HBM traffic, graph execution and latency require measurement.

## CPU evidence

- [Compiler](runs/mini100/check2/compile/summary.json) used cached Triton 3.9.0 targeting HIP gfx90a wave64. Six objects compiled without spills or private scratch. Packed W13 used 78 VGPRs and 33 SGPRs. Fused W13 used 90 and 35, with 4 KiB shared memory and the same FP16 MFMA instruction family. The pinned runtime must compile and check its own objects.
- [Interpreter](runs/mini100/check2/replay/summary.json) compared 10,240 activated BF16 words using real layer-zero W13 weights and synthetic inputs at 8, 16, 24 and 32 rows. The independent reference used increasing-K FP32 accumulation. The 50 greedy reduction rows included ties across tiles, all-NaN and all-negative-infinity valid ranges, invalid high padding, and short final tiles.
- [Bundled head](runs/mini100/head2/summary.json) replayed 874 saved development prefixes across ten prompts and checked 6,118 proposal decisions. The extracted cached methods matched the original context, state and full bias tensors exactly. The original CPU emulation and an independent argmax agreed. This check isolates the cache. It does not run the complete GPU graph or check every proposal through the Triton picker.
- The [full-width replay](runs/mini100/check2/full.json) covered all 72 W13 output tiles of one layer-zero expert with eight routed inputs and poison in untouched rows. All 9,216 activation words, 9,216 W2 input words and eight row maxima matched. The staged two-stage picker matched the reference on ten saved post-softcap score rows from real draft replay, in batches of one through four.
- All five sites passed static checks against the pinned vLLM 0.35.0 source. The six focused CPU test files passed 122 tests. The [CPU rehearsal](scripts/mini100_dry.py) exercises launch arguments and fallback, synthetic request and graph evidence, both comparison orders, altered verifier counts and output divergence.

## Reproduction

Use an unchanged tree and a fresh output root. Check out the recorded base and overlay the Mini 100 study files to reproduce the recorded controller. The controller needs the project test environment, a populated offline uv cache, and the verified local target and original MTP. Use a CPU PyTorch environment for `TORCH_CPU` and cached Linux Triton for the shell commands. The [saved target trajectories](DSPARK-POLICY.md) and the private Mini study input file stay local. Paths below run from the project root.

~~~bash
set -euo pipefail
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
r=runs/mini100-fresh
mkdir "$r"
python -B -m cdna2.stage --offline --profile mini-parity --output "$r/sites/control"
python -B -m scripts.mini_dspark_stage "$r/sites" --create --bf16-only
python -B -m scripts.mini100_sites "$r/sites" --create
for arm in bf16 epilogue cache pick combined; do
    python -B -m cdna2.compat "$VLLM_SOURCE" --site "$r/sites/$arm/site"
done
python -B -m pytest -q --tier cpu -p no:cacheprovider tests/tiers/cpu/test_mini100.py
bash scripts/mini100-offline.sh "$r/sites" "$r/offline" "$MINI_CHECKPOINT"
"$TORCH_CPU" -B -m scripts.mini100_head "$r/sites" "$MINI_CHECKPOINT" "$BUNDLED_MTP" \
    runs/dspark-policy-1215/target "$r/head"
bash scripts/mini100-offline.sh "$r/sites" "$r/offline" "$MINI_CHECKPOINT" "$r/head"
python -B -m scripts.mini100_study freeze "$r/sites" "$r/offline" "$r/head" "$r/release"
python -B -m scripts.mini100_study rehearse "$r/release" "$PRIVATE_INPUTS" "$r/check" \
    "$(cut -d' ' -f1 "$r/release/mini100.zip.sha256")"
~~~

## GPU test order and budget

**D100 is a separate Mini study after the [shared 256K readers](MINI-READERS.md) and [S/T prefill work](MINI-CHUNKS.md#proposed-jobs-no-execution-authority).** Keep the original bundled seven-proposal draft throughout. Use one MI210 and the 4K packed BF16 control in this archive. Leave the other Mini experiments, model transfers and background verification idle during these runs. This plan grants no hardware or spending authority.

**Five profiles, then two finalists.** Start with one `bf16` profile and profile these four builds in order. Use `order=0` and `profile=True` for all five. Inspect the three isolated changes before admitting the combined build.

| Order after control | Profile | Evidence to inspect |
|---|---|---|
| 1 | `epilogue` | Verify W13 activation and quantised W2 input parity. Inspect register pressure, actual dispatch and time spent in the fused kernel. |
| 2 | `cache` | Verify recurrent states and proposal IDs. Check conversion work, peak HBM and time per verification step. |
| 3 | `pick` | Check first-index ties, NaN handling, vocabulary bounds and both reduction kernels. |
| 4 | `combined` | After all three isolated correctness checks pass, confirm the three paths run together with the same greedy outputs and verifier work. |

From the verified extraction run the offline selector with the five profile directories in execution order.

~~~bash
python -B -m scripts.mini100_study shortlist "$manifest" \
    "$profiles/bf16" "$profiles/epilogue" "$profiles/cache" "$profiles/pick" "$profiles/combined"
~~~

The selector checks receipts, build identities, graph replay and matching greedy work at one and four clients. It selects the isolated change with the least one-client GPU kernel time, counting overlapping intervals once. Exact ties use four-client kernel time, then profile order. The second finalist is `combined`. The short profiles include prefill and can misrank application performance. Record the two untimed candidates as unmeasured on the application workload. A failed check stops selection.

Review the returned `timings` and run each of its two blocks separately. Use the same verified archive and fresh unprofiled starts throughout. Never reuse a timed control across blocks.

| Start | Arm | Adapter order |
|---|---|---:|
| 1 | `bf16` | 0 |
| 2 | candidate | 0 |
| 3 | candidate | 1 |
| 4 | `bf16` | 1 |

**Best estimate · 2 h 45 min for 13 starts.** Allow 9 minutes per profile based on [short starts](runs/mi210-combined/pf2/ledger.md) and 15 per application run based on [4K serving](runs/mi210-combined/r1/ledger.md). This saves eight timed starts, about two hours, at the cost of full application results for two isolated changes. The new profiles have no device timing yet.

The [adapter](scripts/mini_load_device.py) still allows 45 minutes per launch. The profile block has a 225-minute ceiling and each finalist needs 180 minutes at that limit, totalling **585 minutes**. Check time remaining after each stage. Add preflight, correctness checks, review, cleanup and the protected 75 minutes separately. Keep each four-start comparison together. Repeat selection on a changed host or runtime.

Stop the affected trial on mismatched intermediates, outputs, stops, proposal counts, missing dispatch or graph fallback. Preserve the failure evidence and exclude that change from combined testing until repaired. Record each launch order separately. Count the milestone only if both candidate starts reach **100 median decode tokens/s** across their 24 single-client application requests and pass parity. Report whether each beats its matched control independently of the absolute milestone.

## Package and measurement procedure

The [two-finalist archive](runs/mini100/release2/mini100.zip) contains the staged wheels, benchmark code and schedule. It excludes weights, private inputs and saved score rows. The [extracted rehearsal](runs/mini100/archive2/evidence/summary.json) checked both profile loads and the 13-start schedule. It also exercised all candidate choices across eight synthetic comparison pairs, 20 dispatch checks, 12 synthetic timing phases and 40 negative cases. Keep the original archive and manifest digests separately.

~~~text
36139cd6199e8eb1058362631afca4a9989eda0b52fa271a5d1ecd261fcecd6d  mini100.zip
333c103559c52170ae569739578fed045cedf5a3d968f46405e0c355dadb05e0  SHA256SUMS
~~~

Use the existing [host checks](REVIEW-RUNBOOK.md#host-preflight) and a separately authorised supervisor. The [study adapter](scripts/mini100_study.py) accepts one launch at a time from a verified extraction with a hard deadline. Keep the private inputs outside the archive. First run the usual correctness and replay checks and compare device intermediates against the control. Take separate untimed profiles using `supervised(..., profile=True)` to confirm actual kernel selection. The profile includes prompt processing, so its totals are diagnostic.

For each finalist call `report(manifest, paths)` with its four unprofiled output directories in execution order. The comparison requires matching prompts, tokens, stops, accepted counts by position and verification steps. Check for eager fallback and invalid padding. Review both directions, peak HBM, first-token and total times, cap counts and the one-, two- and four-client curves. The primary measure is the per-start median of 24 single-client application decode rates. Report fixed and application results separately. The serial pooled round metric divides summed client decode time by the number of verification steps, excluding first-token time and stream closure. It is distinct from the median request rate.

Keep the control if parity fails or gains reverse with order. A positive screen still needs independent accuracy checks and repeat measurements. No serving profile changes automatically.
