# Mini wave64 router comparison on one MI210

The [combined MI210 queue](prompts/mi210-next.md) runs this standalone 4K experiment on the same boot after the 256K and graph review. Use the [combined launcher](runs/mi210-combined/HANDOFF.md) for that session. It supplies the same hard end to both packages, checks each prerequisite and gives each job a fresh container. The standalone commands below describe the equivalent device steps. Never repeat them alongside the supervisor.

## Compiler versions

The offline gfx90a checks use Triton 3.9.0. The pinned ROCm image reports Triton 3.8.0 and package build `3.8.0+git669b31ac.rocm10.1.0`. The device check requires both identifiers before timing or serving, and the microbenchmark records both for review. The original archive checked the desktop version on the GPU and stopped before timing. Use a freshly verified package with the corrected runtime check. Keep the original archive and its checksums for the failed attempt.

## What changes

| Arm | How eight experts are selected from 128 |
| --- | --- |
| bf16 | Current packed Mini wheel. Stable descending argsort, slice, contiguous copy and gather. |
| argmax | A 64-lane wave repeats a leftmost maximum eight times, discarding the winner each time. |
| packed | A 64-lane wave takes eight maxima of integer keys containing the FP32 score rank and reversed expert ID. Signed zeros tie. |

All arms retain BF16 KV, the same packed NVFP4 projections, seven greedy DSpark proposals, standard rejection, greedy targets, one GPU and the same prompt stream. The word packed in the arm name refers to the router key. Neither variant quantises the scores. Each trial changes only two Python modules and the wheel record in a copy of the verified BF16 build. The control wheel is unchanged.

Only the eligible target FULL graph captures at 8, 16, 24 and 32 rows use trial kernels. Keep prefill and draft paths unchanged. Preserve projection order, sigmoid-plus-bias ranking, lower-ID ties, routing captures, log-sigmoid of the original selected logits, softmax, scale of 8 and downstream rounding. Both experiments assume finite FP32 scores. A non-finite policy and broader numerical tests would be needed for production.

## Stage 1 · component timing

Use the pinned image from plan.json with one visible MI210, an offline environment, and the verified extraction at /study mounted read-only. Verify the ZIP digest independently before extraction. From a fresh extraction verify the recorded SHA256SUMS digest and run sha256sum -c SHA256SUMS before invoking any code. Use a fresh writable /results location. The external supervisor supplies MANIFEST (the SHA-256 of SHA256SUMS) and END (absolute UTC epoch seconds). Keep 75 minutes for collection and shutdown. The timer allows 15 minutes for the component step and 45 minutes per subsequent server, including startup checks. Recheck the budget before every process.

~~~bash
cd /study
export PYTHONPATH=/study PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
python3 -B -m scripts.mini_wave64_device micro /results/micro --manifest "$MANIFEST" --end "$END"
python3 -B -m scripts.mini_wave64_report "$MANIFEST" /results/micro
~~~

This step needs no checkpoint or private input file. Check 128 deterministic challenge rows including cutoff ties and signed zeros. Use identical synthetic activations and weights for all arms at 1, 8, 16, 24 and 32 rows. One row is a component diagnostic only. Check exact expert IDs and selected FP32 bits against eager PyTorch. Check the full router weights bit for bit. Repeat with captured graphs, changed inputs and restored inputs.

- Selection timing includes the sort or selection and gather on precomputed scores.
- Router timing adds the staged BF16 gate projection, score calculation and weight normalisation. It ends before expert alignment.
- Timings use GPU events after warmup. Each of 18 rounds visits all arms, covering the six possible orders three times. Each sample times four graph replays of 48 operations, normalised to microseconds per operation. The same tensors are reused, so cache behaviour can differ from model execution. The raw samples stay in micro.json.
- The component speedup is the median of paired control time divided by trial time. Above 1 favours the trial. Stop on errors or mismatches. Shorter component time alone cannot establish a serving improvement.

## Stage 2 · matched application measurements

Use the same image and verified extraction. Additionally mount the verified Mini checkpoint at /model, its separate draft at /mtp, and the existing locked Mini study inputs at /inputs/inputs.private.json, all read-only. Keep the component receipt available. Each command below launches one server, runs the sweep and shuts that server down. Run one at a time under external supervision. Review each result before continuing. For order 0 run bf16, argmax, packed. For order 1 run packed, argmax, bf16. Use a fresh directory for each launch. The example shows the first control.

~~~bash
python3 -B -m scripts.mini_wave64_device bf16 /results/bf16-0 --order 0 \
  --manifest "$MANIFEST" --end "$END" --timing /results/micro --inputs /inputs/inputs.private.json
~~~

Replace the arm, output path and order together. Each launch checks worker identity, recovery, known answer, graph dispatch and shrinking batches. It then measures 168 requests across one, two and four clients, two seeds and two workloads. The fixed set uses 16 requests of 1,024 input and 256 forced output tokens per block. The application set uses 12 native prompts with natural stops. The 4,096-token window has prefix caching disabled and a 512-token chunk budget. Server startup, recovery and warmup are excluded from the timings.

After each complete trio, supply directories in control, argmax, packed order, regardless of launch order.

~~~bash
python3 -B -m scripts.mini_wave64_report "$MANIFEST" /results/micro \
  /results/bf16-0 /results/argmax-0 /results/packed-0
~~~

Repeat for order 1. Keep both reports. Require matching greedy outputs, token counts and finish reasons across arms and concurrency levels. Ratios here use candidate divided by control. Higher throughput and lower time to first token or total latency are favourable. Inspect both seeds, both orders and peak HBM. Dispatch markers show capture eligibility. The paired scheduler and worker observations plus full graph counters check live traffic. Keep private streams, request fingerprints and all raw evidence on the retained disk. Never run generated commands.

## Rebuild and rehearse offline

From a clean source checkout with the cached dependencies, the original private CPU score fixture and the existing private study inputs, use a new work directory. Stop on any failure. The fixture is used only for offline replay. The builder verifies the exact staged wheels, the compiler evidence and 9,856 exact IDs and logits per trial. The ZIP excludes prompts, model files, score fixtures and the 256K diagnostic scripts.

~~~powershell
$r = "runs/wave64-repeat"
$p = ".\.venv\Scripts\python.exe"
$inputs = "runs/cpu18/inputs.private.json"
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
$env:UV_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
& $p -B -m cdna2.stage --offline --profile mini-parity --output "$r/sites/control"
& $p -B -m scripts.mini_dspark_stage "$r/sites" --create --bf16-only
& $p -B -m scripts.mini_wave64_sites "$r/sites" --create
wsl.exe -d Ubuntu -- bash scripts/mini-wave64-offline.sh $r runs/strata-review/rows.npz
& $p -B -m scripts.mini_wave64_package freeze $r $inputs "$r/release"
~~~

Retain the printed ZIP digest independently as $archive and keep the manifest digest separate. Rehearse from a new directory and verify the extraction again after the rehearsal.

~~~powershell
& $p -B -m scripts.mini_wave64_package rehearse "$r/release" $inputs "$r/check" --sha256 $archive
~~~
