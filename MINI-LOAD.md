# Mini throughput and prefill · CPU preparation, 18 December 2026

**Update after the 18 December device study.** Both orders of the integrated prefill comparison and the four-client greedy wave64 controls have run. The [follow-up](MINI-CHUNKS.md) covers the 768 regression and separates cold fill from shared turns. The original load plan below preserves the earlier scope. Grouped versus refill, wide and direct-four versus the current packed control remain unpaired on device.


**First measure the packed BF16 control at one, two and four concurrent clients on the same server.** The [earlier packed two-client experiment](runs/wiline-mi210-20261216T195200Z-seven/app-analysis/packed/report.md) had 988 one-request and 659 two-request target graph replays across its two candidate launches. Those counts include the ends of batches. They measure calls, not time. The [18 December four-client result](README.md#mini-with-sampling-at-4k) used a different target sampling policy and stopped before the timed shared 256K turns.

This is a separate experiment for a future authorised MI210 session. Keep the [retained trace, boundary and accuracy diagnostics](runs/cpu18/HANDOFF.md) first. This package does not repair the 256K failure or qualify any dependent jobs. No serving defaults change.

## What the CPU replay tells us

The [width replay](scripts/mini_width_replay.py) ran both draft depths against 874 saved positions from ten development responses. All 60 spot checks agreed with single-anchor and independent draft predictions. Direct four changed the first four proposals on 281 positions. The [simulation](scripts/mini_load.py) advances through each fixed target continuation by the accepted prefix and one correction or bonus, truncated at the end. Both scheduling policies see the same 1,000 shuffled orders with seed 181218.

| Draft | Clients | Median rounds, wait for group → refill | Median share of rounds with all slots active |
|---|---:|---:|---:|
| Seven | 1 | 282 → 282 | 100% → 100% |
| Seven | 2 | 183 → 149 | 54.1% → 89.3% |
| Seven | 4 | 135 → 85 | 25.2% → 67.8% |
| Four | 1 | 311 → 311 | 100% → 100% |
| Four | 2 | 198 → 164 | 57.1% → 89.6% |
| Four | 4 | 142 → 93 | 28.7% → 70.1% |

The model assumes equal-duration rounds, immediate replacement and no prefill, queue, memory or host cost. Four proposals require 1,555 verifier rows versus 2,256 with seven, but need more rounds. Only hardware can settle throughput and latency. See [private replay](runs/mini-load-1218/depth.json) and [work counts](runs/mini-load-1218/release/depth-work.json).

## Offline verification

The [gfx90a compile](runs/mini-load-1218/full/compile/summary.json) produced 12 projection objects with matrix instructions and no scratch spills. The [interpreter](runs/mini-load-1218/full/replay/summary.json) checked 20 cases against an independent gather, weight decoder and ordered accumulation. All 869,376 BF16 output words matched. The inputs used real checkpoint weights, synthetic activations and selected output tiles of 32 or 64 columns. W13 used all 2,304 reduction elements and W2 used all 1,152, including the 256- and 512-token prefill cases. Hardware rounding, all-column parity and actual speed remain open.

The [private release](runs/mini-load-1218/release/mini-load.zip) contains the code and isolated wheels. Keep the [archive checksum](runs/mini-load-1218/release/mini-load.zip.sha256) and [manifest checksum](runs/mini-load-1218/release/manifest.sha256) separately. The [clean rehearsal](runs/mini-load-1218/check-release/evidence/rehearsal.json) uses six threaded queue checks and 17 synthetic evidence cases. The earlier BF16 and dual-cache study plans still passed their 7 and 15 synthetic branches and rejected all seven injected faults each.

## Device questions and controls

| Arm | What changes | What to check |
|---|---|---|
| bf16 | Packed NVFP4 W13 and W2, seven greedy draft proposals, BF16 KV, TP1, graph decode and 4K context | Establish the same-build load curve. Run a separate temperature 1 curve to put the previous sampled result in context. |
| bf16 with grouped enabled | Wait for every client in each group to finish before issuing the next group | Compare this control directly with the regular bf16 launch at identical greedy settings. Use whole-run aggregate rates to quantify the scheduling effect. |
| wide | Output tile width rises from 32 to 64 columns for NVFP4 projections only at 24 and 32 verifier rows | Compare C4 against bf16. Treat C1 and C2 as controls. Inspect live graph counts and worker dispatch. |
| direct4 | Generate and verify four proposals, with packed verifier widths 5, 10, 15 and 20 | Compare with bf16 at all loads. Record acceptance by position, emitted tokens per step and memory. |
| prefill-control | Packed seven with an 8,704-token window and 512-token chunk budget | Measure a single client's 512, 768, 1,024, 4,096 and 8,192 fresh input tokens, each with 32 forced outputs. |
| prefill | Same long-prompt control with paired expert tiles at 512 tokens and at 256 for MXFP8. At 256 NVFP4 uses the integer decoder and lookahead. | The 768 prompt exercises a 256-token tail. Require both formats and shapes to dispatch and all greedy outputs to match. Check server prefill, client first token and decode separately. |
| bf16 with profile enabled | Dedicated untimed one- and four-client 64-input, 64-output captures | Confirm packed graph launches. Review kernel totals, overlap and gaps. Kernel names give approximate attribution, and the trace includes prompt processing. |

The prefill experiment targets unpadded, single-request chunks with matching layout. Mixed batches and other lengths keep the original path. The short study's three four-client prompt groups total only 164, 167 and 173 input tokens. The scheduler budget stays at 512 and prefix caching stays off throughout.

### Workload and metrics

The [load generator](scripts/mini_load.py) uses one thread per client. A client takes the next request when its stream closes. There is only a starting barrier. Each load has two passes with reversed load order. The seed for prompt index i is the pass seed plus i. The main comparison uses greedy targets and standard rejection. Sampled curves are reported separately.

- Each pass and load runs 16 fixed requests with 1,024 input and 256 forced output tokens. It separately runs the 12 native prompts with their natural stops and original caps. This gives 168 measured requests per regular launch. A prefill launch measures three passes over five lengths. Startup, recovery, a four-to-one shrinking graph check and warmups are outside timing.
- Aggregate throughput divides all output tokens by wall time from first submission to final closure. Refill throughput counts tokens in actual stream events strictly after the last first token of the initial wave and before the final request starts. It excludes the start and final drain. Report both values. A finite queue is a throughput probe, not a sustained service qualification.
- The fraction of wall time with N outstanding requests differs from the fraction with N clients between their first and last output events. Both distributions are recorded for the refill interval. Also inspect actual live verifier widths. Report median and nearest-rank p95 first-token, total and per-user decode metrics. Small samples make p95 descriptive.
- Reject missing joint decode, barrier-only refills, preemption, premature slot reuse, partial verification, wrong replay, stale streams and invalid counters. Keep capped and completed counts separate. The [report tool](scripts/mini_load_report.py) rejects greedy changes across loads or matched arms. Matching output IDs does not establish answer quality.
- For candidate comparisons, use a fresh control followed by the candidate at order 0, then candidate followed by control at order 1. Report both orders. Inspect first-token latency and per-user speed before interpreting a throughput improvement. Keep the profile server out of comparisons.

## Reproduce offline

Use a new private directory. The controller needs the cached build dependencies, the draft CPU environment needs PyTorch and safetensors, and Ubuntu needs cached Triton 3.9.0 and NumPy. Keep all private input files, weights, trajectories, captures and logs outside the release. From PowerShell at the project root run

~~~powershell
$r = "runs/mini-load-repeat"
$b = "$r/sites"
$p = ".\.venv\Scripts\python.exe"
$inputs = "runs/cpu18/inputs.private.json"
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
$env:UV_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:ROCR_VISIBLE_DEVICES = ""
$env:CUDA_VISIBLE_DEVICES = ""
& $p -B -m cdna2.stage --offline --profile mini-parity --output "$b/control"
& $p -B -m scripts.mini_dspark_stage $b --create --bf16-only
& $p -B -m scripts.mini_load_sites $b --create
wsl.exe -d Ubuntu -- bash scripts/mini-load-offline.sh "$r/full" $b
& .\staging\dflash-cpu\Scripts\python.exe -B -m scripts.mini_width_replay --checkpoint staging/mini-fcd43a4 --draft staging/dspark-mini-mtp --native runs/mi210-native-20261214/inputs.private.json --target runs/dspark-policy-1215/target --site "$b/direct4/site" --threads 4 --output "$r/depth.json"
& $p -B -m pytest --tier cpu -q -p no:cacheprovider
& .\staging\dflash-cpu\Scripts\python.exe -B -m pytest --tier draft_cpu -q -p no:cacheprovider
& $p -B -m scripts.mini_load_package freeze $r $inputs "$r/release"
~~~

Stop on a nonzero exit. Record the archive and manifest digests independently. With the recorded archive SHA-256 in $archive, use a fresh extraction and recheck all files after the synthetic run.

~~~powershell
& $p -B -m scripts.mini_load_package rehearse "$r/release" $inputs "$r/check" --sha256 $archive
~~~

### Future supervised invocation

No permission to start, transfer, extend or publish accompanies this package. Keep the existing identity, billing, image, telemetry, single-supervisor and independent shutdown checks. Protect the last 75 minutes for collection and shutdown. This experiment uses a conservative **45-minute ceiling per server launch**, including checks and startup. This is a planning limit. Recalculate time before every launch and stop early on failure. The external supervisor must enforce the deadline even if a process stalls.

Verify the archive before extraction. In the pinned offline container, use one MI210, read-only checkout at /study, verified Mini at /model, its separate draft at /mtp, and the private input file at /inputs/inputs.private.json. Use /study as the current directory and PYTHONPATH. Set ROCR_VISIBLE_DEVICES=0 and PYTHONDONTWRITEBYTECODE=1. Use a fresh output directory for each invocation. The supervisor supplies the reviewed manifest digest and absolute UTC deadline in epoch seconds.

~~~python
from pathlib import Path
from scripts.mini_load_device import supervised
supervised(Path("/inputs/inputs.private.json"), Path("/results/baseline-0"),
           end=end_epoch, manifest=manifest, arm="bf16", order=0)
~~~

Use grouped=True for the batch control, sampled=True for the separate temperature 1 baseline or profile=True for a separate profile server. Collect only reviewed compact metrics and checksums. The private streams and pair files include token IDs or fingerprints and must stay on the retained disk. Never execute generated calls. From the verified extraction, compare a single load curve or two matched greedy launches locally.

~~~bash
python3 -B -m scripts.mini_load_report "$MANIFEST" /results/baseline-0
python3 -B -m scripts.mini_load_report "$MANIFEST" /results/grouped-0 /results/baseline-0
python3 -B -m scripts.mini_load_report "$MANIFEST" /results/baseline-0 /results/wide-0
~~~

Verify normal provider shutdown. Keep the 256K study and the Small, Ergo and Nano entry conditions unchanged.
