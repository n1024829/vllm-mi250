# Optional MI210 comparison of Mini's packed expert loaders

**Status on 16 December 2026.** Prepared and rehearsed on CPU. No hardware result, rental or activation of a serving path. The [offline study](../EXPERT-FEEDBACK.md) explains the selection. The [main GPU handoff](mi210-prefetch.md) owns the scheduled work.

## Admission

Keep the sealed queue and its source intact. Use this package in a separate directory on a separately admitted, idle 64 GiB MI210. Give the scheduled work priority, including the fixed passes, both route captures, verifier, one- and two-client decisions and independent `packed16` and `exact16` checks. This diagnostic has no job in either queue. A failure here cannot block an application comparison. If an existing session is used, require its fixed gates, sufficient unallocated time after scheduled work, the existing 90-second admission margin and the full 75-minute export and shutdown reserve. Otherwise defer. Allow 15 minutes for one comparison as a planning estimate. A trace needs separate time. Keep the original hard stop.

Use the same local Mini revision, a digest-pinned stock image already on the host and an idle first GPU. Preserve the controller, site and wheel shipped together. A wheel from a different checkout can pass the grouped-kernel hash while failing the controller check. Do not replace files in the active build. This component starts no server and uses no prompts, draft or remote download.

## Rehearsed package

The [archive](../runs/feedback-1216/bundle/expert-loaders.tar.gz), [checksum](../runs/feedback-1216/bundle/expert-loaders.tar.gz.sha256), [frozen plan](../runs/feedback-1216/bundle/plan.json) and [offline evidence](../runs/feedback-1216/bundle/rehearsal.json) are local artifacts. Archive SHA-256 is `59f0bdb0d3852817174b0039d6fb0e0af26d747c13ee978a229964d317a97f41`. The plan SHA-256 is `f03baf744849a51bb4970b62afe6a872b84aa39987997977f11fcc163d825f8e`. Both builds produced the same archive bytes. The archive contains the component, controller, wheel, matching site, hashes and plan. Supply the checkpoint independently.

From the directory containing this archive and its checksum, check the published digest before extraction. Use a fresh destination. These commands have no device dependency.

```bash
set -euo pipefail
echo '59f0bdb0d3852817174b0039d6fb0e0af26d747c13ee978a229964d317a97f41  expert-loaders.tar.gz' | sha256sum -c -
sha256sum -c expert-loaders.tar.gz.sha256
mkdir expert-only
tar -xzf expert-loaders.tar.gz -C expert-only
cd expert-only
python3 -B -E -m scripts.expert_trial plan control/site checked.json
cmp plan.json checked.json
bash -n scripts/expert-loaders.sh
```

The plan describes CPU preparation and always has `execution_authorized=false`. After independent admission, run from the same directory with `INKLING2_MINI_CHECKPOINT` set to an absolute path outside the extraction. Use the external session supervisor and watchdog. The wrapper itself only launches the container.

```bash
bash scripts/expert-loaders.sh --execute control "$INKLING2_MINI_CHECKPOINT" measurement
python3 -B -E -m scripts.expert_trial verify control/site measurement/loaders/summary.json
```

The separate optional trace uses a new directory. Append only hardware counters confirmed available on this device after `--capture`. Retain the raw trace for inspection. The verifier checks the numerical report and the absence of timings. Inspect the profiler CSV independently for symbols, launches, counter availability and multiplexing.

```bash
bash scripts/expert-loaders.sh --execute control "$INKLING2_MINI_CHECKPOINT" trace --capture
python3 -B -E -m scripts.expert_trial verify control/site trace/loaders/summary.json --capture
```

## Evidence to retain

1. Require a matching Mini shard, exact staged source, labelled kernel identities, wave64 gfx90a, denormal mode 3 and distinct grouped machine code. A changed compiler or unexpected bank must stop the comparison. Preserve stderr and partial evidence on failure.
2. Run all 65,536 code/scale pairs for each format. Use control for out-of-domain scales and MXFP8 NaNs. On real weights, compare every device control operand to the [CPU digests](../scripts/expert-operands.json) and compare each candidate word with control. The 16 W13/W2 banks from layers 0–3 and 20–23 contain 8,153,726,976 operands before outer factors. No per-token range scan is timed.
3. Compare every BF16 word to the staged `project` call at 2,304 columns. Require 28 cases × four layers × original, changed and restored routes. The 8, 64 and 128 routed rows correspond to 1, 8 and 16 tokens. Test repeated, skewed and dispersed experts at the two larger widths. All active arms must match signed zeros. A changed route must change the result and restoration must recover the exact hash.
4. Finish all correctness checks before timing. Compare `normal` with NVFP4 control at every width and with `packed16` at 64/128. Compare `trunc_signed` with MXFP8 control at every width. Use identical bank sequences in each pair. Retain 80 comparisons split by fixed versus rotating banks, four warmups per arm and 20 alternating blocks of ten launches per arm. Activation quantisation, planning, transfer, hashing and inspection are outside the event interval.
5. Report raw milliseconds, median paired baseline/candidate ratio, median absolute deviation and each launch order separately by projection, format, shape and route. Ratios above one favour the candidate. Check cold and steady behaviour separately if needed. Fixed and rotating runs alone cannot establish HBM traffic or application speed. Keep all [application, correctness and scoring gates](../TESTING.md). Never select a serving loader from this report alone.

## Rebuild on CPU

Use the [offline commands](../EXPERT-FEEDBACK.md#reproduce-offline) to regenerate compiler and interpreter reports. In PowerShell, use a fresh directory and the same checkout throughout. Recheck the independent CPU fingerprints before bundling.

```powershell
$env:PYTHONPATH = "$PWD"
$env:UV_OFFLINE = $env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
$r = "runs/feedback-repeat"
$ctl = ".venv/Scripts/python.exe"
& staging/dflash-cpu/Scripts/python.exe -B -m scripts.expert_operands staging/mini-fcd43a4 "$r/operands.json"
if ($LASTEXITCODE -or (Get-FileHash "$r/operands.json").Hash -ne (Get-FileHash scripts/expert-operands.json).Hash) { throw "CPU operand mismatch" }
& $ctl -B -m cdna2.stage --offline --profile mini-parity --output "$r/control"
if ($LASTEXITCODE) { throw "Build failed" }
& $ctl -B -m scripts.expert_bundle "$r/control" "$r/tune-c/report.json" "$r/tune-i/report.json" "$r/bundle"
if ($LASTEXITCODE) { throw "Bundle failed" }
```

A new controller or package changes its identity. Review the new hashes and rehearse the new archive before a subsequent run. The published digests above apply only to this extraction.
