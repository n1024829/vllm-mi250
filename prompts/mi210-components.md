# Small and Ergo checks after Mini

**18 December 2026 · Offline handoff.** Run these four jobs on the same MI210 after the [Mini study](../MINI-STUDY.md) completes. This plan grants no permission to start or extend a rental. The component results cannot change Mini's winner or qualify a model for serving.

## Scope and time

Allow **35 minutes** including container setup and collection. The four job limits total 30 minutes. These are planning limits. No timing for the combined run is available yet.

| Order | Job | Device evidence | Limit |
|---|---|---|---:|
| 1 | Inkling 2 Small NVFP4 | 35 grouped checks, 84 layer 0 checkpoint rows, W13 and W2 with control, direct, lookup and packed kernels | 8 min |
| 2 | Inkling 2 Small MXFP8 | 35 grouped checks, 42 layer 40 checkpoint rows, W13 and W2 with control, direct and lookup kernels | 8 min |
| 3 | Amazon Ergo MXFP4 | 65 grouped checks, 48 layer 1 checkpoint rows, routed up and down with control, direct and lookup kernels | 8 min |
| 4 | Tiny Ergo ordered arithmetic | Compare ten stages on the [saved mismatch cases and holdouts](../ERGO-EXACT.md) | 6 min |

The [grouped controls](../cdna2/expert_gpu.py) exercise routing, activation and combination using a narrow fixture and full-width synthetic cases with 1, 2, 4 and 16 tokens. The [checkpoint probe](../cdna2/components.py) tests four input coordinates per expert-zero row, including a scale boundary. The [packed comparison](../cdna2/packed_probe.py) uses two tokens, reversed routes and eight compacted experts with sparse synthetic weights. Require zero numerical differences for every projection. Keep each source of evidence separate.

The [Tiny Ergo replay](../scripts/mi210/component_tiny.py) uses the earlier seven cases and twelve held-out cases. It feeds the saved inputs, weights, routes and gains through the corrected routed and shared branches and RMS merge. Require all 676,096 BF16 words to match bitwise, and exactly 16,460 changed final values when the gains are reversed. Record first differing coordinates at each affected stage. Passing this replay covers the 139 selected rows at width 128. Full-width trained Ergo and Small TP8 with real collectives remain separate work. Report kernel timings only as diagnostics. Neither model has a tokens/s result here.

## Verified inputs

| Local file or directory | Verification |
|---|---|
| [Companion archive](../runs/initial-components-1218/release/components.zip) | SHA-256 `483c2a56f636c9d6a2312ea0ca7c536dd9ae0fde7fb6b212df09d74ca355d95a` |
| Stock site inside the archive | Site hash `037518ec80ca1858889817eaaaf867ee1695e09fefbaf26b7db8c7b58ce6a679` |
| [Official prefixes](../staging/official-prefixes) | The [sample checker](../cdna2/sample_checks.py) verifies the manifest, each file and the scalar probe fingerprints against the locks. The reserved sample size is 2,290,984 bytes. |
| [Tiny Ergo rows](../runs/tiny-ergo-numerics-20261214/verified/rows.npz) | SHA-256 `eace25c87dd7a83098986b215db17e8a959f66f7c68f81795a70a326c7039a0b` |

Keep the two data inputs private and outside the archive. The package contains code and the verified stock wheel and site. The [desktop rehearsal](../runs/initial-components-1218/release/rehearsal/summary.json) checked the scalar samples, all six full-width sparse CPU projections and the ordered Tiny Ergo CPU path. GPU dispatch, device rounding and kernel timings remain unmeasured.

## Rehearse from an extraction

From a checkout with the local artifacts, use a fresh destination and the recorded digest. The extracted stock site supplies the Python modules. The rehearsal uses CPU PyTorch and makes no provider requests.

~~~powershell
$root = $PWD.Path
$zip = "$root/runs/initial-components-1218/release/components.zip"
$work = "$root/runs/components-recheck"
if ((Get-FileHash -LiteralPath $zip).Hash -ne '483c2a56f636c9d6a2312ea0ca7c536dd9ae0fde7fb6b212df09d74ca355d95a') { throw "Changed archive" }
if (Test-Path -LiteralPath $work) { throw "Choose a fresh destination" }
& "$root/.venv/Scripts/python.exe" -B -m zipfile -e $zip "$work/checkout"
if ($LASTEXITCODE) { throw "Extraction failed" }
$oldPath = $env:PYTHONPATH
Push-Location "$work/checkout"
try {
    $env:PYTHONPATH = "$PWD/stock/site"
    & "$root/staging/dflash-cpu/Scripts/python.exe" -B -m scripts.mi210.component_study rehearse "$root/staging/official-prefixes" "$root/runs/tiny-ergo-numerics-20261214/verified/rows.npz" "$work/evidence"
    if ($LASTEXITCODE) { throw "Rehearsal failed" }
} finally {
    $env:PYTHONPATH = $oldPath
    Pop-Location
}
~~~

For a rebuild, use `python -B -m cdna2.stage --profile stock --offline --output runs/components-rebuild/stock` followed by `python -B -m scripts.mi210.component_study freeze runs/components-rebuild/stock runs/components-rebuild/release`. Review any changed digest before use.

## In a separately authorised session

1. Keep the [session protections](mi210-next.md) and the earliest authorised end. First verify Mini's full evidence with `scripts.mini_study.audit(out)` in the original extraction. Obtain the SHA-256 of that audited summary. Require a completed device study including BF16 256K. If Mini stopped early, preserve its evidence and skip the addition. Confirm the Mini container exited and the MI210 is healthy and idle.
2. Verify the companion ZIP against the recorded digest before extraction. Under the same supervisor lock, start a fresh network-disabled container from the [pinned stock image](../cdna2/data/runtime.lock.json). Mount the clean extraction read-only at `/study`, the official prefixes read-only at `/samples`, the Tiny archive read-only at `/tiny/rows.npz` and the audited Mini summary read-only at `/mini/summary.json`. Use fresh writable results and compiler caches outside the extraction. Do not mount full models or drafts.
3. Set the working directory to `/study`, `PYTHONPATH=/study/stock/site`, `PYTHONDONTWRITEBYTECODE=1`, `ROCR_VISIBLE_DEVICES=0`, `HF_HUB_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1` and `VLLM_ROCM_USE_AITER=0`. Pass the same session end as UTC epoch seconds and the audited digest. Enforce the earlier of 35 minutes from component setup and the start of the final 75-minute reserve externally. The Python timer alone cannot stop a stalled device.

~~~bash
python3 -B -m scripts.mi210.component_study device /results/components \
  --end "$END_EPOCH" --mini /mini/summary.json --summary-sha256 "$MINI_SUMMARY_SHA256"
~~~

4. The [runner](../scripts/mi210/component_study.py) admits each job only if its full limit fits before the reserve. Numerical failures retain evidence and allow independent jobs. A timeout or runtime failure stops the extension. Treat a nonzero exit, a skipped job or missing evidence as incomplete. Never retry by extending the session.
5. Check the summary and job files with `scripts.mi210.component_study.audit(Path("/results/components"))`. Review the compact summary and its sidecar for collection. Keep fixtures, raw measurements and private failure logs on the retained disk. Confirm provider shutdown as in the parent plan.
