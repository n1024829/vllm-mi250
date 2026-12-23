# Reproducing the open qualification work · 22 December 2026

This is a 22 December snapshot. Several code PRs listed below have since merged; for new work use the merged commits or current `main`. The historical pins remain here to reproduce the original qualification.

The [CPU fixtures](../../tests/fixtures/nano-4k) supply the inputs that previously lived under `runs/overnight1218` and `runs/nano4k`. They cover the five public prompts in [nano_full.py](../../src/vllm_cdna2/models/mistral5_nano/nano_full.py). The original 40 decisions and extended 320 decisions are separate checks. The 4,088 + 8 boundary still needs its own device checks. Keep checkpoints, raw traces, private controllers, wheels and generated reports outside Git.

## Select the code under test

Use separate clean checkouts for the selected work and this guide. The table below pins the historical versions checked here, not current PR heads. #1, #4, #5 and #6 have since merged as `f022e01`, `97461da`, `5e1a8f8` and `93c9ea1`; new runs should use the merged commits or current `main`. For an open PR, fetch `refs/pull/$PR/head` and review any move before reusing an input. Use the [crosswalk](2026-12-22-pr-crosswalk.md) to interpret earlier reports.

| Work | Historical code snapshot | Additional input or limitation |
| --- | --- | --- |
| [#1](https://github.com/n1024829/vllm-mi250/tree/83e2893ba86bc2c11aadec604d26162409b9d909) | Mini profile selection and teacher tile | Use the diagnostic script from #2 with the #1 wheel and locked Mini target. No draft weights. |
| [#2](https://github.com/n1024829/vllm-mi250/tree/cd1f0f3a754d14cae91eeb1a535efadb54e18daf) | Nano convolution/SiLU, gated RMS, softmax and wave64 | All four paths are in this checkout. Use its own wheel and the Nano fixtures below. |
| [#3](https://github.com/n1024829/vllm-mi250/tree/e4e81ce9a85a232725651b8f3c6f83193a6f526e) | Nano writer fusion and C4 | Generate the writer report on #3. The standard 4K launcher disables fusion and C4. |
| [M2.20](https://github.com/n1024829/vllm-mi250/tree/f8e73491f7b4818179c58d32e8e3914a976b950d) | Nano search | CPU only. Generates the exact input to M2.23. |
| [M2.23](https://github.com/n1024829/vllm-mi250/tree/25bf7b3ef1e4069ff0640e8c20f7c076cda95f17) | Nano finalist driver | Use M2.20 for report generation and M2.23 for kit preparation. Synthetic inputs only. |
| [M2.17](https://github.com/n1024829/vllm-mi250/tree/413b7437f8e02425bc64d3a07881ec1f7638303c) | Petit study | Documentation only. Local exploratory scans and raw route traces are unnecessary for the #4 screen. |
| [#4](https://github.com/n1024829/vllm-mi250/tree/2879bf6e8187535135719213ff9a413491a99bf3) | Nano tiled weights and projections | Includes the synthetic runner and the [single-die results](https://github.com/n1024829/vllm-mi250/blob/2879bf6e8187535135719213ff9a413491a99bf3/docs/research/2026-12-21-nano-petit-layout.md). |
| [#5](https://github.com/n1024829/vllm-mi250/tree/0479c50f646fee77559625f1e2ffd327f94e0871) | Projection benchmark | Use the script with a model branch as described below. |
| [M1.4](https://github.com/n1024829/vllm-mi250/tree/ff86773100bc0a5447df7427371fb0d8b62aa466) | Mini grouped reader | Probe and helpers only. Serving loader integration remains open. |
| [#6](https://github.com/n1024829/vllm-mi250/tree/5c71099a94c61e18e6c6927b422b8be5c03beb07) | Nano adaptive execution | Includes #4. Use #5 for the projection screen. |

Use the [pinned runtime](../../src/vllm_cdna2/data/runtime.lock.json). In each selected checkout build a single wheel into a fresh directory with `uv build --wheel --out-dir "$DIST"`. Install it in a fresh environment with `python -m pip install --no-deps --no-index --force-reinstall "$DIST"/*.whl`. Record the full commit, image and wheel SHA256. Use the matching checkout for scripts and tests. Rebuilt wheels may have different hashes. Verify the new manifest independently before use.

## Prepare Nano 4K offline

Set `SUPPORT` to the absolute path of the checkout containing this guide. Set `MODEL` to a dedicated directory containing the seven regular files listed under `files` in [nano-plan.json](../../tests/fixtures/nano-4k/nano-plan.json), from `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`. Stage them through your own authorised model access. No extra files except the generated config. Use a new path for `KIT`. Run from the selected PR checkout with the corresponding wheel installed.

~~~sh
set -eu
F="$SUPPORT/tests/fixtures/nano-4k"
M=vllm_cdna2.models.mistral5_nano
python "$SUPPORT/scripts/nano_inputs.py" --model "$MODEL"
python -m "$M.run_4k" prepare "$MODEL" "$KIT" \
  "$F/nano-plan.json" "$F/original.json" "$F/reference.json" "$DIST"/*.whl \
  docs/research/2026-12-19-mi210-records/nano.json
~~~

The helper verifies the plan, CPU references, generator hash and archived token digests. Without `--model` it only checks fixtures. With it, the helper writes the missing config using the exact CRLF serialization required by the plan and rejects a conflicting file. The original summary retains historical file stamps to preserve its sealed digest. The separate prepare step hashes the staged checkpoint and checks the installed wheel. Keep the printed manifest SHA256. On the Docker host run `bash "$KIT/nano-4k.sh" check "$MODEL" "$KIT" "$MANIFEST_SHA256"` without devices.

## Rebuild the search reports offline

In a CPU-only pinned container set `VLLM_TARGET_DEVICE=cpu`, `VLLM_CDNA2_ENABLE=0` and `ATEN_CPU_CAPABILITY=avx2`. Use absolute external paths for reports. Run each section in its own matching checkout and environment.

~~~sh
# #3
python -m vllm_cdna2.models.mistral5_nano.offline_search --verify > "$WRITERS"
sha256sum "$WRITERS"

# M2.20
python -m vllm_cdna2.models.mistral5_nano.kernel_search --verify --radeon --limit 12 > "$REPORT"
sha256sum "$REPORT"

# M2.23 with a new KIT and the M2.23 wheel
python -m vllm_cdna2.models.mistral5_nano.run_finalists prepare --kit "$KIT" \
  --wheel "$DIST"/*.whl --report "$REPORT" --commit "$(git rev-parse HEAD)"
~~~

For the pinned revisions the writer JSON SHA256 is `f3cfdff0f976e2608907209e74882195ecaa8225e123b364deabee99fa6a3d78`. Earlier writer reports have different source fingerprints. The M2.20 JSON SHA256 is `372a8c14088bc8d417f01987ef5fb1e060e3816e304c32e39340103d10044979`. The M2.23 runner checks the canonical JSON digest and shared sources. A different shortlist requires review.

## Run individual probes

Follow the [GPU access rules](../../CONTRIBUTING.md#gpu-access) and the selected PR's admission gates. These commands are for separate supervised processes inside the pinned runtime with one assigned device. Keep the process offline, disable the plugin for standalone probes with `VLLM_CDNA2_ENABLE=0`, set `HF_HUB_OFFLINE=1`, clear CPU-only overrides and keep Triton interpretation off. Supply absolute paths. Use a new output for each job. Set `END` to a future Unix time within the stated window and the allocation. Verify output status, dispatch, parity and rollback before timing. The local rental queue and its private credentials are unnecessary for individual probes.

~~~sh
# #1 installed, DRIVER points to the #2 checkout. MI210, up to 60 minutes.
# MINI is thinkingmachines/Inkling-2-Mini, revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9.
MINI_SESSION_ID="$(basename "$OUT")" python "$DRIVER/scripts/mi210_mini_diagnostic.py" \
  --approved-mini-diagnostic --teacher-tile --checkpoint "$MINI" --output "$OUT" --work-end "$END"

# #2, MI210, up to ten minutes per case. Repeat with graph separately.
python scripts/mi210_nano_diagnostics.py --approved-synthetic --case prefill \
  --wheel "$WHEEL" --sha256 "$WHEEL_SHA256" --stop-epoch "$END"

# #3, MI210, up to ten minutes. Hold until combined 4K, C4 capacity,
# headroom and an unfused four-slot control have passed.
python scripts/mi210_nano_writers.py --approved-synthetic --screen "$WRITERS" \
  --wheel "$WHEEL" --sha256 "$WHEEL_SHA256" --stop-epoch "$END"

# M2.23, MI210, 45-minute limit
python -m vllm_cdna2.models.mistral5_nano.run_finalists run --approved-mi210 \
  --kit "$KIT" --sha256 "$MANIFEST_SHA256" --out "$OUT"

# #4, one gfx90a die, 30-minute estimate. OUT is a file.
python scripts/mi210_nano_petit.py --approved-mi210 --out "$OUT" --stop-epoch "$END"
~~~

For #2 model runs use its Docker launcher after synthetic prefill. Set `CAMPAIGN` to one of `qualify-conv`, `qualify-rms`, `qualify-softmax` or `qualify-wave`. Allow 90–120 minutes per campaign. Run `qualify-stack` only after convolution, RMS and wave64 pass individually on the same build. Softmax stays separate.

~~~sh
bash "$KIT/nano-4k.sh" approved-performance "$MODEL" "$KIT" "$MANIFEST_SHA256" \
  "$EVIDENCE" "$RUN_ID" "$END" "$CAMPAIGN"
~~~

For #5 use the M1.4 or #6 checkout, installed model wheel and corresponding test helpers. In a clean temporary checkout export only the published driver. Record both SHAs. Set `MODEL_NAME` to `mini` or `nano`. Compile offline first. Bench requires an allocated Slurm gfx90a device.

~~~sh
set -eu
git fetch origin 0479c50f646fee77559625f1e2ffd327f94e0871
test "$(git rev-parse FETCH_HEAD)" = 0479c50f646fee77559625f1e2ffd327f94e0871
test ! -e scripts/expert_screen.py
git show FETCH_HEAD:scripts/expert_screen.py > scripts/expert_screen.py
python -m scripts.expert_screen "$MODEL_NAME" --mode compile
# Separate device step after admission
python -m scripts.expert_screen "$MODEL_NAME" --mode bench
~~~

These component tests cannot establish full serving parity. A default 4K run alone gives a control. #1, #4, #5 and #6 have since merged; for any remaining open work, require the workload checks, both launch orders and rollback before review.
