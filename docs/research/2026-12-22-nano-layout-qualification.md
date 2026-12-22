# M2.25 · Paired Nano layout qualification · 22 December 2026

**Prepared on CPU. GPU results pending.** The [fixed-layout screen](https://github.com/n1024829/vllm-mi250/blob/83e5db97d0331c3ec211d9659305c30dbe423d77/docs/research/2026-12-21-nano-petit-layout.md) found 2.42× at 512 rows and 0.84× at one row. [Adaptive job 11871](https://github.com/n1024829/vllm-mi250/blob/a9fbd8203a8fe212420f03f57cf8de3de2c9bbc1/docs/research/2026-12-22-nano-adaptive.md) enabled tiles in both arms. This run isolates the layout effect with identical graph and prefill flags. It changes no serving defaults.

## Frozen inputs

Use the published M2.25 draft commit as the driver. Record its full SHA independently as `DRIVER_COMMIT` before staging. Review both PR heads against this table. Stop and prepare new kits if device code, integration or settings change.

| Kit | Source commit | Wheel SHA256 | Manifest SHA256 |
| --- | --- | --- | --- |
| layout · [M2.22](https://github.com/n1024829/vllm-mi250/pull/4) | `83e5db97d0331c3ec211d9659305c30dbe423d77` | `df849e545c992b34fc74b17ee1fa5422b98443cc7fe82aba332bc1c0872e73d4` | `0cbc23a9606c76edc8a62c01f7df26b16bcf1b8ecd9c51b6cf96fee1de90b04f` |
| single · [M2.24](https://github.com/n1024829/vllm-mi250/pull/6) | `a9fbd8203a8fe212420f03f57cf8de3de2c9bbc1` | `3b34e8e36561a06de2ef2a9d11fab9807012cd0c89fef6684bb46816ad3cb625` | `e842e0394e36b202c02abf715eece009feaa9cb546f310f64276d61c0b04a999` |

Both wheels are named `vllm_cdna2-0.2.0-py3-none-any.whl`. Keep the separate directories. The driver installs each offline into its own import path and verifies installed sources. The common block probe must match both commits byte for byte.

- The prepared archive `nano-layout-b7e27e62.tar.gz` has SHA256 `3c1b71084dbf05069e803a7b4fb495eb44147ac51d20b116f32739e9e933fefe`. The separate `bundle.json` digest below binds the probe and both kits. Keep the archive, checkpoint, caches and raw results outside Git.
- Use the [locked image](../../src/vllm_cdna2/data/runtime.lock.json) `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`. Set `SIF` to the prepared Apptainer image and `SIF_SHA256` to its trusted file digest from deployment. The registry digest identifies the base image and cannot verify SIF bytes.
- Stage the seven [Nano files](../../tests/fixtures/nano-4k/nano-plan.json) for `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `734979ee6f2e51b194a223139ce58b00f7a6dde2` using authorised access. Generate or check the eighth file, `config.json`, before mounting the directory read-only. Keep publisher precision and the original tokenizer.

## Stage and preflight on CPU

Use a clean checkout of the driver at its recorded commit. Export absolute paths for `MODEL`, `SIF` and a private writable `SCRATCH` directory. Export `DRIVER_COMMIT` and `SIF_SHA256`. Run the fixture helper with the driver package installed. In a new staging directory outside the checkout, verify and unpack the archive. Set `ARCHIVE` and `STAGE` to the corresponding absolute paths.

~~~bash
set -euo pipefail
python scripts/nano_inputs.py --model "$MODEL"
echo "3c1b71084dbf05069e803a7b4fb495eb44147ac51d20b116f32739e9e933fefe  $ARCHIVE" | sha256sum -c -
test ! -e "$STAGE/bundle"
tar -xzf "$ARCHIVE" -C "$STAGE"
export BUNDLE="$STAGE/bundle"
export BUNDLE_SHA256=b7e27e62796e0cd8de0a304adac7b3e8e349c51f14453650cd5708fd8d0950f9
bash scripts/nano-layout-slurm.sh check
~~~

To rebuild, fetch both pinned Git objects, seed the offline uv build cache and use `python scripts/prepare_nano_layout.py "$MODEL" "$BUNDLE"` with a new output directory. Check the printed digest, both manifests, wheel identities and all four archived token digest groups independently. Record any replacement hashes in the draft and repeat preflight. The [CPU check](../../scripts/nano_layout.py) hides devices and verifies the full checkpoint twice, tokenizer mounts, reference, completion and chat rendering. Require successful exit for both kits.

## One bounded GPU job

Project GPU jobs on the AMD Slurm cluster need no per-run approval. Use one Slurm compute step on **one MI250 gfx90a die, 104 CUs**, TP1, target only, 4,096 context, 512-token chunks. Leave MTP off. Budget **110–165 GPU minutes** based on 36m15s for job 11871 and the extra model loads. Reserve 210 minutes including staging margin. Stop at four hours at the latest. Use local scratch with room for both temporary installs, compilation caches and evidence. Verify the site SIF, binds, available memory and scheduler visibility before proceeding.

From the same clean checkout, pass the exported variables above into the allocated step. Set `RUN_ID` to a unique approved name. Slurm supplies `SLURM_JOB_ID` and `SLURM_JOB_END_TIME`. If the latter is absent, export `STOP_EPOCH` with the allocation end in Unix seconds. Invoke once inside that step.

~~~bash
bash scripts/nano-layout-slurm.sh run
~~~

The [wrapper](../../scripts/nano-layout-slurm.sh) never submits jobs. It preserves assigned visibility. The worker checks the pinned stack and exactly one visible die. The controller reserves five minutes for cleanup, bounds each process and stops on the first failed gate. Preserve partial output on a timeout or mismatch. Restart with a fresh approved run ID after diagnosis.

## Measurements and acceptance

1. Verify each wheel and checkpoint. On each build compare full expert blocks for 1, 17, 504 and 512 rows with two weight seeds and changed routes. Require finite, byte-identical intermediates and outputs, projection counts and restored controls. Then measure five interleaved trials per seed in each order and recheck parity.
2. Use one untiled eager `single` engine for the shared 4K boundary reference. For every comparison enable both `VLLM_CDNA2_NANO_GRAPH_4K` and `VLLM_CDNA2_NANO_PREFILL_4K`. Run fresh engines in order **single-row → single-fixed → single-adaptive → layout-row → layout-fixed**, test HTTP on all five, then reverse the engine order. Compare within each wheel. Only `single` supports adaptive execution.
3. Row-major clears both tile flags and the single-row override. Fixed sets `VLLM_CDNA2_NANO_PETIT_W1=32` and `VLLM_CDNA2_NANO_PETIT_W2=32`. Adaptive adds `VLLM_CDNA2_NANO_SINGLE=32/8` while retaining 32/32 storage. Reverse order reloads weights and graphs after removing the override and again after removing tiles. Require restored dispatch and answers.
4. Before timing each engine, check the original 40 decisions and two clean 320-decision passes, exact IDs and stops, at most 0.10 nat score error, repeatable digests across layouts, suffix prefill, slot isolation, cancellation, recovery and chat. Require 4,088 + 8 parity against eager and archived boundary IDs, mixed-length overlap on reverse launches and HTTP completion, chat and over-limit checks.
5. The [worker](../../scripts/nano_layout_worker.py) temporarily bypasses replay on a separate untimed boundary request. Compare ordered route digests and actual projection grids across 28 expert layers for seven 512-row chunks, one 504-row chunk and seven decode rows. Remove the observer before timing. Require 320 prefill calls per measured request, six then seven graph replays, one then zero captures, and matching tile counts including body warmup and capture. First use refers to the 4K graph body. The audit may warm compiled kernels.

Review `$SCRATCH/$RUN_ID/status.json` and each arm's `hardware.json`, `blocks.json`, `dispatch.json`, `result.json` and `summary.json` as applicable. Require all 20 stages. Report both orders, medians and min–max for block time, first and warm TTFT, prompt and decode rates, elapsed time and peak allocated memory. Include short trials, capture cost, job ID, hardware, exact revisions, flags, hashes, failures and rollback in dated results linked from both PRs.

Completion establishes coverage only. Look for lower prefill latency with fixed tiles and faster single-row decode with adaptive execution in both orders without losing the prefill gain. Treat order reversals, overlapping noise or memory pressure as inconclusive. Leave defaults unchanged. Device dispatch, graph capture counts, site compatibility and memory headroom remain unverified. Keep both PRs in draft pending results. Review M2.22 first, then retarget M2.24 and repeat affected integration checks. Refresh the M2.23 source hashes if the kernels change.
