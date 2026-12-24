# M2.26 · Nano full-model finalists · 22 December 2026

This draft builds on [M2.29](2026-12-22-nano-c4-campaign.md). C1 can run independently of the C4 checks. Keep the standard profile unchanged. The [component results](2026-12-21-nano-finalists.md) nominate two C4 winners across the two devices. Use the exact plan names from the results table. The abbreviated layout labels in the commentary are ambiguous.

| Option | Rows | GDP, score and mix waves | W1 waves / columns | W2 waves / columns |
| --- | --- | --- | --- | --- |
| off | any | 1, 1, 1 | 1 / 16 | 1 / 16 |
| c1 | 1 | 1, 8, 4 | 2 / 32 | 2 / 8 |
| c4-wide | 4 | 1, 8, 4 | 2 / 32 | 2 / 8 |
| c4-narrow | 4 | 1, 8, 4 | 1 / 16 | 2 / 8 |

The [instance policy](../../src/vllm_cdna2/models/mistral5_nano/finalist_model.py) enables these launches only inside eligible graph decode including warmup. GDP stays on the existing one-wave recurrence. The launch widths do not repack weights. This experiment uses row-major MXFP4 banks, the ordered four-way expert sum, the same sparse gather and ordered softmax, no speculation and no writer fusion. Prefill, partial C4 batches, tracing via the ordinary model observer and unsupported graph inputs use the control. Avoid combining this with expert layout, writer or arithmetic changes before qualifying each independently.

## Desktop preparation

The original verified M2.20 report matched the frozen canonical digest `294ecd351f4067440d66961d4582cb6aca0f1a0ed5aee30630058acd5394acd2`. Both choices are present. The [23 December refresh](2026-12-23-nano-finalist-screen.md) replaces the model input after the layout changes. The CPU contracts cover configuration, schedule and evidence rejection, mixed dispatch, exact launch geometry, sparse expansion with poisoned tails and a synthetic 64-step timing loop. They cannot establish live compilation, graph safety, memory fit, token parity or throughput.

The desktop build at `1a856c87d37e6663138ecd651c46a027fe3f9b5f` passed Ruff, formatting, static vLLM 0.35.0 API checks, wheel notices, bare imports and repository hygiene. The installed wheel SHA256 was `cdc802a683a420c340ad4cf3e311aec43e5e3edf645d7bf6e08692031c5ce178`. The complete locked Nano checkpoint and four archived digest groups passed offline preparation. The installed wheel rechecked kit manifest `6974472b8fd72fbaebaea02942b0ba3d18c812a0ad986b5b6380e5ad723a763b` and admitted the C1 screen. Rebuild and record the actual device wheel and manifest.

Focused C4 and finalist checks passed 53 CPU and 40 draft CPU tests. A temporary integration with the M2.30 writer branch also passed 53 focused CPU and 43 focused draft CPU tests. The writer and finalist options remain mutually exclusive. The full Windows CPU suite passed 806, skipped six Linux checks and failed the Bash container-context test because its Linux executable was unavailable. Draft CPU passed 481 and skipped the glibc-only test. Both tiers need a clean Linux rerun. The pinned container and runtime CPU suite were unavailable locally.

Use the [sealed kit procedure](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline) with this exact checkout, one installed wheel, a new private kit and the pinned runtime. Record the tested commit with `git rev-parse HEAD`. Generate the [refreshed report](2026-12-23-nano-finalist-screen.md) in the pinned offline CPU environment. Set `REPORT` to a new private filename. Stop for separate review if a source or report hash changes.

~~~sh
M=vllm_cdna2.models.mistral5_nano
VLLM_TARGET_DEVICE=cpu VLLM_CDNA2_ENABLE=0 ATEN_CPU_CAPABILITY=avx2 \
    python -m "$M.kernel_search" --verify --radeon --limit 12 > "$REPORT"
python -m "$M.run_finalist_model" c1 "$REPORT" check
~~~

## One-device qualification

Reserve 180 minutes for C1 and 210 minutes per C4 candidate, estimated 90–150 minutes each after staging. Run each campaign in its own Slurm allocation on one MI250 die. Keep the read-only tokenizer mount and Slurm device selection. Set `OUT` to a private external directory. Keep each child directory new. The [runner](../../src/vllm_cdna2/models/mistral5_nano/run_finalist_model.py) uses six fresh processes, each capped at 40 minutes. Slurm supplies the overall deadline. An interrupted or failed campaign has no valid summary.

~~~sh
set -eu
M=vllm_cdna2.models.mistral5_nano
python -m "$M.run_finalist_model" c1 "$REPORT" run "$MODEL" "$KIT" "$MANIFEST_SHA256" "$OUT/c1"
~~~

Before C4, review the passing M2.19 capacity and M2.29 graph summaries for the same hardware, locked inputs and applicable code. Provide their separate `summary.json` paths in `CAPACITY` and `GRAPH`. Review provenance manually as their wheels differ from this one. Select `PLAN=c4-wide` or `PLAN=c4-narrow` and repeat separately.

~~~sh
set -eu
M=vllm_cdna2.models.mistral5_nano
python -m "$M.run_finalist_model" "$PLAN" "$REPORT" --capacity "$CAPACITY" --graph "$GRAPH" check
python -m "$M.run_finalist_model" "$PLAN" "$REPORT" --capacity "$CAPACITY" --graph "$GRAPH" \
    run "$MODEL" "$KIT" "$MANIFEST_SHA256" "$OUT/$PLAN"
~~~

Require the 4,088 + 8 boundary and a 257-token wide replay probe. Each arm then checks all five 64-decision references twice including the sealed short prefixes. C4 uses four live requests in both orders and the remaining JSON request alone. Require exact tokens and stops, at most 0.10 nat error per committed token, all 28 route-ID sets per row on each short-context replay, matching route digests, live prefill and both graph counters. Reject incomplete dispatch before timing. The 4K check is an isolated consistency test. Only the 257-token probe and the four-request short batches exercise C4 dispatch.

After both parity arms pass, each uninstrumented timing process repeats an untimed scored warmup. Require 63 body and head replays per warm trial at the intended row count, with no new candidate capture. Report both orders separately, medians and ranges over three trials, aggregate throughput, per-request decode speed, p95 token interval, first-token latency and peak allocation. The closing control reloads with `VLLM_CDNA2_NANO_FINALIST=off`. On failure stop the worker, unset this option and C4, restore two slots, reload the ordered wheel with empty caches and check the known completion, replay and health. Retain raw evidence outside Git. Require independent HTTP and serving rollback validation before promoting any serving configuration.
