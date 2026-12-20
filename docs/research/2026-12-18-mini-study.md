# Mini sampled decode study · 17 December 2026

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**Offline handoff only.** This package grants no execution or rental permission. Its scope is one MI210, TP1, the pinned Mini and bundled seven-proposal DSpark draft. Keep serving defaults and earlier queues unchanged. Speed, memory, replay and retrieval results require a separate hardware session.

## Reproduce on the desktop

Use the draft CPU environment for input preparation and the controller environment for packaging. Run from the checkout root with Python 3.11 or newer. Choose fresh output paths. The first command checks the pinned target and draft, 12 native prompts, 15 fixed completions and the pinned renderer. It writes the private inputs separately. Keep this file off public storage.

~~~powershell
$env:HF_HUB_OFFLINE = "1"
$work = "runs/mini-study-rebuild"
$inputs = "$work/inputs.private.json"
.\staging\dflash-cpu\Scripts\python.exe -B -m scripts.mini_study_inputs $inputs
$python = ".\.venv\Scripts\python.exe"
& $python -B -m scripts.mini_study_package freeze "$work/dual" $inputs
& $python -B -m scripts.mini_study_package freeze "$work/bf16" $inputs --bf16-only
~~~

The source builds are in `runs/mini-sampling-1217/packed` and `runs/mini-kv-1215/fused`. The BF16-only package verifies the packed control and BF16 site independently and omits both ordinary sites and the packed INT8 site. Use it when mixed KV is ineligible before booking. Corrupt or changed release files fail verification. Do not silently substitute a different build.

Record the archive and manifest SHA-256 values from each freeze separately. Repeat this command for each package with the corresponding recorded archive digest and a fresh output path.

~~~powershell
& $python -B -m scripts.mini_study_package rehearse "$work/dual" "$work/check-dual" $inputs $archiveSha256
~~~

The verifier checks the archive before running its code, extracts into a fresh directory, verifies the manifest, reconstructs every site and server plan and checks the tree again after rehearsal. It keeps the inputs and evidence outside the extracted tree. From a previously verified extraction, run the following with the recorded manifest digest.

~~~bash
python3 -B -m scripts.mini_study_package verify "$manifest"
python3 -B -m scripts.mini_study_dry "$manifest" "$inputs" "$fresh_output"
~~~

The synthetic server uses the real request formatter, streaming parser, phase markers, scheduler and worker checks, paired ranking and deadline logic. It fabricates graph records, replies, counters, memory and timings. The fixture deliberately chooses different caches at short and long context. It cannot predict a hardware winner. The branch fixtures exercise refusal, timeout, reference failure, rejected candidates, reversals, recovery and the one-repeat budget. Injected failures cover target and draft replay, preemption, recovery, missed prefix hits, retrieval and excess scheduled rows.

## Frozen choices

- Both packed projections use NVFP4. Draft KV stays BF16. Compare greedy and probabilistic drafting at target temperature 1, top-p 1, disabled top-k and standard rejection.
- With both formats eligible, check ordinary BF16 then mixed at 4K. Require at least the desktop control's 10 correct spans and 34 correct answer tokens. Save all 230 forced scores. Require the same 39 answer-token winners and absolute answer score gaps below 0.10 nats relative to live BF16. This conservative screen can exclude mixed even when answer choices match. Seven answer scores crossed that threshold in CPU emulation. Stop on invalid BF16.
- On each packed start verify the worker, bound page layouts, sampler, graph dispatch, recovery and an untimed known answer. Four requests capped at 32, 96, 160 and 256 tokens exercise the 32 → 24 → 16 → 8 row drain. Require successful draft replay and target FULL counts. The long recovery pair uses two 65-token prompts to fit the multi-request scratch allocation.
- Screen the two groups of four prompts at C1 and C4 on each start. Use seed 121701. First choose the cache with greedy drafting, then try probabilistic drafting on that winner only. Reuse the original greedy screen. Require at least as many natural completions and at most 5% worse median TTFT at both loads. Compare median paired C1 elapsed-time ratios on jointly completed prompts and C4 aggregate rate ratios once per group. Require a 5% improvement on one and at most a 5% loss on the other.
- Repeat one disputed pair in reverse order at seed 121702. If the split persists in both repeat and pooled ratios, choose the smaller worst proportional slowdown across loads. A tie, failed guard, unresolved reversal or second dispute retains the incumbent. A failed candidate never earns a speed claim.
- Keep or reload the finalist for all 12 prompts at both loads with fresh seeds 121703 and 121704. Report absolute results separately. If validation fails, withdraw it and check the previous valid configuration. Expected short request counts are 80 or 96 before a repeat and 112 or 128 with a repeat, excluding recovery after a failure.
- Use the winning sampler for long context. Run BF16 and each still eligible mixed challenger once. Check 16K reuse with a separate prefix before the single cold 256K fill. Require early, middle and late retrieval, a repeated cold question with matching tokens and score gaps below 0.10, and equivalent mixed answers against BF16. Check 262,144 hits on every changed branch. The repeated identical question can reuse extra aligned suffix pages. Keep the 262,912-token window, 16,384 retention and 4,096 scheduler budget. Reject multi-reader schedules above 168 rows.
- Measure the 512-token C1 suffix separately. Use seeds 121705 and 121706 on fresh 32-token suffixes with fixed 256-token output. Compare C1 decode rate and C4 aggregate rate using the short margin and TTFT guard. Keep BF16 on inconclusive long results. This shared history does not establish independent conversation capacity.

## Future supervisor integration

Require fresh authorisation, host and idle checks, billing reconciliation, a verified stock image, isolated container with no external network, a separate provider shutdown watchdog and a single controller lock. Verify the archive digest and member list externally first. Mount the clean extraction read-only, the checked Mini snapshot at `/model`, the dedicated draft at `/mtp`, and inputs separately. Use a fresh writable directory for results and server caches outside the extraction. Set `ROCR_VISIBLE_DEVICES=0` and disable bytecode writes. Never execute generated calls.

The supervised Python entry point is `scripts.mini_study_device.supervised(inputs, out, end=end, manifest=manifest)`. Pass two Path objects, the earliest authorised end as UTC epoch seconds and the reviewed SHA256SUMS digest. Call from the extracted root in the Linux container's main thread. It rechecks the release, installed version, input digest, model files and MTP. It manages one loopback server at a time. It does not create, start, stop or extend a VM.

Admission reserves 75 minutes before the external deadline. Maximum times including any server start are 20 minutes per ordinary safety stage, 30 per screen or repeat arm, 60 per finalist and 165 per long configuration. These are ceilings, not duration predictions. The supervisor must enforce the external deadline independently. Stop on timeout or inadequate time. Plan for shutdown even if this process or the connection fails.

Each fresh output has a private journal, per-start records, per-job measurements or failure details and an atomic compact summary with a SHA-256 sidecar. Verify the final files with `scripts.mini_study.audit(out)`. Only the compact summary and its sidecar are intended for reviewed collection. Leave raw prompts, logs, failure details and worker records private. Preserve failures. Check actual device replay and memory before interpreting speed. Independent quality review and sustained-load qualification remain separate.
