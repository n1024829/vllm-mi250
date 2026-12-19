# MI210 verification follow-up · 19 December

The [last boot](../runs/overnight1218/REPORT.md) ended at 04:22:37 UTC. Use the existing [host and shutdown procedure](../REVIEW-RUNBOOK.md#host-preflight) and a fresh approval before spending compute. Keep the 75-minute collection and shutdown reserve. The 259-minute project balance is provisional. Each controller enforces its own admission window. Stop on a host, storage or safety failure.

## Run order and wall time

My best estimate is **81 minutes through the five profiles** if Nano still needs the precision checks. A clean target and one native MTP run take the total to **97 minutes**. These are estimates for one retained MI210 with the existing checkpoint and reusable reference. They include early collection. Stop early when the work is done.

| Work | Expected minutes | Decision |
|---|---:|---|
| Boot, transfer new kit, preflight and sparse probe | 7 | Verify host, image, plugin and retained files |
| Nano shared diagnostics | 14 | 9 serial, 2 for profiling and a head graph, about 3 for both precision variants if needed |
| Clean Nano and native MTP | +19 if serial passes | 9 for a clean start and 10 for depth 1, less 3 skipped diagnostic minutes |
| Mini reader and sampler | 13 | Independent 4 and 9 minute screens |
| Mini BF16 and combined | 18 | Compare the same C1 and C4 work |
| Mini epilogue, cache and pick | 25 | Pause all three only if the initial comparison is invalid |
| Collect and stop | 4 | Keep the full 75-minute reserve available |

If the profile pair cannot be compared, expect about 56 minutes on the first path. Allow about 10 minutes each for optional native depths 2 and 3 after the other screens and 28 minutes if a changed remount requires a reference rebuild. The estimates assume no checkpoint transfer. Do not repeat the old download on a changed or missing mount without reassessing time and storage.

Both Mini finalist timing blocks remain in scope. Eight fresh starts at about 14 minutes 20 seconds each add 115 minutes. The first path would total about 196 minutes of work across sessions. A 259-minute ceiling with a 75-minute protected reserve leaves 184 working minutes. Each 45-minute timing launch must start **before minute 139**. Start a four-run block only if all four projected admissions fit, including review time. Defer a complete block if necessary and never shorten a comparison to fit. Recompute all cutoffs from the approved end and actual elapsed time. No approval carries over.

## Inputs

Use the five ZIPs in the [verified checksum list](../runs/nano19/release/SHA256SUMS), SHA-256 of that list `3f129237e96f684d6ddf59b50617466eccd5968b3635d10249414d35f237d618`. Verify before extraction. Use separate clean roots for Nano, the reader, sampling and D100. Supply private inputs, weights and prior evidence separately, read-only. Run one offline container at a time on the pinned stock image with the verified 3.8.0 ROCm Triton build. The CPU Triton 3.9.0 interpreter stays separate. Retain traces and per-request evidence privately. The three Mini archives are unchanged.

## 1 · Nano

**CPU rehearsal passed all 40 decisions. GPU parity remains open.** The [matched CPU runtime](../runs/nano-cpu19/REPORT.md) uses the original PyTorch 2.13.0+rocm10.1.0 and ROCm OpenBLAS libraries with the serial adapter. All five greedy streams matched the frozen histories. The maximum absolute gap was 0.05748. The [earlier widened run](../runs/nano19/REPORT.md) remains a diagnostic. Keep the same five deployment archives and time estimates. The CPU investigation changed the desktop comparison and requires no additional GPU start.

Use the completed Mini greedy, Small, Ergo and Nano component evidence from the previous study as historical context. Follow [the supervised stage checks](mi210-nano.md) for admission. Recheck the new probe with the stock plugin loader on both target and draft, with the scalar index. Set the extracted probe site and launcher on PYTHONPATH.

Use the independent CPU receipt from `reference/run/summary.json` inside the sealed 18 December evidence, SHA-256 `893e367d63eb6f1ac12e8f2716820dc4bfe551ca371d260f0c3b355dff9f6788`, if the retained file identities match. The serial target rehashes the checkpoint. If a remount changed the identity, run the [independent reference](mi210-nano.md#full-text-model) again and compare its cases to the frozen scores before proceeding. Preserve both receipts. Keep the frozen scores, exact greedy IDs, stop reasons and 0.10 natural log probability bound. The widened CPU diagnostic is ineligible as a replacement reference.

### One target load and a profile

Keep the existing 30-minute external limit per depth-zero invocation. Use a fresh output mount for every invocation. No draft runs in this stage.

~~~bash
export ROCR_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1
export CDNA2_NANO=1 CDNA2_NANO_INDEX=scalar VLLM_PLUGINS=cdna2_nano VLLM_ROCM_USE_AITER=0
python3 -B -m scripts.mi210.nano_full device /model /plan.json /results/run --end "$END_EPOCH" \
  --reference /reference.json --sha256 "$REFERENCE_SHA256" --depth 0 --serial-projections --trace \
  --diagnostic-suite --recurrent-probe --head-graph
~~~

The launcher checks for an idle eager engine, clears 72 tensors across 40 cache layers and verifies zeros between modes. Only a complete batch with a numerical mismatch can enter the next precision diagnostic. Stop on invalid scores, bad state, runtime faults or timeout. Retain each completed child receipt even if a later experiment fails. A clean precision child cannot rescue a failed serial child. The parent deliberately exits unsuccessfully if the serial check failed.

On the desktop run `python -B -m nano.trace_compare <CPU-directory> <downloaded-child>` for each collected child. Comparisons end at the first differing decision, inclusive. A hash difference localises a change without quantifying its magnitude.

| Child | CPU directory | Arithmetic |
|---|---|---|
| serial | runs/nano-cpu19/guest | Original CPU libraries and the same projection shape on prefill and decode |
| precise | runs/fix1219/precision-check | Also widen unscaled BF16 products and sums |
| recurrent | runs/nano19/precision-gdp | Also widen recurrent reductions with FP32 state boundaries |

### How to read a discrepancy

Verify the desktop serial control's `summary.json` SHA-256 is `a8690fc8e571b73c90b2d8b31edf39d388ff8b1d684401e35cb1137c8887ffba` and run the comparison from the project root. Use the serial child directory even if a later diagnostic failed.

~~~bash
python -B -m nano.trace_compare runs/nano-cpu19/guest "$DOWNLOADED_RUN/serial"
~~~

The CPU replay matched 31 archived scores exactly. Seven maths and two JSON scores differed within tolerance. Use the archived scores for every pass decision and the new CPU trace to localise differences. Treat matching hashes as evidence of agreement at that boundary. A changed hash does not establish the size or cause of the final score gap.

Check the original device failures first. French 3 and code 6 missed the score bound. JSON 4 selected a different ID, so later JSON positions from that run cannot be compared on identical histories. For maths 4 the previous GPU gap was only 0.00604. JSON 8 and maths 4 are additional CPU diagnostic checks. Inspect all 40 decisions and do not use the successful rows from different modes to construct a pass.

The desktop trace reader now reports the first change in the set of ten experts separately from rank permutations. Check the residual and convolution history leading into that block. In the [fixed-input study](../runs/nano-cpu19/routes.json), both router implementations produced identical ordered selections on all 120 inputs. A route change after a residual mismatch alone does not establish a router bug.

For the first divergent block, inspect identical inputs before changing kernels. The [layer-zero study](../runs/nano-cpu19/isolation.json) identifies two useful probes. On the third JSON input, inspect output projection row 1939. On the sixth maths input, inspect convolution SiLU rounding and channel 779 entering the output projection. These are CPU observations. Give precedence to the first actual device divergence. Retain the stock score bound and original prompts. Never enable the experimental FP32 activation substitution in serving.

After resetting to serial, run one warm prompt and capture its first decode step on repetition with the layer observer off. Check identical tokens, scores and stops. Keep `decode.private.json` private. Inspect `profile.json` for kernel counts, time covered by kernels, gaps, attribution and the largest kernels. Group intervals can overlap. If attribution is missing, inspect correlations in the raw trace before ranking operators. Gaps alone do not identify a host bottleneck. The head graph measures eager versus replay including the input copy on two real states and requires bitwise agreement of all 262,144 logits on A, B, A. Neither diagnostic supplies serving throughput.

Use these priorities for the next optimisation.

- If launch gaps dominate, first remove repeated host metadata transfers in the 32 recurrent blocks. Test fixed single-token regions before attempting whole-model capture. Dynamic slot selection and host reads still require eager dispatch.
- If expert kernels dominate, inspect packing, activation and W2 reduction separately. Preserve top-ten route order and BF16 boundaries.
- If the output head dominates, assess the graph result and separately qualify [the fused projection prototype](../nano/head_check.py) on the full vocabulary. The prototype is outside this release. Greedy-only argmax cannot supply the score checks.
- If recurrent arithmetic dominates, measure convolution with SiLU fusion and prepacked convolution weights. If sparse indexing dominates at long context, revisit the existing MFMA index against the scalar path with matched histories. Short prompts do not exercise long-context selection.

### Clean serial target and native MTP

On clean serial diagnostics run the same depth-zero command in a fresh container retaining only `--serial-projections` after `--depth 0`. Both passes must match the reference and each other. Pause Nano on failure. Preserve the independent Mini work when the host is healthy and idle.

The baseline has token prediction off. Nano uses its checkpoint's native `cdna2_nano_mtp` head. DSpark stays on Mini. With clean target and trace receipts and the page rollback probe passed, admit **depth 1** for a separate 15-minute maximum. Mount the clean untraced receipt at /nano0.json and the entire serial child at /control. Verify and supply both hashes.

~~~bash
python3 -B -m scripts.mi210.nano_full device /model /plan.json /results/run --end "$END_EPOCH" \
  --reference /reference.json --sha256 "$REFERENCE_SHA256" --depth 1 --serial-projections \
  --target /nano0.json --target-sha256 "$TARGET_SHA256" \
  --control /control/summary.json --control-sha256 "$CONTROL_SHA256"
~~~

Require one load each of 58,504 target and 2,081 draft tensors with shared vocabulary, positive draft counters, exact streams, two score passes and sufficient HBM. Pass one checks committed target KV, recurrent memory and convolution, routes and residuals against the serial run. Require a real rejection followed by a checked continuation. Keep the unobserved second pass separate for preliminary timing. Report contiguous acceptances by position, opportunities, corrections, bonuses, emitted tokens per verification, first-token latency, decode rate and peak memory. Treat final windows as censored where the token cap cuts them short. A target-state audit does not establish live draft-cache internals. Retain that check before qualification.

After the independent Mini screens, consider depth 2 then 3 in separate starts only if correctness, rollback, observed acceptance, decode benefit and time justify each. Defer if there is no measurable gain or if a complete Mini timing block would be displaced. Longer contexts and adaptive depth remain follow-ups.

## 2 · Mini fixed reader

The [reader probe](../scripts/mi210/reader_parity.py) uses the five pinned attention sources from the original release. From the extracted reader root with PYTHONPATH set to that root, run under the supervisor with one visible MI210 and a fresh output path.

~~~bash
ROCR_VISIBLE_DEVICES=0 python3 -B -m scripts.mi210.reader_parity readers /results/reader.json --device
~~~

Check control repeatability first, then compare identical data through partial outputs, log-sum-exp, merged output and final BF16 gating. The device probe covers 129 and 262,176 past tokens at one and four clients. A nonzero exit is expected if any variant changes a word. Review the completed report before attributing a cause. MFMA16 keeps the original query layout. Q8 changes the query tile. KQ32 keeps the control instruction shape with transposed scores. KQ16 combines the transposed layout and smaller matrix shape.

Keep KQ16 paused until fixed inputs and actual retrieval and application outputs agree. A passing alternative needs its own full comparison to control. Never compare timings across changed generated streams.

## 3 · Mini probabilistic screen

Use the new qualification archive and manifest `e30bd54a862db66e33fd31832346061400cc14cca916c4432b58c22af67d6e64`. Call `scripts.mini_study_device.supervised(inputs, out, end=end, manifest=manifest, diagnostic="probabilistic-screen")` in the verified extraction. Allow the existing 30-minute screen limit plus preflight and reserve. The single start checks the live drain and 16 application requests. Only the third untimed probabilistic cap changes, from 160 to 112. The seed, greedy fixture, sampled application, terminal-store treatment and exact FULL replay checks stay fixed.

Require ordered live width counts of 4, 3, 2 and 1. A zero-proposal terminal store cannot supply the last replay. A screen-only receipt cannot qualify the sampler. Full qualification remains separate with the previous context headroom and draft-tail fixes.

## 4 · Mini 100 tok/s study

Use the decode release and manifest `9d855edbd2ed27b23e99eb58796ef5d763d61eb8a8a92bcc3473d33c7d78dc03`. Under the [existing controller](../MINI-100.md), call `scripts.mini100_study.supervised(inputs, out, end=end, manifest=manifest, arm=arm, order=0, profile=True)`. First compare fresh BF16 and combined diagnostic profiles. Re-run the other three profiles under the same manifest only if the initial work matches. Each launch requires the existing 45-minute admission window plus reserve. Use a separate session if the remaining time is insufficient.

The isolated scheduler collects all four 64-token prompts and releases them in fixture order during the C4 profile. Require one 256-token prefill and identical request-level histories, outputs and position counters. If work still differs, inspect the first changed committed step in the scheduler logs and pause that comparison. All five profiles must agree before the shortlist. Only unprofiled application measurements count toward 100 tok/s. The regular scheduler still handles those measurements.

Use the [desktop comparison](../scripts/mi210/profile_gate.py) after collecting the complete profile directories and checking for failure markers. Run it first with the pair, then with all five directories in any order. A disagreement reports the affected client widths and exits 2. A failure or malformed receipt stops the comparison. On success the second review restores the original order for the release's own `shortlist` function. Keep every candidate and both finalist blocks. Each site and captured graph needs its own fresh server.

~~~bash
python -B -m scripts.mi210.profile_gate runs/nano19/release/decode/mini100.zip BF16 COMBINED
python -B -m scripts.mi210.profile_gate runs/nano19/release/decode/mini100.zip BF16 COMBINED EPILOGUE CACHE PICK
~~~
