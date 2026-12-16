# Mini DSpark diagnostic handoff

For the next fresh MI210 session include [the paired zero-budget check](mi210-reserve64-zero.md). Carry `--reserve64-zero` through the native plan, rehearsal, both services and report. The historical queue sizes and digests below exclude this additional diagnostic.

This plan is dormant. It grants no access or execution authority. Keep the next authorised supervised session, its receipts, and any cache experiments separate from the active campaign. The desktop report is in [DSPARK-DESKTOP.md](../DSPARK-DESKTOP.md).

## Admission and order

The [14–15 December MI210 run](../README.md#mi210-results) covered the fixed comparison and all 12 native workloads at one and two clients. A new device session needs separate authorisation and a fresh supervised queue.

1. Prepare one MI210 with Mini TP1, the pinned image, the same verified parity build for both methods, BF16 target and KV, a separate 54-tensor MTP, 4,096 context, 512-token chunks, greedy seed 7, seven proposals, standard rejection and prefix caching off.
2. From a verified extraction, inspect `PYTHONPATH=. python3 scripts/mi210/reasoning.py plan proof-v2`. Require the complete 18-job run in the same session and build. The five original controls, both 14/14 model suites and all runtime, registration, GPU, witness, architecture, trace and isolation gates must pass. The opt-in `reserve64` applies only to the three ordinary API validation jobs. The native study and fixed timed streams leave it off.
3. Preserve the [fixed comparison](../cdna2/spec_bench.py) in order smoke → eager → decode-graph. Require version 2 scheduler and worker evidence on all three. Preserve both 1,024/128 prompts, reversed starts, all warmup and timed IDs, recovery, positive acceptance, target FULL replay, live draft replay and unchanged eager evidence. Missing execution with K=7 still fails. K=0 needs explicit proof of context storage and never earns draft replay credit.
4. Select `--graph-only` for the [24-job queue](../scripts/mi210/native.py). This keeps the 18 fixed checks, runs four graph workload jobs and captures two separate graph profiles. For the workload jobs it mounts the private results directory read-only at `/results`. The [driver](../scripts/dspark_device.py) rechecks the five originals, nine thinking-budget probes, receipt hashes and raw fixed pairs. It binds the 18 fixed status records so appending a native result leaves the controls unchanged. The supervisor validates the ordinary test collections, logs and deployment. Independent accuracy calibration remains open.

### Native workload rehearsal

The [version 3 verifier](../scripts/dspark_native_proof.py) matches every admission to a prompt in the cohort. It follows each request through worker order, speculation, rollback and natural EOS or length termination. It checks committed token slices against the stream and counts acceptance before trimming. It waits for outstanding returns before changing phase or taking the final counter sample. Retired work earns no acceptance. Raw outputs and per-step output hashes stay private.

Use the [offline procedure](../DSPARK-DESKTOP.md#native-workload-rehearsal) to rehearse all 12 inputs. Neither a synthetic report nor a successful legacy diagnostic admits a device result.

## Offline queue preparation

Use the [verified Mini package](mi210-parity.md) and a separate copy of the locked token file named `inputs.private.json`. Keep the file, exports and logs outside the extraction. On Linux, from its root, with the private directory set to `$run`, inspect the plans and rehearse offline.

```sh
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
python3 scripts/parity-handoff.py verify
python3 scripts/mi210/reasoning.py plan proof-v2 > "$run/proof-v2.json"
python3 scripts/mi210/native.py plan "$run/inputs.private.json" --graph-only > "$run/native.json"
python3 scripts/mi210/rehearse_native.py "$run/inputs.private.json" "$run/native-rehearsal" --graph-only
python3 scripts/parity-handoff.py verify
```

Compare the first 18 jobs with `proof-v2.json`. Require `graph_only: true` in the plan and in each native job specification. Jobs 19–22 use all 12 inputs, including the two held out of warmup. The rehearsal checks the real launch arguments using a Docker recorder, runs scripted responses, verifies synthetic reports and exports, rejects tampering and refuses synthetic device admission. Run the separate [supervisor rehearsal](mi210-parity.md#bounded-guest-runner) for process and shutdown checks. Both plans have execution disabled.

| Jobs | Pass | Clients in order | Batches per engine at 1 / 2 | Decode graph timeout per job |
|---|---|---|---|---|
| 19–20 | Three repeats | 1, then 2 | 36 / 18 | 50 min |
| 21–22 | Five fresh repeats | 1, then 2 | 60 / 30 | 60 min |

The four fresh engines per job run ordinary, DSpark, DSpark, ordinary with separate compiler caches. Across four jobs this gives 16 starts, 288 paired batches and 384 paired request comparisons. The timeouts total 10 h 08 min across all 24 jobs before overhead. Each job must fit with more than 90 seconds to spare before the work cutoff. The four successful native jobs each took about 30–35 minutes on the December MI210 run.

Graph-only results establish agreement between ordinary and DSpark graph execution. They cannot establish eager equivalence on these 12 workloads or exclude a shared graph error. The original 28-job comparison remains available for a separate investigation. Omitting `--graph-only` throughout selects that plan, with eager before graph at each workload setting and matching eager evidence required. It needs its own reviewed digest and fresh directories.

## Follow-up jobs inside the supervised image

Only after a new authorisation, follow the [bounded guest runner](mi210-parity.md#bounded-guest-runner). Bind `limits.private.json` to the reviewed archive and copy `fixed` as `reasoning`, plus `reasoning_plan` and `native_plan`, from the reviewed `native.json`. Keep the base `plan.json` hash in the separate protection record. The native digest covers the package inventory, build, manifest, inputs, mode selection, commands, timeouts and dependencies. Use `python3 scripts/mi210/native.py watch "$run" --graph-only` then `python3 scripts/mi210/native.py queue "$run" --graph-only` in separate supervised services, once in a fresh run with the identical private inputs. Both services reject a different plan digest. No prior authorisation, timer, or device receipt carries over.

Check each redacted ZIP and sidecar with the packaged exporter. For each graph-only workload check `graph_only: true` in the status detail and result summary, with `eager_sha256: null` in the summary. The fixed eager comparison remains mandatory. Keep engine logs, raw IDs and schedule and worker receipts private. Failed or refused prerequisites block the rest of the workload matrix. Changed stops or output IDs across client counts or passes also fail.

Each visit sends native **token IDs** through completions, with no extra special tokens, no tool execution, natural EOS and the manifest cap. Held-out inputs are excluded from warmup and CPU model acceptance. Inspect lengths and frame states, including unfinished outputs at the cap. The tool check requires a declared single name and its exact compact empty-arguments wrapper. Automatic tool choice can decline the call. A well-formed stop says nothing about answer quality. No independent application score is inferred. Extremely short streams without a measurable decode interval cannot earn rates.

| Simultaneous requests | Eager | Graph target widths ordinary / speculative | Required evidence |
|---|---|---|---|
| 1 | Deferred | 1 / 8 | Serial verification in each phase |
| 2 | Deferred | 2 / 16 at full overlap, 1 / 8 on tails | Client and scheduler overlap, batched live proposals and FULL counts |
| 4 | Deferred | 4 / 32 unsupported | No graph claim under current capture list |
| 16 | Deferred | 16 / 128 unsupported | Repeats four of twelve inputs, requires sixteen distinct live request IDs |

Use the serial results to inspect individual workloads. The concurrent unit is a mixed cohort. Rotate through the sorted manifest in contiguous groups with wraparound. Compare per-request IDs, stops, usage, timing boundaries, phase-aligned Prometheus deltas, scheduler request IDs and prompt hashes, sampled HBM, and the common streaming interval. Reject evictions, preemptions, restarts, missing evidence or any drift. The replay verifier requires at least one observed FULL count at the requested simultaneous width and sufficient measured FULL rows across widths. It verifies actual DSpark calls independently via worker callbacks. Counts are aggregated stock log evidence, not individually correlated hardware traces. A mixed call falling back to eager during a requested graph run fails conservatively. Capture sizes 4 and 16 would require an isolated new build and a separate rehearsal across all tail sizes.

Require seven requested draft tokens whenever any live owner needs proposals. Context-only calls require proof that every owner is ineligible. Reconcile phase-specific scheduler returns with successful worker storage, generation or graph replay, and all seven position counters. A native cohort can have zero accepted tokens only if its verified steps, all seven zero position deltas, request counts and positive phase timings agree. The fixed comparison still requires positive acceptance. Require identical greedy outputs and stops across repeated requests and both methods, including warmups. The full comparison also checks these across modes.

## Separate graph decode profiles

Jobs 23 and 24 run [ordinary and DSpark profiling](../scripts/mi210/decode_profile.py) in fresh, independent processes on the same Mini parity site. Each requires the 18 fixed checks and has a 30-minute timeout. Neither depends on the other profile or the native workload outcomes. Reserve at least 768 MiB of unused evidence capacity before each. Only the DSpark container receives the separate draft checkpoint. Neither receives native inputs, previous results or a shared compiler cache.

Use the first fixed prompt with 1,024 input tokens and 128 forced output tokens at TP1, concurrency one, with prefix caching off. Check recovery, three warmups and five streams against the unprofiled graph run. Capture only the final stream. Start the torch profiler with a three-iteration delay to exclude both 512-token prefill chunks. Drain pending draft returns before stopping. The [trace reader](../scripts/mi210/decode_trace.py) rejects mixed, prefill, missing or wrong-width steps. Check FULL counts in the isolated log window, a host graph launch in each target annotation and successful DSpark worker replays. A retired verification consumes GPU time and earns no accepted tokens.

Inspect `profile-ordinary/result.json` and `profile-dspark/result.json` in the verified exports. Compare kernel time, uncovered time and calls per **127 emitted decode tokens**. Ordinary decode has 127 width-one steps. For DSpark, report the observed number of width-eight target steps, live draft replays, retired work and acceptance separately. The scheduled positions differ from emitted tokens. Review grouped multiplication, quantisation, projection, attention, routing and identifiable draft kernels. The role breakdown uses kernel names and can include overlapping durations. Gaps include profiler and scheduling effects. Keep raw traces private. Use the uninstrumented pairs for speed comparisons.

## Isolated cache probe

After serial correctness, reserve a separate job for the first cache experiment. No timed claim.

```sh
python -m scripts.dspark_device --execute $common --probe --output /private/cache4k
```

Use three fresh eager engines in order, ordinary off, DSpark off, DSpark on. The probe changes a private copy of the validated 4K command only inside the last process. It checks live settings, 64-token hit alignment and a 1,024-token periodic interval. Compare 32 fixed output IDs (ignore EOS only in this probe) for each 1,089-token input against the corresponding cold control. Require hits of 0, 1,024, 1,024, 1,088 and 0 for cold, changed suffix, seven extra shared tokens before divergence, repeat and post-reset respectively. Both off arms must report zero. Keep raw usage, exact inputs, verified counters and worker evidence. Stop on a mismatch, wrong hit, missing row or unsupported allocation. Matching target IDs can conceal stale draft KV. Before scaling, instrument a separate untimed device run to compare per-layer context K/V, last-valid-row features, draft IDs and rejection positions against cache off. Include reversed slot order, a paged eviction, a partial checkpoint hit, mixed prompt/decode and changing rejections.

Only then assess long-context capacity with all draft groups on the chosen site. Keep 256K separate. Reproduce cold and several distinct 512-token turns at history 262,144 and interval 16,384, plus branches before and between checkpoints. Require correct hits, natural lookup answers and independent fixed-target scores, then per-arm warmups, reversed timing order, transport-inclusive first token, 255 decode intervals for a fixed 256-token stream, complete usage and HBM. Measure admission first. A planner refusal, crash, missed checkpoint, slow recomputation or changed score is its own finding. Never substitute a short-context timing estimate for this test.
