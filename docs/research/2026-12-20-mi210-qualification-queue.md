# M2.13 · MI210 qualification queue · 20 December 2026

**Planning only.** Require a fresh approval for the specific booking, its jobs and bounded retests. Make no serving, routing or default changes. One remote MI210 runs one GPU job at a time. Keep the repair workspace and CPU tests on another machine.

## Evidence already available

The [eager 4K run](2026-12-20-nano-4k-mi210.md) passed the synthetic boundary, HTTP and restart. The [short screen](https://github.com/n1024829/vllm-mi250/blob/b2a4e3f9137d005b14558ed2f7f429ee70d1afe5/docs/research/2026-12-20-nano-screen-mi210.md) ran all four settings in both orders. Eight engines passed and all 96 samples were verified. English short decode reached 13.061 and 13.039 tokens/s combined versus 2.720 and 2.736 eager. Loading the engines consumed 41.3 of 80.2 work minutes. Skip that unchanged matrix. The open question is combined performance and correctness at 4K.

| PR and revision | Scope of next evidence |
|---|---|
| [#25](https://github.com/n1024829/vllm-mi250/pull/25) `41250a8` on #12 `b2a4e3f` | Run the frozen M2.8 protocol first. Preserve the comparability with the M2.7 screen at `03a6a15`. |
| #8 `dfae312` | Graph replay is included. Check slot reuse, capture, eviction and counter deltas. Isolate graph-only 4K separately for attribution. |
| #9 `0af751e` | M2.8 integrates `396e2ab`. New masking, shared scratch, live lengths and constructor checks need a fresh integration and retest. |
| #10 `eef305e` | The M2.7 runner started at `7ece9bd`. Some changes overlap. Compare actual worker, dispatch checks, Mini probe and deadline behaviour on the intended integration. |
| #15, #17, #26, #14 and #16 | Screen independent kernels before spending multiple model loads on a candidate. |
| #21 `4e96661`, #20 `3282f22` | Test Docker plumbing and Mini profile selection on their respective revisions. A smoke pass cannot qualify profile numerics. |
| #24 `361e5a9` | CPU-only depth-one MTP replay. Device acceptance and real scheduler rollback are separate future work. No speculation in this queue. |
| #3, #4, #6, #11, #13, #18, #19, #22, #23 | Planning, precision policy, CPU-only checks, documentation, packaging or Git metadata. No dedicated GPU time. Check #22 with multiple wheels in a CPU Docker build. |

These are snapshot revisions. Reconcile live heads before booking. Credit only the behaviour actually tested. Check any later integration for changes to kernels, runtime, flags and inputs before reusing evidence.

## Prepare on CPU before booking

1. Keep each workstream in a clean checkout. Commit and publish the source, open or update a draft PR and verify the remote SHA and tree before testing. Pin the precise wheel and launcher for each job. Run Ruff, format, wheel and import checks, hygiene, CPU, draft CPU and the pinned runtime CPU suite where available. Resolve CI failures affecting the work.
2. Keep [M2.8](https://github.com/n1024829/vllm-mi250/blob/41250a8a6ba3ef0b01a2647f37a19e5442c3bb3d/docs/research/2026-12-20-nano-4k-combined.md) unchanged. For a second, separate integration reconcile #8, the revised #9 and #10 with the 4K checks in #25. Preserve both counter contracts, the first-use and warm checks and the 90-minute work floor. Test each flag combination and bad-dispatch cases. Freeze fresh hashes. Never substitute that wheel in the original campaign.
3. Prepare isolated synthetic cases, the Mini target-only probe and matched test images for #20 and #21 with offline dependencies. Rehearse failure handoffs, lack of time, stale evidence and stopping with a synthetic clock. Confirm that an eligible Nano job and a Mini job can be started independently of a failed primary.
4. The stock M2.8 controller accepts **one** replacement and can automatically start Mini after rejection. The original post-success screens require a clean, unrepaired M2.8 receipt. They cannot implement Nano-first recovery as supplied. Leave the automatic Mini option off for the operator-managed queue. Use independent approved jobs with their own real evidence. Where a short screen requires a clean result, reserve it for that path. Prepare independent diagnostic entry points or use the separately rehearsed isolated prefill or graph job below. Never edit a receipt, relax a gate or reuse a closed approval.
5. Verify the dedicated host, lock, fresh boot, supervisor, absolute stop and shutdown protection. Check an idle gfx90a MI210, retained stock image, CPU AVX2, verified model and tokenizer inventories, disk and evidence space. The Nano kit alone allows 8 GiB of evidence. Keep inputs read-only, workers offline, logs private and experiments opt-in. Stop early on a missing large dependency.

## Priority queue

Use the next eligible job. A reviewed repair takes priority at a safe job boundary. Reserve time for the two small migration checks before admitting optional model-scale comparisons. Never interrupt a clean paired comparison to squeeze in another item.

| Priority | Work on the staged host | Time to allow |
|---|---|---:|
| 1 | Frozen M2.8 combined 4K with two fresh engines per setting and HTTP | 80.7 min estimated work, 120 min window |
| 2 | Four independent Nano screens, in the order below | Up to 25 min plus handoffs |
| 3 | Latest #9 with #8 off on the refreshed #10 integration | About 120 min |
| 4 | Refreshed combined 4K if the isolated change passes | 100–120 min |
| 5 | #21 and #20, moved earlier during Nano repairs or when time is short | 3–5 and 20–35 min |
| 6 | Graph alone for #8, then the strongest screen winners one switch at a time | About 90–120 min each |
| Reserve | Independent Mini boundary probe, once, when no eligible Nano work remains | 20 min work plus teardown |

The two-hour controller limit applies per bounded campaign. Give the first campaign an absolute stop no later than 120 minutes from the booking start. A longer booking needs an outer supervisor with a fixed earlier work cutoff and separately approved child jobs. Every child must end inside that cutoff. Do not pass the booking duration into a two-hour controller. Preserve the 440-second cleanup and shutdown reserve inside each applicable campaign. Budget real setup, validation and cleanup. Never extend a deadline.

### Primary gate

Run `--campaign qualify-combined` explicitly. Omitting it selects a different workflow. Use the pinned vLLM 0.35.0 ROCm 10.1 image, BF16 TP1, eager host, two slots, 512 scheduled tokens, no prefix cache or draft and the opt-in Nano 4K target. Graph and prefill bits are 00 for eager and 11 for combined.

- Verify the checkpoint first. Run eager 1 → combined 1 → combined HTTP → combined 2 → eager 2. Estimated seconds including verification are 278, 1,175, 775, 404, 934 and 1,275. Preserve the 20-minute minimum for the final control.
- On each direct engine require exact greedy IDs and stop reasons, finite per-decision error at most 0.10 nats, 40 short decisions, two identical clean 320-decision passes, both suffixes and matching restart digests. Check cancellation, recovery, isolation, text and chat.
- Check 4,088 + 8 twice per engine. Compare the historical output digest and fresh eager scores. Require one capture and six graph replays on first use, zero captures and seven replays warm, and 320 prefill calls on each enabled solo request. Require zero off-path deltas. On each second launch also check overlapping short and long requests. Keep mixed timings separate. HTTP must accept 4,096 total and return 400 for 4,097 input tokens.
- After correctness, retain each launch, first and warm results, TTFT, prompt rate, post-first-token decode, total time, capture, load, allocation, reservation and free memory. Report the two boundary observations and median and range per phase and mode. Only seven decode intervals are available at this boundary. Keep three untraced short trials per case and launch. Require a win against the paired control in both orders for a performance claim. Independent long-prompt quality remains open.

### Independent Nano work

| Sequence | Smallest informative experiment | Reject or advance |
|---|---|---|
| 1 · #15 M2.10 `4a3c85f` · 10 min | Ordered softmax, eight widths from 16 to 2,048 with mixed live lengths and poisoned padding | Exact FP32 probabilities and BF16 mixture, real dispatch, eight parity and 64 timing records, final rollback. |
| 2 · #17 M2.9 `6f7a1f3` and #26 `9446c2c` · 5 min | Prefer the rehearsed three-way comparison of ordered, original wave64 and reload-80. Otherwise use the original two-way comparison once. | Check all FP32 state and BF16 readout words, two slots and resets. Three-way needs all six orders and actual spill metadata. Its direct kernel calls cannot prove the #26 model caller. |
| 3 · #14 M2.11 `a529cf3` · 5 min | Convolution with SiLU, then gated RMS separately, at 1, 512 and 504 rows | Exact retained history, intermediate and output words, six parity, 24 timing and six rollback records. |
| 4 · #16 M2.12 `aa19d09` · 5 min | Decode tiles 8 and 32 against 16, then expert reuse on repeated, skewed and disjoint routes | Verify partials, routes, gains, outputs, dispatch and sort cost. Five parity, 20 timing and five rollback records. |

Use separate disposable containers, caches and wheels. For the existing success-only pack allow more than 1,040 seconds before its stop epoch for the ten-minute screen or 740 seconds for a five-minute screen. Enforce the total cap including setup and teardown. An earlier failed, retried or incomplete campaign invalidates that pack. Skip any screen that cannot finish. Do not infer throughput or approval to merge from microbenchmarks.

For the updated prefill test use `qualify-prefill`, then `qualify-combined` on that same integration. Verify the 256/257 arithmetic edge, partial tiles, masking, mixed slots, 512/504 chunks, cache and routes, peak memory and three matched warmed repetitions for the prefill claim. For `qualify-graph` check 128/129, 2,048/2,049, both slot orders, eviction, cancellation, recovery, 4,032 + 64, capture and stable memory. Add separate probes for any cases the baseline runner omits. Require real dispatch and restart rollback for each enabled path.

For a kernel finalist use one candidate switch against its matched control. Verify that the launcher passes it to the worker, and that the worker used it. Keep graphs off for eager-only paths. Check expert replay with changed routes where applicable. Run fresh off → on and on → off, two clean passes before timing, at least three warmed repetitions per launch and at least five for #14. Retain medians and ranges by order and shape. Drop failed, flat or regressing candidates unless a further test would resolve a specific ambiguity.

## Failure and retest rules

1. Save the failed stage, first discrepancy, inputs, flags, logs, revision, manifest and UTC time. Stop the failed worker. Continue only on a classified, contained test failure, with complete evidence, verified container exit, healthy idle GPU and intact supervision. On a crash, hang, timeout, suspected reset, unsafe memory state, broken identity, missing evidence or loss of protection, stop the booking and investigate offline.
2. Track one issue across all PRs and builds sharing the same cause. On the CPU reproduce the failure, add a regression case, review a minimal change and run the relevant suites. Keep the frozen controller, references, thresholds, checkpoint, profile and test cases intact. For a frozen-kit fix require its implementation allowlist and event-bound comparison. Commit and publish each candidate and record a fresh wheel digest before using it. Never overwrite a prior build.
3. Concurrently run the shortest useful independent Nano job on the GPU. For a graph-only fault prefer isolated prefill, for a prefill fault prefer graph alone. For a shared target failure use checkpoint-free cases on a separate verified build. Exclude jobs that depend on the suspect code. If no independent Nano work fits, try Mini. If #20 is blocked, try the independent default Mini boundary study. Do not consume the time needed to retest a ready fix. No paid idle waiting for speculative development.
4. A ready fix runs next at a safe boundary. Reproduce the exact failed gate first where a focused probe exists. Then redo the affected qualification on one immutable build with fresh controls, both orders and rollback. Full qualification needs at least 90 work minutes plus reserve. A 48-minute short screen plus reserve can diagnose a short-input issue, but cannot close a 4K, mixed or HTTP failure. With less time use a bounded relevant probe or defer. No stitching passes across builds.
5. **At most three CPU fix and GPU retest rounds per distinct issue after its initial failure.** Count a submitted correction even if its retest fails early. Do not reset the counter on a branch, PR or process change. Stop sooner for repeated symptoms without a new explanation, diminishing benefit or insufficient time. Where a launcher permits fewer attempts, keep its tighter limit. Additional rounds require their own pre-authorised, reviewed child job and evidence, never a reset of a closed session. Park unresolved issues and continue with unrelated work.

## Mini and Docker

- **#21.** With weights unset, test the wrapper's GPU smoke in default → untuned and untuned → default order. Check plugin, quantisation and models. Use its Python mode to confirm the selected profile and supported device. Run a weight-free device test such as `tests/gpu/test_device.py::test_plugin_kernels` with `--tier gpu` in the matching test image. Require no skips or exposed serving port.
- **#20.** Verify cached linear settings and all seven pre-imported attention calls in one process in both switch-and-return orders. Reacquire the reader for instrumentation. Run `tests/gpu/test_attention.py` with the GPU tier. Compare fresh Mini TP1 4K workers in both profile orders. The old one-way probe alone is insufficient. Require identical streamed IDs, all 16 teacher top tokens, finite gaps strictly below 0.02 and all 11 isolation checks per arm. Untuned previously failed decisions 2 and 6 with gaps 0.164523 and 0.054758. Reproduce against main before attributing failure to the PR. Keep the gate unchanged even on a pre-existing failure. No timing on failed parity.
- **Mini fallback.** Use the verified default target without a draft. Test 511/512/513 and 767/768/769 at scheduled budgets 512 then 1,024. Compare three prompts per length, single and both batch orders, eight generated tokens and 72 streams in rising and falling length order. Require identical continuations, exactly one server queue and prefill metric increment per timed request, and valid TTFT and time per output token. Label the single budget order. No DSpark or 256K campaign.

## Closeout

After every job verify private exports, record the exact commit, wheel, model, hardware, orders, counter deltas, timings, medians and ranges, failed or skipped checks, peak allocation and free memory. Keep traces separate from timings. Disable experimental switches, restart clean controls and verify known outputs, zero counters and device release. Keep the existing Mini route unchanged. A test rollback cannot certify live deployment recovery.

Stop the retained machine normally as soon as no useful work remains. Confirm the provider activity and refreshed stopped state. Report any uncertainty immediately. Post dated, sanitised evidence on the corresponding PRs after shutdown, with per-issue rounds and outstanding gates. Preserve drafts pending relevant qualification, repository checks and review. No merges or production changes.
