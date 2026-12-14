# Mini diagnostics and same-session retesting on one MI210

For a session that includes other GPU work, use [the budget diagnostics](#budget-diagnostics-alongside-other-tests). For a quick decision on DSpark alone, use the [short plan](#short-dspark-plan). Submit one GPU job at a time to preserve isolation. End the session when useful work and immediate retests are complete, or when the shutdown window requires it.

The prior parity run removed the score errors on the 16-token check and passed isolation, named tool choice and the original low-effort recall case. Two different requests hit their limits in both modes. Screening case 5 with effort none produced the desired JSON without closing the frame at 256 tokens. Tool choice none used all 128 tokens without reaching visible text. Neither result qualifies.

## Budget diagnostics alongside other tests

The `budgets` plan runs 23 jobs. It replaces the older full plan's cutoff and marker-score probe with the [five original controls and nine thinking allowances](#short-dspark-plan). Runtime checks, registration and GPU smoke come first. Review the redacted `reasoning.zip` on CPU while the supervisor continues independent expert, projection, architecture, trace, chunk and model checks on the GPU. If the originals fail, the supervisor records that failure and blocks DSpark smoke, eager and graph. Other failures can block their own dependants. The final queue reports incomplete qualification even if every independent test passes.

Use both verified archives and the [diagnostic supervisor](#prepare-the-build). From the clean extraction, generate the plan below instead of `full`. Compare it with the reviewed local copy. Bind **all three** fields `diagnostic_full`, `diagnostic_budgets` and `diagnostic_plan` in the fresh private limits before hashing. Keep the same authorisation, watchdog, transfer and shutdown requirements. Start no second queue.

```bash
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python3 scripts/mi210/diagnostics.py plan "$b/checked" budgets > "$b/budgets.json"
```

After verifying the exported ZIP and checksums, select the redacted `receipt.json` containing the five originals and `budgets`. With `receipt` set to that file, run the following locally from the same revision.

```bash
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python3 -m scripts.cpu_responses --reasoning "$receipt" --markdown
```

Start with 192 thinking tokens for JSON and 64 for no-tool. Check whether the unchanged prefix reaches END at generated offsets 194 and 66 respectively, then inspect reopening, content, calls and natural stopping. These are hypotheses from historical traces. A successful variant cannot repair a failed control. Stage any fix separately and retest on a fresh, verified build after the current queue ends. Keep the benchmark and its evidence immutable.

## Short DSpark plan

Build the [offline pair](mi210-parity.md#prepare-offline) from the current checkout. This plan needs no fusion sites. From a fresh Linux extraction, review the following offline plan and compare it with the one generated on the authorised guest. Keep the output outside the extraction.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
sha256sum -c SHA256SUMS --quiet
python3 scripts/parity-handoff.py verify
python3 scripts/mi210/reasoning.py plan short > ../short.json
```

Follow the [bounded guest procedure](mi210-parity.md#bounded-guest-runner) with fresh authorisation and verified shutdown protection. Include the reviewed `reasoning` and `reasoning_plan` values from `short.json` in the private limits before hashing. Use `python3 scripts/mi210/reasoning.py watch "$run"` for the watchdog and, after it is armed, `python3 scripts/mi210/reasoning.py queue "$run"` for the queue. The base runner alone omits the reasoning gate.

The 18 jobs start with runtime checks, registration and a single ordinary eager Mini server at 4K, TP1, BF16, prefix cache off. Run all five locked controls before the nine diagnostic requests. Only `thinking_token_budget` changes on the latter. Keep tool use disabled and compare the server's rendered IDs with the originals.

| Control | Output limit | Thinking allowances in order | Success criterion |
|---|---:|---|---|
| JSON screening 5, effort none | 256 | 192, 224, 128, 64, 0 | Correct JSON, no calls, complete frame and natural stop |
| Tool choice none, effort low | 128 | 64, 32, 16, 0 | Visible text, no raw or parsed call, complete frame and natural stop. Score the helium symbol separately |

Inspect the redacted `budgets` rows in the reasoning export. Compare the prefix before the expected intervention, the END position, total reasoning, longest block, reopening, completion and elapsed seconds. A new thinking block can consume more tokens. Zero tests immediate closure of each block. It cannot guarantee a direct answer. The nine rows have no admission authority. Preserve failed receipts. If either original truncates or another original fails, the remaining 15 jobs are blocked, including all three DSpark stages.

After all five originals pass, retain every ordinary prerequisite in the original order, then the unchanged cache-off smoke, eager and graph comparison with seven proposals. The short queue contains no long-context or fusion jobs. The 256K and 1M commands later in this file remain deferred.

## Prepare the build

Keep the personal ledger, original results, inputs and credentials private. Use the [existing machine and shutdown procedure](mi210-next.md#control-the-rental) with fresh session terms. The archive named in that earlier procedure predates this runner. Use a new verified extraction built as follows. Set `b` to a new absolute directory and use a checkout that includes the diagnostic runner and its CPU tests.

```bash
set -euo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1
mkdir "$b"
for name in measured mini-parity; do
    python3 -m cdna2.stage --offline --profile "$name" --output "$b/pair/$name"
done
for arm in A activation B; do
    python3 -m cdna2.stage --offline --profile mini-parity --mini-fusion "$arm" --output "$b/experts/$arm"
done
python3 scripts/parity-handoff.py pack "$b/pair"
tar -C "$b/experts" -czf "$b/experts.tar.gz" A activation B
cd "$b"
sha256sum experts.tar.gz > experts.tar.gz.sha256
sha256sum -c pair.tar.gz.sha256 experts.tar.gz.sha256
mkdir src checked
tar -xzf pair.tar.gz -C src
tar -xzf experts.tar.gz -C checked
cd src
sha256sum -c SHA256SUMS
python3 scripts/parity-handoff.py verify
python3 scripts/mi210/diagnostics.py plan "$b/checked" full > "$b/full.json"
```

The base archive still contains the 17 original jobs with execution disabled. The [diagnostic runner](../scripts/mi210/diagnostics.py) verifies the three separate sites against the embedded parity control, including their wheels and source changes. Use the control and diagnostic builds from the same source revision. Verify the expected outer hashes before extracting on the host, then repeat verification and plan construction there. Compare both plan files with the reviewed local identities. Record the base archive hash and plan file hash as usual. Bind `diagnostic_full` and `diagnostic_plan` from the reviewed expanded plan into the new limits file **before** binding protection to its hash. The optional `component` selection ends after architecture and has no draft jobs.

## Run and investigate

On an authorised host follow the [bounded supervisor protocol](mi210-parity.md#bounded-guest-runner) with the pinned offline image, verified Mini assets, one MI210, TP1, 4,096 context and BF16 KV. Use the following entry points in the two separate persistent services, from the verified source directory. Use absolute paths for the checked expert directory and the external private run directory.

```bash
python3 scripts/mi210/diagnostics.py watch "$b/checked" "$run"
# Verify the armed watchdog before starting the queue service.
python3 scripts/mi210/diagnostics.py queue "$b/checked" "$run"
```

1. Inspect the original cases, low-effort and named controls, the two diagnostic request variations and final marker scores in the reasoning receipt. For each unterminated cutoff, the additional raw completion starts eight tokens before the boundary. Require those eight IDs to agree before interpreting any new marker offsets. Offset zero is the first token after the original limit. A mismatch is a new prefill/decode witness. A match followed by END and EOS suggests missing space for framing. Neither a continuation nor a changed request counts towards the original pass criteria.
2. Check the control and three isolated [expert probes](../cdna2/fusion_probe.py) across seven token counts and both weight formats. Require exact intermediate bits in eager mode, isolated rows and replay with changed inputs. Compare each variant against the unchanged control. If A fails, compare the activation-only result to separate activation errors from quantisation or projection errors. Inspect the cancellation witness for B. The component checks confer no serving qualification.
3. Inspect the 16 projection fixtures. Compare `waves-3` and `waves-3-nv16` only for the two one-token NVFP4 cases. Each timed variant must pass eager and replay equality first. Keep these kernel timings separate from model throughput.
4. Let ordinary architecture, trace, chunking and both model suites collect evidence even after a reasoning failure. Keep all [original thresholds](mi210-parity.md#decisions). Paired DSpark still needs all original prerequisites and the five reasoning controls. [End-to-end fusion](../MINI-FUSION.md) retains its independent accuracy and profiling requirements.

Preserve the first failure. Prepare small fixes in a separate source copy while unaffected jobs proceed. Use fresh checksums, control comparisons, results and caches for any changed code. After verifying the previous queue has ended and the device is idle, bind a fresh supervised run to the same authorised boot and remaining deadlines. Carry forward cumulative transfer and storage usage. Reproduce the failing case before broader confirmation. Never resume an interrupted queue, alter existing receipts, restart the VM for a retry or change serving defaults. Check redacted exports and confirm provider shutdown as in the [closeout procedure](mi210-next.md#finish).

## Separate follow-up jobs

Keep the original 23 results and their eligibility decisions. The following jobs have separate receipts. Use the same supervised single-device environment. Bind the scripts, site, arguments, deadlines and checks before admission. The commands below are Python arguments inside the pinned image. For helpers under `scripts/mi210`, mount that verified directory read-only at `/helpers`. Use `PYTHONPATH=/workspace:/opt/cdna2:/workspace/tests`. The base runner already mounts `tests` read-only.

- After the worker, architecture and device checks pass, run `tests/inkling_helpers/mini_response.py MODE CACHE` with the parity control. Use a fresh server for each combination of `eager` or `decode-graph` and cache `0` or `1`. Require full graph replay evidence where requested. The two headroom requests change only `max_tokens` to 320 and 192. Compare every generated ID up to the old cutoff against the historical digest. In the separate answer-first requests, continue an empty assistant text frame using `continue_final_message=true` and `add_generation_prompt=false`. Require the locked prompt plus exactly MODEL and TEXT, retain the original token limits and validate the combined frame. Score strict JSON, exact strings and whole words using the original application rubric. For no-tool, record presence of the helium symbol separately from the native contract. Inspect the 14 checks per receipt individually. A successful measurement can contain failed answers.
- After the corresponding real-weight equality probe passes, run `/helpers/expert_steps.py ARM --checkpoint /model --output /results/step-ARM` with that arm's verified site and private kernel cache. Use `A`, `activation` and `B` separately. Each compares two graphs in the same process. A and activation measure capped SwiGLU through W2. B measures only the final routing reduction. Recheck exact BF16 output in eager and after mutating the captured input. Alternate the timing order across 20 samples. Results exclude routing and W13. Never combine the measured savings into a throughput prediction.
- Run `/helpers/small_rows.py /results/small-rows/receipt.json` on the measured site after verifying that its attention source matches stock. It uses synthetic BF16 inputs with the geometry of one Small TP8 rank. Compare local and full attention with the independently accumulated FP64 result using BF16-rounded inputs. Check isolated, reversed and mixed rows, then negate the values of just one request and require the other output to remain identical. This measures a single operation on one device.
- For the [Tiny Ergo replay](../TINY-ERGO.md), mount only its verified public fixture and CPU reference read-only in its own container. Run the separate synthetic grouped expert checks for Small and Ergo using [the existing screen](../cdna2/expert_gpu.py). Keep device and reference evidence separate from the Mini model gates.

### Inkling follow-ups

Use short prompts and isolated operations for tuning. Confirm changes to attention, retention or memory use at 256K and keep that workload in release qualification. Reserve the 1M commands below for reproducing the baseline. Further 1M runs are paused until long prefill or cache capacity improves.

For an initial speed screen after component checks, use `-m cdna2.bench run --checkpoint /model --output /results/screen --mode decode-graph --serial-only --engine 0` as Python arguments in a fresh output directory. This checks three isolation geometries, warms up three times and measures five serial streams. Treat a single prompt and start as a screening result.

For the short comparison use [the serial helper](../scripts/mi210/short_pair.py) with the measured site as the historical timing control and Mini parity as the candidate. Use fresh servers in the order measured 0, parity 0, parity 1, measured 1. Give each site its own output directory and compilation cache. Each invocation takes `/helpers/short_pair.py /results/short-SITE INDEX` as Python arguments. Engine 1 reads engine 0 from the same site's directory. The underlying benchmark verifies the checkpoint, runs the full isolation matrix, then measures one client with caching off, a 4,096-token context, 512-token chunks, greedy sampling, a 1,024-token prompt and 128 output tokens. The second start changes the prompt.

Keep three warmups and five timed streams per start. Require at least 635 size-one FULL steps per start. Check the server command, all prompt digests and all generated token digests against the original measured run. Report median reciprocal time per output token across the ten timed streams, first-token latency, total time and application failures separately. If any generated digest differs, report each rate separately and investigate the changed output before claiming equivalent performance. Keep these diagnostic rates separate from cached turns, speculative rates and production approval.

Run these as isolated jobs under the same supervision. Keep the 4K correctness gates, architecture checks, verified workers and model files as prerequisites for interpreting results. Select an unused output for each job. A valid measurement can record an incorrect answer. For a standalone follow-up controller, call `diagnostics.allow_followups(exporter)` before creating redacted exports. Include only the bound job names in the job allowlist.

| Verified site | Python arguments inside the image | What to check |
|---|---|---|
| Mini parity | `/helpers/held_out.py /results/heldout` | Six new JSON descriptions at 256, 320 and 512 tokens, plus six new tool-choice-none cases at 128, 192 and 512. Compare prompt hashes, output prefixes, native stops, full JSON objects and exact element symbols. Never invoke tools. |
| Mini parity | `/helpers/held_out.py /results/symbols --direct-symbols` | Change only the wording of the six element questions. Keep the functions available, disable calls and ask for the symbol alone. Score native completion, presence of the right symbol and exact text separately. |
| Mini parity | `/helpers/short_reduce.py /results/merge/receipt.json` | Screen a tiled reduction for one live decode token with a 4K cache. Require exact FP32 and BF16 output at nine lengths. Time only survivors after a changed-input graph check. |
| Mini parity | `/helpers/long_prefill.py /results/parallel/receipt.json --compare --warmup-batch` | Require identical BF16 bits at sampled decode positions, zero padding and the same full output for each of four physical split counts. Compare a 16-request batch with isolated queries and repeat after graph capture with 31 active tokens. |
| Mini parity | `/helpers/long_decode.py /results/decode/receipt.json` | Check identical partials, FP32 gated values, BF16 outputs and changed-input graph replay. Measure matching launch settings on one and two synthetic decode rows at 4K and 256K. |
| Measured | `/helpers/long_cache.py 262912 /results/default --max-num-batched-tokens BUDGET` | Check the cold response and first branch without adding retention. Preserve a mismatch and stop that job if the engine recomputes the history. |
| Measured | `/helpers/long_cache.py 1048576 /results/admission` | Inspect group-aware BF16 capacity. This invocation sends no generation request. |
| Measured, then Mini parity | `/helpers/long_cache.py 262912 /results/retain --max-num-batched-tokens BUDGET --retention 16384` | For the second site use a fresh output and append `--parity`. Require the bounded prefill check first. Compare cold, branched and replayed outputs separately. |
| Measured | `/helpers/long_cache.py 262912 /results/time256 --max-num-batched-tokens BUDGET --retention 16384 --timing` | Record one cold stream, three warmups and ten distinct warm turns, then check retrieval with normal stopping. |
| Measured | `/helpers/long_cache.py 1048576 /results/time1m --retention 261952 --timing` | Only after verifying admission and the 256K stream procedure. The interval divides the 1,047,808-token history into four equal parts. |
| Measured, deferred | `/helpers/long_cache.py 262912 /results/edit16 --max-num-batched-tokens BUDGET --retention 16384 --boundaries` | Repeat with a fresh output and interval 4096. Remove 1, 64, 4,096, 8,193 or 16,383 tokens from the history, append a fresh question and require reuse through the preceding checkpoint. |

### Prefill budget scan

Run [the scan](../scripts/mi210/prefill_scan.py) on Mini parity with one client, TP1, BF16, prefix caching disabled, a fixed 8,320-token context and size-one decode graph capture. Start a fresh server per budget. Within the same verified build, reuse the kernel cache. The first scan used **512, 8192, 2048, 4096, 1024**. For the repeat, set `N` to **512, 4096, 2048, 8192** in order. Pass `/helpers/prefill_scan.py /results/budgetN --max-num-batched-tokens N` as Python arguments inside the isolated image. Only the budget changes. Check the effective scheduler values, server command, worker and replay evidence. Record device memory throughout each job.

Each launch alternates the order of 1,024- and 8,192-token prompts. Discard one warmup per length and report the median of three measured streams per length, with 32 generated tokens per request. Use `prefill_scan.compare` on the receipts, including the control. Check all output IDs against the control via their digests before ranking latency. A discrepancy requires investigation. Report time to first token, time through the last event and decode separately. Verify a winner in repeated, reversed order before adopting it. If the 8,192 budget clearly improves on 4,096, use `--upper` for **both** 8,192 and 16,384 in a separate scan with 16,384 input tokens and a 16,512-token context.

For a future 256K confirmation replace `BUDGET` in the table with an explicit, tested value above 512. Use one sequence. The launcher rejects a missing budget or 512 at that length. The new limit on concurrent sequences also changes peak workspace and graph capture, so rerun the matched control when comparing configurations. Keep 1M paused.

The [cache test](../scripts/mi210/long_cache.py) uses one synthetic, token-counted history in the native low-effort frame, with codes near the beginning, middle and end. Each question branches at the first token after that history. Verify the returned prompt IDs, exact visible codes, final END and EOS, absence of calls and the live 64-token cache alignment. A repeated first question should reuse another 448 tokens. Report its output hash and maximum difference in chosen-token log probabilities when all IDs match. This comparison covers one generated path. It cannot replace independent fixed-target scoring.

Only the fixed-length streams ignore EOS. Each uses 512 new input tokens and 256 generated tokens. Compute time to first token from the loopback client, including transport of the entire prompt. Decode rate uses the remaining 255 token intervals. Discard a timing comparison if the returned prompt or usage differs, if the stream is incomplete or if the engine reuses the wrong prefix. Keep a single-engine diagnostic separate from paired throughput qualification.

### Bounded prefill

At 262,912 maximum tokens, a full 512-token query chunk with 24 heads would require 26,047,217,664 bytes of FP32 partials. Even one KV head with three query heads exceeds the 1 GiB guard. The [Mini parity attention module](../plugin/profiles/mini_parity/ops/attention.py) divides a single oversized conversation into 128-query tiles, preserves absolute key positions and partitions whole KV groups. This preserves the relative-bias boundaries, logical 64-key tiles and reduction order. Smaller calls retain their existing path. The guard rejects an oversized multi-conversation split and any case where one query tile and one KV group exceed the limit. The measured site and draft kernels remain unchanged.

During warm-up the engine can send 16 two-token prompts through the decode entry point. The revised decode path also partitions KV groups when its scratch space would exceed the limit. It masks padded rows using the live device offsets so replay can change the number of active tokens. Long raw calls with at least 1,024 logical tiles distribute the same work over 128 physical splits.

## Device results on 13 December 2026

The 23-job development queue finished with 17 passes, three failures and three blocked jobs. The pinned runtime, GPU, attention witness and remaining architecture suites passed 226, 17, 10 and 367 tests respectively. Both model suites passed 11/14 with no skips. The additional reasoning job reproduced the two length stops. Smoke and both paired DSpark comparisons remained blocked. No new speculative rate or acceptance result was measured.

### Short graph comparison

The 12 December control E and the current measured profile have identical hashes for the 21 original backend source files and the same tuning settings. The additional draft module is inactive. Between today's two profiles, only `ops/attention.py` differs in the generated backend. The exact server command and both 1,024-token input sequences matched E. Each of the four fresh starts passed the full isolation matrix and at least 635 size-one FULL steps. Start order was measured 0, parity 0, parity 1, measured 1. Rates use the 127 intervals between 128 output tokens. There were ten timed streams and six warmups per build.

| One client, 4K limit, budget 512, no cache | Decode tokens/s | First token | Total | Low-effort applications |
|---|---:|---:|---:|---:|
| Measured E, 12 December | 37.663 | 0.665 s | 4.037 s | 10/11 |
| Measured, 13 December | 37.607 | 0.666 s | 4.043 s | 10/11 |
| Mini parity, 13 December | 35.539 | 0.679 s | 4.253 s | 11/11 |

All 2,048 generated IDs per build matched the historical reference via per-stream digests. The measured rate was within 0.15% of E. Mini parity was 5.50% slower by median matched ratio. The measured build again exhausted 256 output tokens on screening case 6, including 254 reasoning tokens. Mini parity passed that recall check. These low-effort checks are separate from the 14 model tests. The 256K numbers below cover a different prompt, generation length, engine capacity and cache policy.

### Mini responses

All 16 greedy winners matched the streamed and teacher-forced outputs in eager, graph and unsplit runs. The maximum absolute score difference was 0.00000775 in each run. All fixed-input replays and partials matched, with no differing activation among the recorded positions. The seven chunked prompts had worst isolation error 0.00000406. Each model mode passed all 11 low-effort application cases, including the 1,710-token prompt with 90 generated tokens. Cache-hit counts matched the four controls, with zero score change.

The follow-up used four fresh servers, one per combination of eager or graph and cache off or on. The 14 changed requests produced identical output hashes across all four servers.

| Request | Original | Larger limit, same prompt | Answer-first, initial limit |
|---|---|---|---|
| JSON screening case 5, effort none | 256 generated, including 227 reasoning tokens. The JSON matched but the frame remained open. | 258 of 320, including END and EOS | 35 of 256, correct JSON |
| Tool choice none, effort low | 128 generated, including 126 reasoning tokens and no visible answer | 173 of 192, visible answer and zero calls | 86 of 128, visible answer and zero calls |

Both longer completions matched **every original output ID** through the cutoff. The two raw replay windows also matched the last eight original IDs. Minimal reasoning finished the JSON request at 219 tokens but exhausted the no-tool budget. Answer-first finished all 11 application prompts yet omitted the requested code in screening case 3, leaving 10/11 correct in every configuration.

### Held-out requests

On a fresh 4K parity graph server with prefix caching off, all 24 increases in output budget preserved the complete shorter sequence as a prefix. Across 36 requests there were zero raw or parsed calls. The validator requires a visible response with valid native framing and an ordinary stop for the no-tool contract. A separate content check looks for the expected case-sensitive symbol as a whole word.

| Request | Limit | Clean completions | Expected content | Longest completed output |
|---|---:|---:|---:|---:|
| JSON descriptions | 256 | 5/6 | 5/6 | 247 |
| JSON descriptions | 320 and 512 | 6/6 at each | 6/6 at each | 263 |
| Function requested with calls disabled | 128 | 1/6 | 1/6 | 123 |
| Function requested with calls disabled | 192 and 512 | 6/6 at each | 1/6 at each | 175 |

All six length stops disappeared at the intermediate limits. Increasing them again to 512 did not change any output. The function prompts explicitly ask for a call while the API forbids it. A valid response can decline the request without giving the element symbol. Keep this content check separate from API compliance, and keep all original limits and qualification results.

The follow-up changed just the user text to ask for the symbol directly. The same functions were still declared and calls were still disabled. All six answers were exactly correct at 128, 192 and 512 tokens, with zero calls and 33–44 generated tokens including reasoning and closing markers. All 18 responses stopped normally and each element had identical generated IDs across the three budgets. This isolates a wording effect on these six examples. It does not demonstrate general tool enforcement.

### Prefill scan results

One MI210, ordinary Mini parity, BF16 KV, caching off, one sequence and an 8,320-token context. Each setting had its own server and shared the same verified kernel cache. The order was 512, 8,192, 2,048, 4,096, 1,024. For each length we discarded one warmup and timed three streams, generating 32 tokens each. All 40 streams matched their length's control prompt and output digests. Peak memory is the highest device sample over each entire launch.

| Budget | First token, 1K input | First token, 8K input | Decode tokens/s, 8K | Total, 8K | Peak MiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.683 s | 5.698 s | 34.59 | 6.594 s | 61,618 |
| 1,024 | 0.629 s | 5.229 s | 35.10 | 6.112 s | 61,794 |
| 2,048 | 0.629 s | 5.020 s | 35.07 | 5.904 s | 61,446 |
| 4,096 | 0.630 s | 4.964 s | 35.49 | 5.839 s | 61,536 |
| 8,192 | 0.627 s | 4.942 s | 34.65 | 5.838 s | 61,684 |

Use 4,096 as the leading candidate for a repeat. Relative to 512 it reduced 8K first-token latency by 12.9%. The 8,192 budget improved that by a further 22 ms (0.44%), with less than 1 ms difference in total latency and a 148 MiB higher sampled peak. The 2,048 setting is a useful comparison if memory is tight. This is one launch per setting and one repeated prompt per length. The small difference between the top two merits a reversed-order repeat before tuning beyond 8,192. Neither 16K nor a larger budget at 256K has been tested. The original 4K gate keeps its 512 budget.

### Long context

On the measured site, BF16 cache admission reported 1,165,901 tokens with a 262,912 context. The separate 1,048,576 launch reported 1,281,249 tokens. These are engine estimates for each configuration after allocation. The initial 1M stream was interrupted during prefill when the supervisor tried to inspect a temporary file that had already been renamed. After the accounting fix, the repeat was cancelled 52 minutes into the first request. Neither attempt produced a completed stream. There is no 1M speed or retrieval result. Tests of edits between 256K checkpoints were deferred to prioritise short prompts.

The historical 256K probe used a scheduler budget of 512, the same 262,144-token synthetic history and 512-token suffixes on two fresh TP1 graph servers. Suffix length is independent of scheduler budget.

| Request | Default interval 0 | Interval 16,384 | Generated |
|---|---|---|---:|
| First code, cold | 0 hits, 460.69 s | 0 hits, 460.62 s | 107 |
| Middle code, new suffix | 0 hits, 454.82 s | 262,144 hits, 5.65 s | 108 |
| Last code, new suffix | Stopped after cache miss | 262,144 hits, 10.66 s | 245 |
| Repeat first code | Stopped after cache miss | 262,592 hits, 4.76 s | 107 |

Times include the whole request through the natural stop. Both shared cases had identical prompt and output hashes across launches. All four lookups on the periodic server returned exactly the expected code. The repeat reproduced all output IDs with zero change in chosen-token log probabilities. The periodic interval retained a sliding-window checkpoint exactly at this branch point. A real conversation may end between checkpoints. The default run remains a cache-reuse failure.

The bounded prefill kernel passed both full-attention probes. Aligned and unaligned histories used 32 and 25 launches respectively. The maximum was 813,975,552 bytes of partials per launch. All 20 sampled rows matched independent single-query decode launches bit for bit and the padding stayed zero.

The first parity launch hit the guard during multi-request decode warm-up. The revised kernel passed the original 16 × 2 shape in two launches and the changed-input graph replay at 31 active tokens. The full output of each prefill probe was also bit-identical across the four split counts below. These are medians in milliseconds for one attention operation, with 12 samples per setting in rotating order.

| Prior keys and query rows | 1 split | 16 splits | 64 splits | 128 splits |
|---|---:|---:|---:|---:|
| 262,144 and 512 | 1,364.28 | 163.33 | 119.79 | 119.43 |
| 262,127 and 385 | 1,062.64 | 126.51 | 92.42 | 92.14 |

The revised build then completed the full 256K test, including graph warm-up. Each build used a separate fresh server, one cold stream, three warmups and ten measured streams. Each stream generated exactly 256 tokens. Cold time to first token includes any initial compilation during the request. Warm figures are medians. Peak device memory is the largest sample during the entire job.

| BF16, interval 16,384 | Cold first token | Cached first token | Cached decode | Cached total | Peak device memory |
|---|---:|---:|---:|---:|---:|
| Measured | 456.34 s | 1.695 s | 27.88 tokens/s | 10.84 s | 60,836 MiB |
| Mini parity | 485.32 s | 1.605 s | 20.39 tokens/s | 14.11 s | 62,083 MiB |

Each measured stream reused exactly 262,144 tokens. Both servers also returned all four correct visible codes with normal stopping, and the repeated question reproduced the same IDs and chosen-token scores on each server. All 18 prompt hashes matched across builds. Every generated sequence differed between builds, including the four lookups. Matching final answers therefore establish retrieval on this fixture only. Keep these timings separate from paired performance qualification.

### Component results

The [single-token merge experiment](../scripts/mi210/short_reduce.py) used 4K allocation, 1,088 active tokens and 30 samples of 32 replays of the whole attention operation. Widths 16, 32 and 64 failed the bit check at 832 visible keys for both local and full attention. The single-block 128-wide variant passed all nine lengths and changed-input replay. Median local latency fell from 28.43 to 27.41 µs, and full attention from 29.02 to 28.21 µs. The variant only covers a single live token and at most 64 partials. It is isolated from serving.

The isolated Mini parity attention probe varied physical splits and merge warps on synthetic data. The 2-, 4- and 8-warp merges each failed the exactness check on every shape. With one warp, the best tested split count for a single 4,096-token query was 64 (61.00 µs versus 63.29 µs at 26). For two queries the default 13 splits was fastest at 94.74 µs. At 262,912 tokens, 256 splits gave 2.384 versus 2.505 ms for one query and 4.564 versus 4.849 ms for two. Each figure is the median of 20 device samples of eight graph replays. These timings cover one full-attention operation. The serving settings are unchanged.

A, activation-only and B each matched all 14 real-weight control fixtures, including intermediate bits, isolated rows and graph replay on changed data. At one token the existing three-wave projection beat the narrow NVFP4 tile in both W13 (86.63 vs 166.65 µs) and W2 (46.64 vs 87.00 µs).

| One-token graph operation | NVFP4 control → variant | MXFP8 control → variant |
|---|---:|---:|
| Activation and W2, fused preparation (A) | 89.11 → 55.80 µs | 86.68 → 56.08 µs |
| Activation and W2, activation-only | 81.53 → 55.52 µs | 81.37 → 58.79 µs |
| Final eight-slot reduction (B) | 6.75 → 2.10 µs | 6.68 → 2.04 µs |

Each row used its own in-process control. In a further direct comparison using `A --vs-activation`, A had a lower median on seven of eight shapes. For NVFP4 at one token A won 11 of 20 pairs. On MXFP8 at eight tokens the activation-only path was marginally faster. Qualification and full-model performance remain open.

The separate Small BF16 check passed isolation and the stated numerical tolerance at lengths 270,336 and 1,025 together. Maximum absolute differences against the FP64 calculation were 0.00339 local and 0.00441 full. Both differ from exact rounded BF16. The three synthetic expert screens passed 135 stage checks. The [Tiny Ergo device replay](../TINY-ERGO.md#mi210-replay-on-13-december-2026) did not match all CPU intermediates.
