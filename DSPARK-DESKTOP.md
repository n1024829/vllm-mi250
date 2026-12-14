# Mini DSpark on the desktop

## Native workload rehearsal

**14 December 2026.** The [fixed MI210 test](README.md#mi210-results) matched all ordinary and speculative output IDs. The [12-workload study](configs/dspark-workloads.json) now has a separate [version 3 verifier](scripts/dspark_native_proof.py). Only its CPU rehearsal has run. The inputs were the locked native token sequences, including two held-out requests. A scripted scheduler and draft worker produced the output tokens, callbacks and timings. No native-workload speed or acceptance estimate follows from this rehearsal.

| Concurrent requests | Modes rehearsed | Measured batches per start, three repeats | Five repeats |
|---:|---|---:|---:|
| 1 | Eager and decode graph | 36 | 60 |
| 2 | Eager and decode graph | 18 | 30 |
| 4 | Eager | 9 | 15 |
| 16 | Eager | 3 | 5 |

Each mode ran two starts per method in reversed order, with three additional single-request warmups excluding held-out inputs. At 16 requests, four prompts repeat with distinct request owners. The screen rejected all 16 injected faults. The five-repeat serial graph export retained 120 pairs and two verified draft summaries without private token arrays or per-step output digests.

The [recorder](cdna2/dspark_observe.py) waits for scheduler and worker returns after each cohort, outside stream timing. The verifier binds admissions to prompt hashes, checks emitted token slices against the client streams, and follows rollback, terminal steps and late returns. A speculative step can accept more tokens than the response commits at EOS or the cap. The counters count pre-trim acceptance. Retired slots receive no acceptance credit. Every measured cohort needs live verification at its requested width, even when no proposals are accepted. The [fixed verifier](cdna2/dspark_proof.py) keeps its own forced-length and positive-acceptance requirements.

To repeat offline, point `INPUTS` at the private rendered file with the [pinned digest](scripts/dspark_pair.py) and use fresh ignored output directories. The dry plan does not read device state.

```bash
python -m scripts.dspark_device --mode decode-graph --concurrency 2 --repeats 3
python -m scripts.dspark_fake runs/native-screen --inputs "$INPUTS" --repeats 3
python -m scripts.dspark_fake runs/native-confirm --inputs "$INPUTS" --repeats 5
python -m pytest --tier cpu -q tests/tiers/cpu/test_dspark_native_proof.py tests/tiers/cpu/test_dspark_native_study.py
```

Replay on the originating platform so absolute model and MTP paths retain their meaning. Keep the raw study private. The [handoff](prompts/dspark-handoff.md) describes admission, supported graph sizes and the separate cache probe.

## Real-weight CPU observations

The earlier two-step study used the ten non-held-out inputs. All ten stopped inside reasoning before visible text, a tool call or EOS. Its acceptance counts describe real CPU model forwards. The 12-input synthetic rehearsal above tests the recording and verification code separately.

Twenty steps proposed 140 tokens. **83 were accepted (59.29%, 4.15 per step).** One step accepted zero and five accepted all seven. Unconditional acceptance at proposal positions 1–7 was 95%, 75%, 70%, 70%, 45%, 35% and 25%. The staged AMD model with CPU primitives and the independent draft calculation agreed on all proposed IDs. They differed numerically, with up to 1.0 absolute difference at a sampled hidden element.

**All 113 committed IDs matched twice.** Each case passed the full-prefix teacher check and a fresh target-only replay generating one token per forward from its own greedy prefix. Neither draft comparison nor either target check had a first mismatch in any category. The rejections below are ordinary speculative corrections.

| Category | Case | Input | Accepted prefixes | Accepted / proposed | First rejection, step / position | Committed |
|---|---|---:|---|---:|---|---:|
| Prose | lake | 24 | 4, 1 | 5 / 14 | 1 / 5 | 8 |
| Prose | edit | 24 | 7, 7 | 14 / 14 | None | 17 |
| Code | square | 22 | 4, 7 | 11 / 14 | 1 / 5 | 14 |
| Code | sql | 22 | 4, 0 | 4 / 14 | 1 / 5 | 7 |
| Maths | product | 21 | 4, 1 | 5 / 14 | 1 / 5 | 8 |
| Maths | discount | 27 | 4, 1 | 5 / 14 | 1 / 5 | 8 |
| Reasoning | race | 30 | 6, 6 | 12 / 14 | 1 / 7 | 15 |
| Reasoning | boxes | 33 | 1, 2 | 3 / 14 | 1 / 2 | 6 |
| Tool selection | temperature | 88 | 7, 5 | 12 / 14 | 2 / 6 | 15 |
| Tool selection | time | 89 | 7, 5 | 12 / 14 | 2 / 6 | 15 |

Positions in the table start at one. The private summary uses zero-based offsets. A rejection is the first difference from the verifying target in a proposal block. The target supplies the correction or, after seven accepts, the bonus. The initial anchor adds one ID per case.

| Category | Accepted / 28 | Per step | Position counts out of four | Fresh greedy match |
|---|---:|---:|---|---:|
| Prose | 19 | 4.75 | 4, 3, 3, 3, 2, 2, 2 | 25 / 25 |
| Code | 15 | 3.75 | 3, 3, 3, 3, 1, 1, 1 | 21 / 21 |
| Maths | 10 | 2.50 | 4, 2, 2, 2, 0, 0, 0 | 16 / 16 |
| Reasoning | 15 | 3.75 | 4, 3, 2, 2, 2, 2, 0 | 21 / 21 |
| Tool selection | 24 | 6.00 | 4, 4, 4, 4, 4, 2, 2 | 30 / 30 |

The lake pilot reproduced exactly and is counted once. The old raw-text controls remain available without a manifest. Existing hash-linked local receipts showed 14/14 counting, 1/14 prose and 3/14 code with greedy parity. They were inspected separately. The new study uses the [manifest](configs/dspark-workloads.json), locked tokenizer and extracted vLLM native renderer. Two held-out prompts only enter the device suite. The packed CPU target is uncalibrated against MI210. It recomputes the prefix with caching disabled, including in the independent process.

## Device decision

Keep ordinary decoding as the default. With the optional 64-token reserve, all five original controls and both model suites passed. The 14 December fixed comparison resolved the earlier observer refusal using explicit K=0 storage evidence and matching asynchronous returns. The new workload study needs fresh [version 2 admission](prompts/dspark-handoff.md#admission-and-order) before any version 3 device runs. The [desktop scheduler witness](scripts/dspark_skip.py) remains useful for the original failure.

The measured ordinary 256K run reused 262,144 tokens with periodic retention of 16,384, missed the first branch at the default interval, and reused 262,592 on exact repeat with periodic retention. The first parity retention run failed. The [bounded prefill repeat](prompts/mi210-diagnostics.md#bounded-prefill) subsequently retrieved all four codes on both builds. All 18 generated sequences differed across builds. The [cache analysis](prompts/dspark-cache-notes.md) traces every pass and draft owner and separates simulated hit lengths from actual device evidence. The [GPU handoff](prompts/dspark-handoff.md) gives admission checks, private job arguments, failure conditions and graph limits. No server, VM or GPU was used here.

## Cost model

Run [the calculator](scripts/dspark_cost.py) with `historical` and the checked local comparison JSON, `hypothetical` and [the labelled examples](configs/dspark-hypothetical.json), or `measured` and a complete private device run directory. Supply a fresh output JSON as the last argument. Measured input replays the paired evidence checks. Every sample stays grouped by workload, mode and concurrency. Throughput is total output tokens divided by shared elapsed wall time. Peak HBM is the maximum sampled over that engine including startup.

The old matched eager T pair at 1,024/128 had 4.179 → 23.210 decode tokens/s, 0.662 → 0.904 s to first token, 31.056 → 6.383 s total and 59.377 → 59.469 GiB peak. Ten measured pairs and six warmups matched 2,048 IDs. The median paired decode ratio was 5.477×. Dividing the two marginal median rates gives a different ratio. The summary did not report aggregate throughput or measured combined step cost. These remain missing. This eager control offers no comparison to the separate historical 37.66 graph result.

For output length L, the constant-rate estimate uses TTFT + (L − 1) / decode rate. The 0.242056 s historical penalty divided by the per-token saving gives a crossover at **three generated tokens** after rounding up the intervals and adding the first token. This is an extrapolation within that old short workload, never a 256K prediction. Ties, no recovery and finite short-only ranges are explicit.

With ordinary cost C and combined draft plus verification cost D, a full step yields 1 + a tokens on average. The continuous break-even requirement is max(0, D/C − 1) accepted proposals per step. Over seven is impossible and exactly seven only ties at perfect acceptance. The finite estimate charges ceil((L − 1)/(1 + a)) whole blocks and includes TTFT. The finite threshold assumes a uniform integer number of accepts and counts how many full steps fit in the ordinary latency budget. A variable acceptance distribution can change the tail. Where available, the measured serial estimate divides post-first wall time by verified steps and includes scheduling, transport and the final partial block. It is descriptive, with no independent kernel timing. Missing values remain null.

## Offline verification and reproduction

The following counts, site hashes and commands describe the original desktop study. See the [current checkout and package checks](TASKS.md#desktop-work-completed) for the 14 December integration.

* **383 CPU tests and three subtests passed.** The targeted rerun passed 85 tests drawn from that suite. All **66 draft CPU tests** passed. The staged entry point, loader separation, Mini feature taps and synthetic Mini and Small models passed offline checks.
* **Cache evidence.** Ten synthetic hybrid lookups and 64 slot cases passed. With real MTP weights but synthetic target features, both suffixes after a 1,088-token shared prefix matched cold draft IDs in both request orders. Maximum visible KV and proposal hidden-state error was zero. Actual device writes, eviction, overlap and capacity remain open.
* **Simulated engines.** The unchanged comparison rehearsed smoke, eager and graph with reversed starts and rejected an ID mismatch. The new rehearsal used all 12 rendered inputs, mixed lengths, natural stops, framed tool calls and verified zero acceptance. It passed eager at concurrency 1, 2, 4 and 16 and graph at 1 and 2. Graph at 4 and 16 is unsupported. All 16 injected faults prevented a paired result for the failing run. Separate tests covered a cache hit, a miss, ineffective reset, changed IDs and missing proposal calls. No simulated timing is a performance result.

The desktop study used `codex/dspark-desktop` from `1fc11749a5593546d0b686093435f7bb2957ee6b`. The merged checkout also includes ordinary long-context guards, bounded prefill and the [short reasoning queue](prompts/mi210-diagnostics.md#short-dspark-plan). The DSpark follow-up retains the 4K interface.

The staged site had an older runtime manifest (schema 2 versus 3). Its draft and ops matched the checkout byte for byte. I used a fresh checked offline build. The study started before the opt-in worker logging change. The final measured build repeated with identical site and wheel hashes. Both measured and parity passed the pinned 3,745-file source check and 80-import compatibility check.

| Input | Revision or SHA-256 |
|---|---|
| Mini and MTP revision | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| Target weights | `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |
| Separate 54-tensor MTP | `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` |
| Staged draft Python | `3f8166db61f393a3a2547a181af759718bb6983f30f4a7121946921196321e57` |
| Native inputs including held-out | `6ee8935e2be0c84b9a94b020841f1129564087ddf4d75437fb711c2ca4c476e2` |
| Measured site | `9b6622a0b82d2140e589a47776bb5ce10c01a35eb2baf726f7d867c59527bb93` |
| Mini parity site | `c2889f79fdbf689613351dc825e6366a786f0f22cf4f3f3d592567b96cebd4fe` |

The desktop had 16 logical CPUs at 25% load, about 16.2 GiB free RAM and 388 GB free disk at the initial check. The model runs used one process at a time and four threads, Python 3.14.4, torch 2.15.0+cpu, transformers 5.25.1, tokenizers 0.23.3, NumPy 2.5.4 and safetensors 0.8.0.

The [PowerShell script](scripts/dspark-desktop.ps1) collects the commands into a sequential rerun using the final site. I ran the component commands individually while the study progressed. From this worktree, set the two variables to the original checkout and the historical eager comparison file. The latter argument is optional. Choose a fresh name.

```powershell
pwsh -File scripts/dspark-desktop.ps1 -InputRoot $originalCheckout -Name dspark-repeat -HistoricalComparison $checkedEagerComparison
```

Keep the ignored `runs/dspark-desktop/` private. It contains `commands.json`, `provenance.json`, `pilot/`, `study/`, `greedy/`, `summary.json`, `inputs.json`, build manifests, test logs and XML. The cache witnesses are `hybrid.json`, `slots.json`, `skip-observed/summary.json` and `weighted.json`. `original-checked/simulation.json` and `rehearsal-verified.log` are simulated. `historical.json` and `hypothetical.json` have distinct source labels. The handoff requires fresh device evidence.
