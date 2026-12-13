# Mini DSpark on the desktop

**The short CPU sample shows acceptance inside reasoning frames. It cannot establish a conversational speedup or preservation of cached history.** All ten native prompts reached the two-step limit before visible text or a tool invocation. No model EOS, length exclusion or execution error occurred. No tool ran. Public speculation, caching defaults, vendored code, pins and the fixed benchmark remain unchanged.

## Real-weight CPU observations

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

**Keep DSpark off.** The original checkout's latest ordinary results still fail the unchanged limits. The JSON frame remained open at 256 tokens. The no-tool response had no visible answer at 128. Longer diagnostic requests finished at 258 and 173 respectively. The smallest next device check is to reproduce the two original requests with their controls on the selected ordinary Mini build. Require all five reasoning controls and all existing prerequisites before the unchanged cache-off smoke.

A [desktop scheduler witness](scripts/dspark_skip.py) also found a likely evidence blocker. The original classifier refuses a null execution mode even on a legitimate scheduled zero-proposal call. Retain the failure if reproduced. The follow-up harness records explicit K only under its own marker and never counts those calls as successful proposals.

The measured ordinary 256K run reused 262,144 tokens with periodic retention of 16,384, missed the first branch at the default interval, and reused 262,592 on exact repeat with periodic retention. The separate parity retention run failed. The [cache analysis](prompts/dspark-cache-notes.md) traces every pass and draft owner and separates simulated hit lengths from actual device evidence. The [GPU handoff](prompts/dspark-handoff.md) gives admission checks, private job arguments, failure conditions and graph limits. No server, VM or GPU was used here.

## Cost model

Run [the calculator](scripts/dspark_cost.py) with `historical` and the checked local comparison JSON, `hypothetical` and [the labelled examples](configs/dspark-hypothetical.json), or `measured` and a complete private device run directory. Supply a fresh output JSON as the last argument. Measured input replays the paired evidence checks. Every sample stays grouped by workload, mode and concurrency. Throughput is total output tokens divided by shared elapsed wall time. Peak HBM is the maximum sampled over that engine including startup.

The old matched eager T pair at 1,024/128 had 4.179 → 23.210 decode tokens/s, 0.662 → 0.904 s to first token, 31.056 → 6.383 s total and 59.377 → 59.469 GiB peak. Ten measured pairs and six warmups matched 2,048 IDs. The median paired decode ratio was 5.477×. Dividing the two marginal median rates gives a different ratio. The summary did not report aggregate throughput or measured combined step cost. These remain missing. This eager control offers no comparison to the separate historical 37.66 graph result.

For output length L, the constant-rate estimate uses TTFT + (L − 1) / decode rate. The 0.242056 s historical penalty divided by the per-token saving gives a crossover at **three generated tokens** after rounding up the intervals and adding the first token. This is an extrapolation within that old short workload, never a 256K prediction. Ties, no recovery and finite short-only ranges are explicit.

With ordinary cost C and combined draft plus verification cost D, a full step yields 1 + a tokens on average. The continuous break-even requirement is max(0, D/C − 1) accepted proposals per step. Over seven is impossible and exactly seven only ties at perfect acceptance. The finite estimate charges ceil((L − 1)/(1 + a)) whole blocks and includes TTFT. The finite threshold assumes a uniform integer number of accepts and counts how many full steps fit in the ordinary latency budget. A variable acceptance distribution can change the tail. Where available, the measured serial estimate divides post-first wall time by verified steps and includes scheduling, transport and the final partial block. It is descriptive, with no independent kernel timing. Missing values remain null.

## Offline verification and reproduction

* **383 CPU tests and three subtests passed.** The targeted rerun passed 85 tests drawn from that suite. All **66 draft CPU tests** passed. The staged entry point, loader separation, Mini feature taps and synthetic Mini and Small models passed offline checks.
* **Cache evidence.** Ten synthetic hybrid lookups and 64 slot cases passed. With real MTP weights but synthetic target features, both suffixes after a 1,088-token shared prefix matched cold draft IDs in both request orders. Maximum visible KV and proposal hidden-state error was zero. Actual device writes, eviction, overlap and capacity remain open.
* **Simulated engines.** The unchanged comparison rehearsed smoke, eager and graph with reversed starts and rejected an ID mismatch. The new rehearsal used all 12 rendered inputs, mixed lengths, natural stops, framed tool calls and verified zero acceptance. It passed eager at concurrency 1, 2, 4 and 16 and graph at 1 and 2. Graph at 4 and 16 is unsupported. All 16 injected faults prevented a paired result for the failing run. Separate tests covered a cache hit, a miss, ineffective reset, changed IDs and missing proposal calls. No simulated timing is a performance result.

Work stayed on `codex/dspark-desktop` from `1fc11749a5593546d0b686093435f7bb2957ee6b`. I read the original checkout's uncommitted `TASKS.md`, `prompts/mi210-diagnostics.md`, `scripts/mi210/long_cache.py`, launcher changes and local results separately. Those changes include ordinary 262,912 and 1,048,576 contexts, 512-token chunks, periodic retention, longer timeouts and stricter stream and cache accounting. Its diagnostic runner and bounded prefill patch are outside this branch. The follow-up uses the committed 4K interface.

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
