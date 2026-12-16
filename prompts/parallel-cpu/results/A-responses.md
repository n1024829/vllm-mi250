# Mini response limits and answer quality

## 15 December 2026 · Zero thinking budgets

**The [next fresh MI210 plan](../../mi210-reserve64-zero.md) includes `reserve64-zero` as a separate comparison.** This [optional processor](../../../cdna2/response_policy.py) masks the opening THINK marker when an eligible greedy request has zero thinking allowance. It keeps the original output cap, prompt, parser and stop rules. It leaves the model free to choose the next permitted token. A direct answer can still be wrong.

The current MI210 reasoning job passed all five original controls. Both explicit zero-budget probes spent their entire 256 and 128 tokens repeating MODEL, THINK, END. The last repetition ended partway through its header. The two requests used 97.2 seconds between them. vLLM closed every open thinking block immediately, but the next message could start another one. No reasoning payload or visible text appeared.

The [offline comparison](../../../scripts/cpu_responses.py) checks the generated SHA-256 against the complete repeated marker sequence truncated at the cap. All ten zero-budget hashes matched across five verified reasoning exports from three sessions. The 13 December overnight session contributed b0, b1 and b3, and 14 and 15 December each contributed b0. The first export used the default policy and the others used `reserve64`. All 35 positive-budget probes completed. These are repetitions of two questions. One positive probe used two 16-token thinking blocks and still finished, so reopening alone is a poor failure signal.

### CPU comparison

The [Mini CPU replay](../../../scripts/mini_zero_cpu.py) used the local verified model and the locked 39- and 26-token prompts. Each cell shows generated tokens and thinking blocks. All CPU cases used zero thinking payload tokens.

| Policy | JSON, cap 256 | Disabled tool, cap 128 |
|---|---|---|
| Native zero-budget rule on the MI210 | 256, 85 blocks, no text | 128, 43 blocks, no text |
| Same rule simulated on CPU | 34, 2 blocks, correct JSON | 128, 43 blocks, same output hash as MI210 |
| Mask THINK immediately on CPU | 28, 0 blocks, correct JSON | 95, 0 blocks, symbol present |
| Allow one empty block on CPU | 31, 1 block, correct JSON | 72, 1 block, symbol present |

Both candidate variants produced visible text followed by END and EOS with no raw calls. The direct mask changed the greedy winner only at generated offset 1. Blocking reopening changed it at offset 4. The immediate mask needs no history scan and never opens an empty block. The CPU path diverged on the unmodified JSON case, so the CPU results cannot establish MI210 behaviour.

All four candidate outputs reproduced their hashes on a second CPU pass. Both visible tool-disabled answers explained that the function was unavailable and correctly identified helium as He. Neither claimed to have called it. The server processor matched the direct mask on all 123 CPU score vectors using host tensors and a stand-in for vLLM's budget state. The check covers the mask itself. The live parser and device execution remain untested for this candidate.

The new option also covers implicit zero when `reserve64` computes a zero allowance at a total limit of 64 or less. That boundary has synthetic tests only. Positive budgets still use native processing. The optional server policy excludes custom stops, constrained decoding, fixed streams and other requests outside the existing greedy profile. Setting effort to `none` alone does not select the mask.

### Reproduction and device check

Use the offline [CPU study environment](../../../MINI-CPU-STUDY.md#reproduction), the verified Mini checkpoint and a fresh output filename. The [optional AVX2 library](../../../DSPARK-POLICY.md#reproduce) was used for these measurements. The CPU tool records hashes and counts, never visible or reasoning text. Set `receipt` to the verified redacted `server-0/receipt.json` from the reasoning export.

```bash
export PYTHONPATH=.:tests HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python -m scripts.cpu_responses --reasoning "$receipt" --markdown
python -m scripts.mini_zero_cpu --checkpoint "$checkpoint" --library "$library" \
  --threads 4 --output "$out/zero.json"
python -m pytest --tier cpu -q tests/tiers/cpu/{test_cpu_responses,test_response_policy}.py
python -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_mini_zero_cpu.py
```

For a later isolated Mini 4K TP1 parity test, compare `--mini-response-policy reserve64` with `--mini-response-policy reserve64-zero` using the same [five controls and nine probes](../../../tests/inkling_helpers/mini_probe.py). Keep both original caps. Check matching prompt hashes, identical five control and seven positive outputs, no THINK on either zero row, visible text, correct JSON, no raw or parsed calls, normal stop, END and EOS. Review the disabled-tool answer for factual accuracy and claims of tool use separately. Repeat on held-out prompts and short limits before promotion. No qualification plan or default selects this candidate.

## 14 December 2026 · Held-out comparison

The opt-in `reserve64` policy passed all five original controls and both 14/14 ordinary model suites on the MI210. The default policy remains unchanged. The separate held-out run recorded clean visible stops, zero raw calls and zero parsed calls on all 54 requests. The [paired offline report](../../../scripts/cpu_response_quality.py) compared these redacted receipts with the 13 December run. All 54 request and rendered input hashes matched. The builds differed, so the comparison cannot isolate the effect of any single code change.

| Six prompts per family, each at three limits | Earlier completions | New completions | New content checks | Unchanged generated sequences across runs |
|---|---:|---:|---:|---:|
| JSON descriptions | 17/18 | 18/18 | 18/18 valid expected JSON | 13/18 |
| Asked to invoke a disabled tool | 13/18 | 18/18 | 3/18 included the expected case-sensitive symbol | 12/18 |
| Asked directly for the symbol | 18/18 | 18/18 | 18/18 exact symbols | 18/18 |

**More output space did not improve the symbol score.** All six disabled-tool outputs changed between caps 128 and 192 in the new run. No symbol grade changed. At 512 every generated sequence matched its 192-token counterpart. Only the oxygen question contained the expected symbol at all three caps. This gives one of six distinct questions with a matching symbol. The three limits repeat the same questions.

The [request builder](../../../scripts/mi210/held_out.py) changes only the user question between the two symbol families. Both set tool choice to none, and the installed renderer omits the tool declaration. One family asks for an unavailable action, while the other explicitly requests a fact. The successful direct answers support testing a clearer fallback instruction. The current word-boundary check alone cannot distinguish a helpful explanation, a refusal, a wrong answer or an incidental mention.

### Replay and review

From the checkout root, point `HELD` and `DIRECT` at the verified redacted held-out and direct receipts from the same build. Optionally set `HISTORY` to the 13 December audit directory containing `long/audit.json` and `focus/audit.json`. Omit the history option to analyse one pair.

```sh
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m scripts.cpu_response_quality \
  --held-out "$HELD" --direct "$DIRECT" --history "$HISTORY"
python -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_response_quality.py
```

The report counts zero calls independently of completion. It marks content unscored when a response failed to complete. It checks the receipt structure and matched inputs, leaving worker authentication and raw response checks to the original supervisor.

For a future blinded review, keep the six questions, caps and existing symbol metric fixed. Review the visible answer privately with the question and disabled-tool setting. Hide the model variant, cap, automated grade and reasoning. Score these items separately before revealing the condition.

1. Record any claim to have used the unavailable tool, independently of actual call counts.
2. Classify the response as an answer, an explanation of unavailability, both or neither.
3. For a factual answer, mark the stated symbol correct, incorrect or ambiguous. Record omissions separately. A mention in a denial or example alone earns no factual credit.

The redacted receipts contain no answer text, so this review remains open. If comparing an explicit fallback instruction, use a separate question variant and report scores alongside the original requests. Keep the ordinary acceptance criteria intact.

## 13 December 2026 · Original plan before the retest

The original five-control decision failed on 13 December. Three originals passed. The other two exhausted their output limits in different places. The following plan led to the [short retest](../../mi210-diagnostics.md#short-dspark-plan) on ordinary Mini. Only the five originals decide whether the remaining 15 jobs stay blocked. The comparison is diagnostic and grants no admission or production approval.

## What to test first

Investigate a per-block thinking allowance of `max_tokens - 64` for these two requests. This selects **192 for JSON and 64 for no-tool**, the first variant of each series. Keep the output limits at 256 and 128. Both historical traces started with two header tokens. If the first block reaches the allowance, 62 slots remain including its END. The longer historical replies used 29 and 41 tokens respectively from the first thinking END through EOS. Reopening or a different answer could use up that margin.

On one fresh 4K eager, cache-off run, collect the five unchanged controls first, then all nine variants in the prescribed order. The smallest open question is whether those first two variants preserve the prefix up to the expected boundary, close thinking there and finish correctly inside the old limits.

- Reject the policy on either example if it exhausts the limit, breaks framing or call rules, loses the JSON, or fails to produce visible no-tool text. Track the helium symbol separately. Reopening matters when it consumes the remaining space or degrades the answer.
- A changed prefix before the expected intervention invalidates the attribution to forced closure. If the original finishes naturally before the cap, compare the entire output and record that no intervention was due.
- Only new generation can show the actual prefix, END position, later blocks, elapsed time, final stop and content under each allowance. Repeat on held-out prompts before drawing a broader conclusion. The earlier held-out runs varied total output length or wording.

## Earlier MI210 evidence, 13 December

The locked probe was eager with cache off. Positions are zero-based generated offsets. Calls are raw / parsed. The JSON content check for the first row comes from the model-suite summary with the same locked request, prompt and historical output digest.

| Original | Generated / limit | Thinking | Visible chars | Calls | Final END / EOS | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Screening 5, none | 256 / 256 | 227 | 47 | 0 / 0 | absent | Length stop in text. JSON matched, frame open |
| Tool choice none | 128 / 128 | 126 | 0 | 0 / 0 | absent | Length stop in thinking. No visible answer |
| Screening 5, low | 200 / 256 | 169 | 47 | 0 / 0 | 198 / 199 | Natural stop, correct JSON |
| Screening 6, low | 90 / 256 | 79 | 4 | 0 / 0 | 88 / 89 | Natural stop, correct recall |
| Named tool | 74 / 128 | 41 | 0 | 1 / 1 | 72 / 73 | Natural stop, required call |

The model suite failed three checks per mode in eager and decode-graph. JSON failed with cache off and on, and no-tool failed with cache off. The suite summary records only parsed call presence for JSON. The separate probe above records both counts.

| Separate diagnostic | Observed result |
| --- | --- |
| Headroom across both modes and cache settings | All eight prefixes matched through the original cutoffs. JSON finished at 258 / 320 with END and EOS at 256 and 257. No-tool finished at 173 / 192 with zero calls and the symbol, ending at 171 and 172. |
| Changed inputs | Answer-first finished the two cases at 35 and 86 tokens but missed screening 3 content on all four servers. Minimal effort finished JSON at 219 and exhausted no-tool at 128. |
| Held-out JSON, graph cache off | 5/6 complete and correct at 256. Only json-1 truncated. It needed 263 tokens. All six passed at both 320 and 512. |
| Function requested, calls disabled | At 128 only symbol-3 completed. At 192 and 512 all six completed with zero calls. Only symbol-3 contained the correct symbol at either larger limit. |
| Direct symbol question, calls still disabled | 18/18 exact at 128, 192 and 512, using 33–44 tokens and zero calls. |

A visible refusal to call a disabled function can satisfy the native contract. `no-call-symbol-absent` records the missing symbol without inferring intent from redacted data. A direct question instead distinguishes a wrong symbol from the correct symbol with extra text. The 24 held-out and 12 direct prefix checks matched the preceding limit for the same wording. No comparison uses a different prompt as the baseline.

## Thinking variants still unavailable

| Case | Allowances in order | Expected first intervention offsets from the original | Observed variants |
| --- | --- | --- | --- |
| Screening 5, none | 192, 224, 128, 64, 0 | 194, 226, 130, 66, 2 | None |
| Tool choice none | 64, 32, 16, 0 | 66, 34, 18, 2 | None |

The offsets are calculations on earlier marker lists. Zero means immediate closure of each block. Even with no reasoning payload, repeated headers and END markers can exhaust the output budget.

## Offline replay

Run in PowerShell from this worktree. The controller interpreter and evidence are read from the original checkout. Outputs and pytest scratch stay in the ignored worktree folder.

```powershell
$source = Split-Path -Parent (git rev-parse --path-format=absolute --git-common-dir)
$python = Join-Path $source '.venv/Scripts/python.exe'
$history = Join-Path $source 'runs/wiline-mi210-20261213T1415Z-dev'
$out = New-Item -ItemType Directory -Force -Path runs/cpu-responses
$env:TEMP = $env:TMP = $out.FullName
$env:HF_HUB_OFFLINE = $env:UV_OFFLINE = $env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = "$PWD;$PWD\tests"
$env:PYTEST_ADDOPTS = '-o cache_dir=runs/cpu-responses/pytest-cache'
& $python -c "import cdna2,pathlib; assert pathlib.Path(cdna2.__file__).resolve().parent.parent == pathlib.Path.cwd()"
& $python -m scripts.cpu_responses --history $history --markdown > runs/cpu-responses/history.md
& $python -m scripts.cpu_responses --history $history > runs/cpu-responses/history.json
& $python -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_responses.py tests/tiers/cpu/test_mini_thinking.py tests/tiers/cpu/test_mini_response.py tests/tiers/cpu/test_mini_held_out.py
git diff --check
```

For a new redacted short receipt use `& $python -m scripts.cpu_responses --reasoning $receipt --markdown` with `$receipt` set to its local JSON file. Add `--verify-private` only when the full sibling private evidence is available to recompute the nine budget measurements. Supply separate receipts with repeatable `--response`, `--held-out` and `--direct`. Run historical and new comparisons separately.

The [comparison](../../../scripts/cpu_responses.py) uses the existing probe, response and held-out validators. JSON retains separate completion, content, calls, prefix, timing and marker fields. An unavailable row has no generated count. A dash in Markdown means unknown or inapplicable. Prefix checks use the historical cutoff for headroom, the preceding limit within a held-out series, or the original before the thinking intervention. The redacted export alone cannot independently reconstruct payload IDs, inspect prose or rescore the parser.

## CPU verification

- The commands above passed **27 tests** across the four requested files. The [synthetic cases](../../../tests/tiers/cpu/test_cpu_responses.py) cover changed prefixes, early stops, missing markers, repeated and zero-length blocks, duplicate and reordered evidence, and failed originals alongside successful alternatives. No model ran.
- The CLI replay produced 134 distinct rows, 125 observed and nine unavailable. All 44 measured prefix comparisons matched. Replaying seven redacted exported receipts separately agreed on their 119 rows. The six additional failures came from the model-suite summary. Both output formats were checked for private fields and paths.
- Base `69f57d927f7ff9c4ae1cc77af0252a4aad6155f4` is the README addition resolved on local main. Git ancestry differs from the brief. Its parent `141e609` has the identical tree to `aaf5dee`, and the base has the identical tree to `3ef5be1` on the other history. The fixture builder, prompts, API requests and lock file have no diff from the base. Canonical JSON checks also passed. No shared edits are needed.

## Candidate server policy for the overnight retest

The [opt-in processor](../../../cdna2/response_policy.py) is a candidate on top of `7bc84f4e9345101fa63c91c0a40cd38fed1e9cb2`. Select it on a dedicated Mini server with `--logits-processors cdna2.response_policy:MiniResponsePolicy`. No processor is registered by default.

The pinned Python frontend passes the effort through `InklingRenderer._render`. For Inkling2, `none` becomes a numeric zero and the model can still open a thinking block. With tool choice none the renderer omits the declaration. The parser keeps special tokens available. The normal EOS stops sampling, while END marks the boundary between messages. Reaching the cap with correct text still leaves an incomplete response if END and EOS are absent.

On unmasked greedy Mini responses with native framing and model EOS, an independent instance of vLLM's `ThinkingBudgetState` uses `max(0, max_tokens - 64)` per block. It adjusts the next-token decision at the thinking limit. The model still has to produce the answer, its final END and EOS inside the total limit. The processor leaves the client request, rendered prompt, original sampling parameters, stop rules, output and validators untouched. Explicit nonnegative thinking allowances stay with vLLM's own processor. vLLM normalizes the unlimited sentinel `-1` to an unset budget before worker admission, so this candidate would apply there too. Keep it restricted to the validation server.

In vLLM 0.35 the V2 GPU sampler uses the return from `add_request` to decide whether greedy sampling needs logits processing. A recycled slot always clears or replaces the previous allowance. The stock verification path also calls `apply_sampling_params` on expanded draft rows before rejection. Fixed-length streams with `ignore_eos`, teacher scores, constrained outputs and custom stop requests receive no default allowance. One reopened block can consume the remaining answer space. Retest held-out requests and all original gates after any policy change.

From a clean worktree with its root and tests on `PYTHONPATH`, run the following offline. Set `source` to the verified vLLM 0.35.0 source root. The second invocation uses Triton 3.9.0 and NumPy.

```bash
python -m pytest --tier cpu -q tests/tiers/cpu/{test_response_policy,test_cpu_responses,test_mini_thinking,test_mini_response,test_mini_held_out}.py
TRITON_INTERPRET=1 python tests/inkling_helpers/mini_response_interpret.py "$source"
git diff --check
```

The controller run passed 47 tests, including 20 focused policy cases. The [interpreter check](../../../tests/inkling_helpers/mini_response_interpret.py) passed nine synthetic scenarios covering 29 logits rows, including the 194/66 boundaries, natural closure, reopening, reversed slots, slot recycling, width-eight verification, rejected drafts and immediate closure. It reads the exact pinned V2 interface and thinking kernels with host storage adapters. These checks establish the dispatch and marker calculations only. They cannot demonstrate model correctness, GPU execution or admission.
