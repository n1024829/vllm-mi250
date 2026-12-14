# Mini response limits for the next MI210 session

**Keep the five-control decision failed.** Three originals passed. The other two exhausted their output limits in different places. Run the [short plan](../../mi210-diagnostics.md#short-dspark-plan) on ordinary Mini first. Only the five originals decide whether the remaining 15 jobs stay blocked. The comparison is diagnostic and grants no admission or production approval.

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
