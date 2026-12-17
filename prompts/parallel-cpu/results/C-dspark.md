# C · DSpark proposal evidence on CPU

**Keep the fixed comparison closed on any null execution.** The original row cannot distinguish an intentional zero from a lost callback. Capturing the integer `num_speculative_tokens` passed to `propose` on that same successful call answers the request-count question. The existing diagnostic marker already does this. A reported zero alone cannot establish why work was skipped, which request finished, or whether context reached device memory.

## First check on a future authorised MI210

Follow the [unchanged admission order](../../dspark-handoff.md#admission-and-order). All five original reasoning controls and all other ordinary checks must pass on the selected build first. Keep prefix caching off. Smoke is untimed. A refusal blocks eager and graph comparisons, including when the CPU witness explains the refusal.

For one serial 1,024-token prompt, compare the first 512, final 512 and first width-8 verification. **Does the worker actually receive K = 0, 7, 7, and does the first call return after context storage while both live calls generate?** Use a separate, approved diagnostic observation alongside the unchanged evidence. Join by start, phase and worker sequence. Keep the existing width, per-slot schedule, prefill flags and execution. Add explicit requested K and, to confirm the path, one per-call flag set only after the context-only storage hook returns. Record the first null in recovery too. Its 1,025-token input can expose the problem earlier. Do not switch the fixed marker to the diagnostic format or substitute a diagnostic pass.

| Observation | Decision |
|---|---|
| K missing, non-integer or unexpected in the diagnostic, K = 7 with no execution, or K = 0 with a generation/replay callback | Stop. A null alone never supplies K. |
| K = 0 with a context return and no generation | No live credit. Preserve the fixed refusal. Confirm intermediate prefill or a guaranteed last step independently. |
| K = 7 with the required callback and zero accepted on a verification | Count actual verification using counters. Flat zero across the fixed measurement still fails positive acceptance. |
| Stale worker/start, missing or reordered calls, missing recovery, wrong geometry, live eager fallback under graph, or inconsistent counters | Stop. Retain full recovery, parity, timing, memory, graph and admission checks. |
| Mixed K = 0, unmatched owner, or cap attributed only by a phase total | Unresolved. Stop comparison until the scheduler and worker observations agree. |

For a disputed terminal or mixed call, add a private per-start request ordinal in worker slot order and the scheduler's per-owner unused decision with its reason. Bind these to pre-step progress, cap, any in-flight minimum and actual finish. A flag for a successful storage hook establishes control flow only. Neither a storage call nor graph preparation establishes hardware replay or K/V correctness.

## Synthetic observations

[The harness](../../../scripts/cpu_dspark.py) runs the real evidence mixin, recovery probes with stub continuations, and both verifiers. The optional path verified all 3,745 Python files of vLLM 0.35.0 at `4cc0dd4cb95e7cbe783e2532778520cfda95b914`. It extracted the scheduler's `_drafts_unused`, shared DFlash `propose` and graph preparation methods. The existing [two-case witness](../../../scripts/dspark_skip.py) reproduced storage ranges [0, 512) and [0, 8), null execution and original rejection in both cases.

**Direct original-marker replay** used recovery, zero warmups and one eager 1,024/128 request. The first refused row was sequence 3, the first chunk of solo recovery B. Four recovery rows and two measured rows had null execution among 43 calls. The counterfactual control requested seven every time, including unused steps. It passed with 18 serial verification calls. This tests the verifier without changing runtime settings.

| 1,024/128 request | Target width | Incoming drafts | New K | Callback | Original / diagnostic |
|---|---:|---:|---:|---|---|
| First chunk | 512 | 0 | 0 | None | Refuse / context |
| Final prefill, first output | 512 | 0 | 7 | Generate or simulated replay | Prefill / prefill |
| First verification, all rejected | 8 | 7 | 7 | Generate or simulated replay | Serial / serial |
| Next verification, all accepted | 8 | 7 | 7 | Generate or simulated replay | Serial / serial |
| Last verification at 127 outputs | 8 | 7 | 0 | None | Refuse / terminal |

The script produced 128 outputs from one anchor, 18 verifications and 109 accepted out of 126 incoming drafts. Only 17 verification calls requested another seven. The final call still verified the preceding proposal. Natural EOS was unpredictable before sampling and could leave an unused K = 7 proposal. A separate two-step rejection case verified 14, accepted zero and retained all seven zero position counters. Only the diagnostic delta allowed that case.

For side-by-side checks, both verifiers saw the same events with three warmups and one measured group. The original projection omits the diagnostic marker extension and K. All 612 per-call classifications across seven scenarios in eager and simulated graph modes matched byte for byte between controller and pinned runs. The all-seven control passed both call checks. The six other scenarios retained the fixed recovery refusal in each mode. The diagnostic call check passed six scenarios per mode and rejected mixed prefill/decode. One of five owner verifications was mixed, leaving only three live owner verifications against four required after the terminal allowance.

[Negative tests](../../../tests/tiers/cpu/test_cpu_dspark.py) demonstrate two blind spots. A fabricated K = 0 on final prefill looks like context storage despite the next verification needing drafts. When one request caps first, a fabricated terminal on a later EOS for another owner can pass the phase-level cap count. The additional CPU observations reject both. They also check context ranges, replay return, rejection rollback, ownership across a shrinking batch, and counters against per-owner outcomes.

Scheduling is scripted for one rank with no in-flight steps, preemption or adaptive verification. Storage ranges are hook arguments and may include padded graph rows. Sampling, timing counters, graph dispatch and replay are simulated. This establishes no measured acceptance, rate, device writes or production qualification.

## Historical evidence

The [13 December diagnostics](../../mi210-diagnostics.md) and local redacted run report recorded 11/14 in each ordinary model suite. Screening 5 with effort none hit 256 tokens with caching off and on. The no-tool case hit 128. Smoke and both DSpark pairs remained blocked. There is no new device callback trace or speculative result from that session.

## Reproduction and integration

Branch `codex/cpu-dspark` starts at the README addition `69f57d927f7ff9c4ae1cc77af0252a4aad6155f4`. The named `aaf5dee` is outside that ancestry. Its tree and the base parent's tree at `141e609` both equal `d1f5c548ac88de22e648e7834683512eea6ae958`. The tree diff was empty.

From the isolated worktree, set `$original` to the read-only checkout and use a fresh ignored run directory. The two source commands use optional NumPy. Both interpreters resolved `cdna2` here.

```powershell
$run = "$PWD/runs/c-dspark"
New-Item -ItemType Directory -Path "$run/tmp"
$env:TEMP = $env:TMP = "$run/tmp"
$env:PYTHONPATH = "$PWD;$PWD/tests"
$env:HF_HUB_OFFLINE = $env:UV_OFFLINE = $env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:PYTEST_ADDOPTS = '-o cache_dir=runs/c-dspark/pytest-cache'
$cpu = "$original/.venv/Scripts/python.exe"
$optional = "$original/staging/dflash-cpu/Scripts/python.exe"
$source = "$original/staging/vllm-0.35.0"
& $optional -m scripts.dspark_skip $source "$run/skip"
& $cpu -m scripts.cpu_dspark "$run/controller5"
& $optional -m scripts.cpu_dspark "$run/pinned5" --source $source
& $cpu -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_dspark.py tests/tiers/cpu/test_dspark_desktop.py tests/tiers/cpu/test_mini_parity.py
git diff --check
git diff --cached --check
```

**122 tests passed**, including 37 new tests. Both rehearsals completed and both diff checks passed. Compare `summary.json` results and smoke checks, plus each mode and case's `classifications.jsonl`. The pinned-method flag differs by design.

**For H**, add `cpu_dspark.py` to `SCRIPTS` in `scripts/parity-handoff.py`. The inventory already picks up the new CPU test. Include `dspark_skip.py` only if the optional pinned witness should also run from the bundle. No new queue work is needed.

## Overnight follow-up on the merged build

Branch `codex/overnight-dspark` starts at `7bc84f4e9345101fa63c91c0a40cd38fed1e9cb2`. The [smoke observer](../../../cdna2/dspark_observe.py) activates only for a private DSpark smoke marker. The original call stream, classifier, gates, requests and timed runs retain their existing semantics. A successful storage callback proves that the Python hook returned. It cannot prove device memory contents or replay.

The worker records K directly from the argument, host slot and progress, incoming drafts, storage ranges and successful generation count. The scheduler independently records its actual batch skip flag, the pinned per-owner predicate re-evaluated before progress advances, minimum in-flight outputs, pre-trim samples, committed progress and finish. Request identities are hashed per start. Stock worker startup warmups build their own scheduler outputs. They remain in the call sequence and receive no serving credit.

Run the diagnostic on the **private** `smoke/dspark-0` directory after the server exits. Use the corresponding directory in the verified export for the second command. The raw check also binds the original worker and dispatch start. The redacted version can only cross-check the per-start hashes, phase and sequence.

```sh
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python3 -m scripts.cpu_dspark --inspect-smoke "$raw"
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python3 -m scripts.cpu_dspark --inspect-smoke "$summary" --redacted
```

The [synthetic smoke tests](../../../tests/tiers/cpu/test_dspark_observe.py) cover synchronous and asynchronous returns, rollback, mixed owners, lost callbacks, forged K, resequencing, redaction and cap trimming. The pinned proposer fixture used one synthetic startup and 44 serving calls. The solo 1,025-token recovery request used widths 512, 512, 1 and K values 0, 0, 7. The 1,024-token serial request used widths 512, 512, 8 and K values 0, 7, 7. The fixed classifier still refused all six null executions. These are CPU simulations only. No observation admits a timed pair.

All 206 focused CPU tests passed, including 30 new tests. The paired rehearsal blocked its injected mismatch and created an observer marker only for smoke. Repeat with the controller environment above and fresh output directories.

```powershell
& $cpu -m pytest --tier cpu -q tests/tiers/cpu/test_dspark_observe.py tests/tiers/cpu/test_cpu_dspark.py tests/tiers/cpu/test_dspark_desktop.py tests/tiers/cpu/test_mini_parity.py tests/tiers/cpu/test_dspark.py tests/tiers/cpu/test_dflash.py
& $cpu scripts/dspark-rehearse.py "$run/rehearsal" --method dspark
& $optional -m scripts.cpu_dspark "$run/pinned" --source $source
& $optional -c "import sys,runpy; from pathlib import Path; from scripts import cpu_dspark as c; runpy.run_path('tests/tiers/cpu/test_dspark_observe.py')['simulate'](Path(sys.argv[2]),backend=c.pinned(Path(sys.argv[1])))" $source "$run/pinned-smoke"
& $cpu -m scripts.cpu_dspark --inspect-smoke "$run/pinned-smoke"
```
