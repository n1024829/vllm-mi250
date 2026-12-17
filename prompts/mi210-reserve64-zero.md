# Mini zero-budget comparison

**Completed on 16 December 2026.** The original explicit-zero no-call case emitted a raw CALL at offset 1 despite zero parsed calls. The isolated repair passed two fresh 14-request graph arms. Both zeros reached TEXT at offset 1, stopped naturally and passed JSON and symbol checks. The symbol answer included extra words. Preserve the [failure and repair evidence](../MI210-RESULTS-1216.md#failures-repairs-and-limits). No default changed.

The [grouped decode handoff](mi210-prefetch.md) used `--reserve64-zero --short-eager --seven-hour`. The commands and hashes below describe the earlier 33-job package only.

**Job 4 compares `reserve64-zero` against job 3's `reserve64` server.** The [original queue](../runs/next-mi210-zero-1215/next.json) is retained for comparison. The 15–16 December session has closed. This handoff grants no launch or spending authority.

## Before launch

Use the [session protections](mi210-overnight-dspark.md#control-the-one-paid-session) with fresh authorisation, limits, watchdog and shutdown proof. Keep one supervised job active at a time. The candidate has its own 1,200-second timeout. Require that whole timeout plus 90 seconds to fit strictly before the work cutoff. Reforecast later jobs within the approved window. The previous 14-request baseline took 806 seconds.

The [archive](../runs/next-mi210-zero-1215/pair.tar.gz) includes fresh measured and Mini parity builds. It uses the corrected direct-four screening package as its starting point, with the same 32 job definitions and the separate response comparison inserted after reasoning. There is no trimmed-four retest in this package. The [Linux rehearsal](../runs/next-mi210-zero-1215/simulation/simulation.json) and [receipt tests](../runs/next-mi210-zero-1215/comparison-rehearsal.json) used synthetic evidence only.

| Reviewed item | SHA-256 |
|---|---|
| Archive | `6d0fc87405e70e6aeccae03bb86bcd8f79326db236c889a7f765f087a89b70ad` |
| Mini parity site | `306a547c0d48cb3bb7a7e00dd4699c3b499bba05e7bb703a74cd5bccb0589ac4` |
| Native plan | `262cf5e7fc7dfeee9df77aed14183be0dee7ceed0ecfdacfdac34177bbbbbd8f` |
| Fixed reasoning plan | `d96330fee091ebc4fb7ddf753cb29fc9c192e0a08021f0051356b9e6ec2e8bd5` |

Verify the [sidecar](../runs/next-mi210-zero-1215/pair.tar.gz.sha256) and extract into a fresh directory. Keep the locked private workload file, output and reviewed plans outside the extraction. Run these offline checks from the extracted root with `run` and `checks` set to the fresh private run and check directories.

```bash
set -euo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 UV_OFFLINE=1
flags=(--graph-only --fast-screen --validate-best --reserve64-zero)
python3 scripts/parity-handoff.py verify
python3 scripts/mi210/native.py plan "$run/inputs.private.json" "${flags[@]}" > "$checks/next.json"
python3 scripts/mi210/rehearse_native.py "$run/inputs.private.json" "$checks/rehearsal" "${flags[@]}"
```

Compare the plan with the reviewed copy. Bind `fixed` as `reasoning`, plus `reasoning_plan`, `native_plan`, the base plan and archive hashes in the fresh protection records. Use the same flags for `native.py watch`, `queue` and `screen-report`. A changed build or workload requires regeneration, review and rehearsal with the zero-budget flag retained. Never substitute these hashes into a live session.

## Results to review

1. Preserve the original `reasoning.zip`. The new job depends on a passing baseline. Run the same five controls and nine budget probes on each fresh ordinary server with TP1, 4,096 context, 512-token chunks, prefix cache off, no draft and separate results. With `--short-eager`, verify at least two live width-one FULL replays on each server and reconcile both receipts against the post-start logs. For local analysis use `--reasoning-mode decode-graph` with `scripts/cpu_responses.py --reasoning` and add `--verify-private` where the original private files are available. The full eager fallback and older package use eager on both arms. Never compare across modes.
2. Verify `reasoning-zero.zip` and its sidecar. Check `status.json` for `reasoning-zero`, its native plan digest and the two receipt hashes in `detail`. Match `baseline_sha256` and `calls_sha256` to the corresponding `receipt.json` entries in `index.json` by hash. The expected counts are five matching controls, seven matching positive-budget rows and two complete zero-budget answers.
3. For the zero rows expect the first TEXT marker at generated offset 1, no THINK, no calls, visible text and a normal END/EOS stop within the original 256 and 128 limits. Check the JSON and report the case-sensitive helium symbol separately. Review the visible answer privately for claims of function use. Never invoke a generated call. Keep the [CPU comparison](parallel-cpu/results/A-responses.md) separate from device results.
4. Report a failure, refusal or missing result explicitly. Other jobs retain their original prerequisites. This diagnostic cannot qualify a failed control, enter performance results or change serving defaults.
