# Next MI210 session for Mini attention and DSpark

This is an offline handoff. It grants no permission to rent, start or contact a VM. Keep DFlash2 parked. The previous rental, stop exemption and guest timer have expired.

## Before any future start

Use a new explicit authorisation. Reconcile the current ledger, verify the existing machine ID and name, and follow the [new session and shutdown instructions](mi210-next.md). Verify independent automatic graceful provider shutdown coverage before spending. If this cannot be arranged under the new instructions, keep the VM stopped. Preserve the original disk, IP and evidence. Do not reuse an old deadline, timer, queue or credentials.

The primary question is whether matching target attention arithmetic removes the score errors without changing isolation or cache behavior. The second question is whether the draft really replays on live requests. No performance claim is available from offline compilation.

## Prepare offline

The tested pair uses vLLM 0.35.0 and ROCm 10.1, TP1, BF16 KV, the pinned Mini release, and the measured expert, projection and linear choices. Only the target attention source differs between the backend directories. Use the supplied verified pair, or use fresh empty outputs to rebuild from the [local plugin](../plugin/cdna2_inkling) and [Mini parity profile](../plugin/profiles/mini_parity/ops/attention.py) with Python and cached build tools. The Mini architecture selection excludes the separate Small and Ergo grouped-expert file. Older handoffs can include those tests.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
b=staging/new-parity-pair
python -m cdna2.stage --offline --profile measured --output "$b/measured"
python -m cdna2.stage --offline --profile mini-parity --output "$b/mini-parity"
for p in measured mini-parity
do
  python -m cdna2.compat staging/vllm-0.35.0 --site "$b/$p/site"
done
python scripts/parity-handoff.py pack "$b"
```

With cached Triton 3.9.0 and NumPy 2.4.6 on Linux, run the following from the same checkout. Use fresh evidence paths. The CPU adapter is process-local. It does not reproduce MI210 matrix instructions.

```bash
s="$b/mini-parity/site"
python scripts/review-compile.py --parity "$s" "$b/gfx90a.json"
TRITON_INTERPRET=1 OPENBLAS_NUM_THREADS=1 python scripts/parity-interpret.py "$s" "$b/interpreter.json"
python scripts/dspark-compile.py staging/vllm-0.35.0 --site "$s" --parity --output "$b/dspark.json"
TRITON_INTERPRET=1 python scripts/dspark-compile.py staging/vllm-0.35.0 --site "$s" --parity --output "$b/dspark-cpu.json"
```

## On a separately authorised and protected host

1. Verify the archive against the local SHA-256 and extract into an empty directory. Verify every member before launching anything. From that directory run `sha256sum -c SHA256SUMS` and `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 scripts/parity-handoff.py verify`. Reject drift. No model, MTP, dependency wheelhouse, container image or credentials are bundled.
2. Confirm the existing local Docker image digest from `cdna2/data/runtime.lock.json`, device identity, health, space, permissions and idle state. Verify the cached Mini snapshot with `python3 -m cdna2 doctor --checkpoint "$INKLING2_MINI_CHECKPOINT" --verify-sha` and require an empty invalid-file list. Verify the separate MTP with `python3 -c 'import os; from pathlib import Path; from cdna2.dspark import verify_draft; print(verify_draft(Path(os.environ["INKLING2_DSPARK_CHECKPOINT"])))'` before draft jobs. Do not mount any other checkpoint. Use the verified offline test wheelhouse only for pytest when required.
3. Use the 17 argument arrays in `plan.json` as inputs to the new session's bounded, sequential supervisor. This file is a plan only. Bind a new work cutoff, per-job timeouts, lock, telemetry, heartbeat, labelled container cleanup and transfer limits before admission. Confirm a rejected job blocks dependants while independent diagnostics can proceed. Reject a skipped test, incomplete JUnit, wrong worker or missing receipt. Never run this list as an unconditional loop.
4. Set `ROCR_VISIBLE_DEVICES=0`, `CDNA2_PLUGIN_SITE=$PWD/staging/mini-parity/site`, and absolute paths for `CDNA2_KERNEL_CACHE` and `CDNA2_RESULTS` outside the extracted tree. Start with new empty locations. Keep the same result mount across the jobs so a trace can be replayed and the eager receipts rechecked. The wrapper mounts results at `/results` and verified inputs at `/model` and `/mtp`. Unset unrelated checkpoint and diagnostic environment variables, including `INKLING2_DFLASH2_CHECKPOINT`. Set the MTP path only for jobs needing it. No pulls or network access in test containers.

## Decisions

- Start with the ten small witness cases after registration. Check 832 versus 833 visible keys, 13 versus 17 physical splits, 16- and 64-token pages, the 144-row teacher, single-query and eight-query checks, and the unaligned 2,049-key tail. The remaining architecture job includes the original 12 live planner transitions. The witness cases are counted once. All original reference tolerances and bit checks stand. Use the measured build solely as an isolated negative control if attribution is needed, with separate results and cache.
- On the candidate, inspect `parity.json`, `split-differences.json`, `split5-differences.json`, `first.json`, `detail.jsonl` and the unchanged raw result. Compare positions 2, 5 and 6 including layer 5 convolution history. The checker replays each side's identical inputs at both maximum query lengths and three physical split counts. The unsplit override selects the prefill entry point. Both entry points now share arithmetic. Require exact fixed-input BF16, matching logical partials, 16 correct greedy and streamed IDs, and every score gap strictly below 0.02. If inputs have already changed, follow the first changed operation upstream. Do not attribute an end-to-end failure to attention from a downstream difference alone.
- Preserve the 512-budget chunk probe, both model modes, both cache states, all application and tool checks and strict isolation below 0.10. Inspect the 2,049-input mixed case. Keep the 1,710-input recall and named tool finish-reason issues separate. Never execute generated calls. Qualification remains open without a calibrated independent reference. The 513-input profiling classifier is descriptive and leaves the zero-prefill-launch gate intact.
- Only after the listed prerequisites pass, run smoke, eager and graph in order. Every speculative command explicitly selects `--method dspark`. Keep the ordinary control, both prompts, reversed engine order, three warmups and five measured requests. A graph claim needs successful FULL target counts, ordered draft receipts covering every phase, acceptance counters, unmodified eager evidence, matching recovery and exact warmup and measured IDs across both arms and modes. Inspect `draft-execution.json` as lifetime history, `draft-calls.jsonl` for individual calls and `draft-verification.json` for the serving decision. A failed phase cannot be converted to a pass by discarding startup or truncating a log.
- After success, evaluate candidate overhead against an eligible same-workload control before tuning. Each launch keeps the 1 GiB FP32 partial guard. Oversized raw calls use sequential whole-KV groups with direct writes to strided output views. Large gated prefills use the [bounded single-conversation path](mi210-diagnostics.md#bounded-prefill). Keep this diagnostic opt-in. Hold throughput qualification and mixed traffic until ordinary correctness and capacity pass. If confirmed, start the 1, 2, 4 and 16 user curve with full cohorts and per-user latency.

Export redacted receipts, hashes, counts, differences, failure classifications, JUnit summaries, plan, timings and telemetry. Include the new draft and attention summaries in the export allowlist. Leave raw tensors, prompts, private logs, unrestricted traces, credentials and weights on the retained disk. Verify transferred hashes and member checksums locally. Shut down gracefully, confirm provider Stopped and update the ledger under the new session's deadline.


## Bounded guest runner

For the [12-workload DSpark follow-up](dspark-handoff.md#offline-queue-preparation), select the 24-job native profile with `--graph-only` for planning, rehearsal and both services. This retains the fixed eager comparison and both profiles. Its extra limits and service entry points are listed in that handoff. The base plan below still contains 17 jobs.

Use the verified extraction as read-only source and set `PYTHONPATH=.` and `PYTHONDONTWRITEBYTECODE=1` there. The Linux guest helpers require an external private run directory named `mini-` followed by 16 lowercase hex digits. Use the reviewed absolute paths and Linux epoch seconds in UTC. Never copy old authorisation files. The helpers cannot verify provider state themselves.

- Bind `limits.private.json` to the new session with `tag`, `id`, `name`, `host` (short hostname), `home`, `mini`, `mtp`, `wheels`, `archive_sha256`, `authorised_at`, `authorised_end`, `project_end`, `work`, `stop`, `fallback`, `transfer_cap` and `evidence_cap`. The last three times are 4500, 1800 and 1200 seconds before the earlier end. Use a verified wheelhouse and a fresh writable results area. Provision the test containers so their output is readable by the supervisor.
- Independently verify the provider stop before starting. After boot and host checks record the new readback in `protection.private.json` with matching `id`, `name`, `host`, `archive_sha256`, `boot` from the kernel, `site` candidate hash, `plan` and `limits_sha256` file hashes, `readback_id`, `verified_at`, `stop_at`, `access_through` and verified booleans `read_back`, `graceful`, `independent`, `single_use`, `authorised`, `host_preflight`. Remove protection and stop promptly if it becomes invalid.
- Keep an append-only private `transfers.jsonl` ledger of positive byte reservations with `direction` in or out and `bytes`. Include all staging traffic. Account locally before initial upload and reconcile both ends. Reserve each further attempt before transfer with `python3 scripts/mi210/control.py reserve "$run" out "$bytes"`. Never transfer automatically.
- Only under new authorisation run `python3 scripts/mi210/control.py watch "$run"` and then `python3 scripts/mi210/control.py queue "$run"` in separate persistent monitored services. Name the queue service after the run directory with the suffix `-queue.service`. Ensure the watchdog can stop it. Inspect the resident status and heartbeat on reconnect. Do not restart an interrupted queue. The watchdog only stops guest work. Keep provider protection independent and request the normal stop separately.
- Verify each downloaded ZIP with its sidecar and `python3 scripts/mi210/exporter.py "$zip"` from the same verified extraction. Review missing or oversized summaries. The guest keeps private responses and all raw replay inputs. No export can establish correctness on its own.
