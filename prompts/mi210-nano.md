# Mistral 5 Nano on one MI210

**19 December update.** The first target pass failed. Use the [verification follow-up](mi210-recheck.md) for current archive identities, the new diagnostics and stop conditions. The one-boot approval below has expired.

**Keep transfers outside timed Mini work.** Use the retained disk for a single checkpoint copy. Follow the [Mini qualification](../TASKS.md#nano-after-small-and-ergo) with [Small and Ergo](mi210-components.md), then Nano in fresh offline containers. Flash stays on CPU.

For the single boot authorised on 18 December, an isolated Mini failure may be recorded as paused. Review the evidence and confirm idle host health first. Mount the hashed pause record in place of the Mini summary and supply `--independent-after-mini-failure` to the component runners. This leaves Mini unqualified. A host or safety failure stops the session. All Nano checks still apply.

## Session budget

| After Mini passes its audit | Planning limit | Required result |
|---|---:|---|
| 6 · Small and Ergo | 35 min | Collect the separate component results and confirm idle health |
| 7 · Nano components | 30 min | Pass all four [device checks](#checks-and-pass-criteria) |
| 8 · Nano [sparse cache probe](#sparse-cache-probe) | 10 min | Pass both cache fixtures in the live plugin |
| 9 · Independent CPU reference | 35 min | Verify all shards and score the five prompts without GPU access |
| 9 · Nano [full text model](#full-text-model) | 30 min | Establish target-only parity at 4K and record peak memory |
| Optional draft comparisons | 15 min per depth | Match target-only outputs and verify rollback |
| Collection and shutdown | 75 min | Protect this time even if staging is incomplete |

Reserve **more than 215 minutes after Mini** through the target check, or **more than 260 minutes** for all three draft depths. Add time for reviews, transitions and any remaining download and verification. These are planning ceilings. The [short Mini plan](../MINI-CHUNKS.md#proposed-jobs-no-execution-authority) alone cannot supply the required study summary. Never shorten a matched Mini comparison or use the shutdown reserve to finish Nano.

**19 December closeout.** The [retained checkpoint](../runs/overnight1218/stage.checked.json) is already staged. On a future authorised session verify the plan, sidecar and full file hashes before reuse. The [first target pass](../runs/overnight1218/first-difference.json) failed greedy parity and the draft jobs remain blocked.

**For a new combined qualification run**, allow 45 minutes for preflight, 285 for the [BF16 Mini study](../MINI-STUDY.md), 30 for transitions and 215 as above. This scenario totals 575 minutes plus any transfer time, Mini reverse pair or optional draft runs. Reconcile billing and book only the work that fits.

## Disk and GPU memory

The retained MI210 work filesystem went from 113 GiB free to **111 GiB free** on 18 December 2026. The [last sample](../runs/mi210-combined/pf2/watch.jsonl) was at 18:24:50 UTC, rounded down to whole GiB, just before [provider shutdown](../runs/mi210-combined/REPORT.md). Recheck the actual destination with `df -B1` on the next authorised boot.

| One copy at revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` | Bytes |
|---|---:|
| [Four consolidated shards](../cdna2/data/mistral5-nano.lock.json), including vision and draft | 63,290,582,542 |
| Index, params and [Tekken tokenizer](../cdna2/mistral5_store.py) | 38,701,793 |
| **Total before the small local plugin config** | **63,329,284,335 (58.98 GiB)** |

One copy would leave **52.02 GiB** before other new files. Two copies would need 117.96 GiB. Plan for **90 GiB free** before staging on a shared filesystem, covering 60 GiB for the checkpoint, 2 GiB for fixtures and setup, 8 GiB for evidence and caches, and the 20 GiB free-space floor. Account for any additional writes and check each mount separately if they differ. Preserve existing checkpoints and evidence.

**GPU memory is a separate check.** The [text loader](../nano/cdna2_nano/weights.py) skips vision and packs 112 scaled matrices. The [tensor inventory](../nano/cdna2_nano/layout.py) gives about **52.82 GiB** for target weights and **54.50 GiB** with the shared-head draft. These estimates count each tensor once and exclude temporary allocations, runtime, KV and recurrent state. The [conservative 64 GiB calculation](../MISTRAL-5.md#memory-planning) counts the full shard sizes and leaves 4.91 GiB at 8K before runtime overhead. Confirm actual fit at 4K first.

## Download during Mini

**The next session has a 72 GiB cumulative transfer allowance.** The [host worker](../scripts/mi210/nano_transfer.py) reserves 64 GiB exclusively for Nano. Keep the [ordinary 8 GiB limit](../scripts/mi210/control.py) for Mini, fixtures, deployment, control traffic and exports. Keep the separate 8 GiB evidence cap. Neither pool can borrow from the other. A cold download reserves 63,453,278,447 bytes, including 64 KiB per request for estimated overhead. Reconcile both ledgers against actual usage.

Allow **60 minutes** for staging when the schedule permits, subtracting useful overlap. The 40 MiB/s rate limit implies at least 25.2 minutes of payload transfer. At an effective 20 MiB/s the payload takes 50.3 minutes, at 10 MiB/s it takes 100.7 minutes. Allow extra time for verification. Check the actual rate early. The last three [prefill gaps](../runs/mi210-combined/pf2/watch.jsonl) were each under a minute. Do not rely on gaps alone.

### Host handoff

Verify [nano-transfer.zip](../runs/nano-transfer/release/nano-transfer.zip) against SHA-256 `a6f52a19e8004a232a5b7af29cfc034145b229db2349fcd7a2486d03d9362c88` before extracting to a fresh private host directory. The [offline builder](../scripts/mi210/nano_package.py) includes the worker, pinned seven-file plan and audited plugin config. To inspect or rebuild locally, use `python -B -m scripts.mi210.nano_package` or add `--freeze runs/nano-transfer-repeat` with a fresh path. Neither command accesses the network.

1. Under the new supervisor lock use one `Transfer` instance. Keep the private persistent store outside Mini, Docker caches and the session evidence directory. Supply the approved epoch end and an earlier staging cutoff that leaves room for all remaining jobs and the 75-minute shutdown reserve. The thread-safe `protect` callback must return `True` only while host identity, health, admission and shutdown protection hold. Keep an independent watchdog. No transfer runs on import or construction.
2. Open a window only around an explicitly untimed check or review. Exit before launching any container that can enter a timed phase. The worker finishes its current range, flushes writes and joins on exit. Confirm idle I/O before benchmarking. Keep containers offline. Reject measurements that overlap a transfer or hash scan. Even a GPU-free transfer can use CPU, evict cached files or delay model reads.

~~~python
from nano_transfer import Transfer

stage = Transfer(run, store, end=end_epoch, cutoff=staging_cutoff, protect=staging_allowed)
with stage.window("untimed-checks"):
    run_untimed_mini_checks()

# Run every measured comparison outside a transfer window.
run_mini_comparison()
if not stage.ready and not stage.failure and staging_allowed():
    with stage.window("review"):
        review_mini_results()
else:
    review_mini_results()
if not stage.ready and not stage.failure and staging_allowed():
    with stage.window("catch-up") as worker:
        worker.join()
~~~

3. The worker charges `nano-transfers.jsonl` before each request and logs intervals in `nano-windows.jsonl`. It verifies saved prefixes before resuming in a fresh session, checks whole-file hashes and renames partials in place. Only mount `stage.model` read-only for stage 9 after checking `stage.ready`, `nano-ready.jsonl`, the plan digest and idle health. An incomplete checkpoint blocks stage 9. Stages 7–8 use independent fixtures. Retain partial files on failure and never reset the ledger or extend the booking.

## Stage 7 admission and time

- Require a complete Mini device study including BF16 256K. In the original Mini extraction, run `scripts.mini_study.audit(out)` on the full evidence directory, check for `complete` and record the SHA-256 of the audited `summary.json`. The [Nano runner](../scripts/mi210/nano_study.py) reuses [Mini admission checks](../scripts/mi210/component_study.py) on that read-only summary. A new Mini manifest or plan needs review and a fresh Nano package if its identity is missing from the allowlist. The [18 December result](../runs/wiline-mi210-20261218T001300Z-study/collected/mini/summary.json) stopped at the long check and cannot admit Nano.
- Wait for the previous containers to exit. Confirm the GPU is healthy and idle. Keep the parent supervisor lock, heartbeat, telemetry, independent watchdog and earliest authorised end. Small and Ergo numerical results are independent. Stop on a runtime or health failure.
- Budget **30 minutes from the first stage 7 fixture transfer**. The background checkpoint belongs to stage 9 and has its own transfer clock. Stages 6 and 7 alone need more than 140 minutes including the reserve. At stage 7 start require **more than 105 minutes**. Record `NANO_START_EPOCH` once before the four-file transfer and use the existing `END_EPOCH`, both in UTC seconds. Enforce the earlier of start plus 30 minutes and end minus 75 minutes externally, even if a kernel stalls.
- Check remaining transfer, evidence and disk allowances before copying anything. Allow **1,667,866,572 bytes** for the four files below, plus transport overhead. If staging is complete, extract the same hashed output matrix locally from shard four to save 1.5 GiB of transfer. Transfer, extraction, setup and input checks must leave more than 20 minutes in the Nano window. If the stage cannot fit, skip it and record why. No extension, second GPU or retry.

## Checks and pass criteria

| Order | Device check | Required comparison | Limit |
|---|---|---|---:|
| 1 | MXFP8 draft projection, 3,072 × 6,144 | Compare lookup and Mini's `trunc_signed` decoder on eligible weights. Require identical decoder outputs and exact quantised activations. Compare the projection with CPU. | 4 min |
| 2 | Ten selected draft experts | Repeat one checkpoint route at 1, 2 and 4 rows for direct decode, 16 for grouped prefill and 256 for paired tiles. Check all ten W2 outputs and the gain-weighted sum. | 7 min |
| 3 | Post-convolution recurrent updates | Use seeded inputs at Nano's 24-head geometry and widths 1, 2 and 4. Check every output and FP32 snapshot. Require state `rtol=1e-5` and `atol=2e-6`. | 4 min |
| 4 | Full BF16 vocabulary matrix | Use FP32 projection and greedy reduction across 262,144 rows for three CPU draft states. Require IDs **1321, 3365, 1321** in order and winning scores within `rtol=atol=1e-4`. | 5 min |

Require matching shapes and finite values. For numerical comparisons the maximum absolute difference may be at most 2% of the peak absolute CPU reference, and the worst row's relative L2 error at most 0.005. Apply the stricter checks in the table as well. Verify outputs before and after timing. Record seven positive finite device event times per configuration and their median, excluding host transfers. Repeated routes exercise dispatch and arithmetic. Use these timings for kernel diagnostics only.

## Rehearsed package

| Private local path | SHA-256 |
|---|---|
| [Source archive and locks](../runs/overnight1218/comp/nano.zip) | `522d8e862040e41bbb426490501133b943ed6df8f44431b12ae9c72e2ca65154` |
| [Input manifest](../runs/nano-mi210/private/inputs.json) | `8cb783ceda376aa7d0efcaf8bf017c5726e1e7264f3cd52820a660e38e034182` |
| [Fixture](../runs/nano-mi210/private/vectors.npz) | `2ea12e1598f653b3ac56ccff62c06473c1eb3272cd9e3722bc6e8a15a22a6b6d` |
| [Output matrix](../staging/mistral5/nano/full-draft/segment-06.bin) | `6c8d08f29f11bf0f67b9ab23ca9711079cfe15b9bcd2cd811066e351947f836d` |

The [fixture builder](../scripts/mi210/nano_inputs.py) uses the [pinned Nano draft](../cdna2/data/mistral5-nano-full.lock.json), token 512 and a seeded synthetic target state. It saves the first projection, selected expert weights and gains, three draft hidden states, winning scores and a separate synthetic recurrent control. Keep the private arrays and output matrix outside the code archive. Keep the full checkpoint outside this container.

The [clean CPU rehearsal](../runs/nano-mi210/final/rehearsal/summary.json) matched all four controls with zero maximum error on PyTorch 2.15.0+cpu. To rebuild from the project root with the staged Nano draft, CPU PyTorch and NumPy, use a fresh directory. Check each digest against the table and review any change before device use.

~~~bash
set -eu
export CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
r="$PWD/runs/nano-repeat"
head="$PWD/staging/mistral5/nano/full-draft/segment-06.bin"
python -B -m scripts.mi210.nano_inputs prepare "$r/private"
python -B -m scripts.mi210.nano_inputs freeze "$r/release"
sha256sum "$r/release/nano.zip" "$r/private/inputs.json" "$r/private/vectors.npz" "$head"
python -B -m zipfile -e "$r/release/nano.zip" "$r/extract"
(cd "$r/extract" && python -B -m scripts.mi210.nano_study rehearse "$r/private" "$head" "$r/rehearsal")
~~~

## Device procedure

1. Verify the archive digest against the table before extraction. Under the session supervisor, use a network-disabled container from the [pinned stock image](../cdna2/data/runtime.lock.json) with vLLM 0.35.0, ROCm 10.1 and one visible gfx90a MI210. Require Triton module `3.8.0` and distribution `3.8.0+git669b31ac.rocm10.1.0` together. Keep writable caches and results outside the extraction.
2. Mount the clean extraction read-only at `/study`, the two private fixture files under `/inputs`, the output matrix at `/weights/segment-06.bin` and the audited Mini summary at `/mini/summary.json`. Keep all inputs read-only. Start with a fresh writable `/results` directory. Supply both supervisor timestamps and `MINI_SUMMARY_SHA256` from admission. Do not reset the clock inside the container.
3. Run the following in the container. The runner checks input hashes before the first kernel. The supervisor must stop a stalled or late job independently.

~~~bash
set -eu
cd /study
export PYTHONPATH=/study PYTHONDONTWRITEBYTECODE=1 ROCR_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRITON_INTERPRET=0 VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0
python3 -B -m scripts.mi210.nano_study device /inputs /weights/segment-06.bin /results/nano \
  --start "$NANO_START_EPOCH" --end "$END_EPOCH" \
  --mini /mini/summary.json --summary-sha256 "$MINI_SUMMARY_SHA256"
python3 -B -c 'from pathlib import Path; from scripts.mi210.nano_study import audit; print(audit(Path("/results/nano"))["status"])'
~~~

4. Require `complete` and all four checks. Review the device and software identities, parent digest, timings, numerical errors and peak allocated bytes. Keep `summary.json` and `summary.sha256` together. Preserve partial results and private diagnostics on failure. Stop at the first mismatch, timeout or runtime error. A skipped job, missing receipt or CPU rehearsal leaves device verification open. Confirm cleanup and idle health before continuing.

## Sparse cache probe

**Stage 8.** Verify the [3,459,725-byte probe ZIP and its contents](../nano/README.md#next-hardware-questions). Run `python -B probe.py --rocm` in its own extracted directory with the documented plugin environment. Require live registration, `device_execution=true` and both target and draft results. Check the exact set of 2,048 selected positions out of 2,054, cache bytes after suffix replacement, untouched null and neighbouring pages and the [probe's output tolerances](../nano/probe.py). Record reordering and maximum error for each cache. Stop before target loading on any failure.

## Full text model

**Stage 9.** The [supervised launcher](../scripts/mi210/nano_full.py) uses the text-only [experimental plugin](../nano/README.md#next-hardware-questions). Run each command in its own offline container with the extracted probe site and frozen launcher on `PYTHONPATH`. Mount the verified checkpoint including the HF sidecar, transfer plan and parent receipts read-only. Use a fresh result directory for every command. Enforce the stage limits externally.

~~~bash
# CPU container with no GPU devices. Keep this summary and its SHA-256.
ROCR_VISIBLE_DEVICES='' python3 -B -m scripts.mi210.nano_full reference /model /plan.json /results/run --end "$END_EPOCH"

# Fresh TP1 container with the CPU summary mounted at /reference.json.
export ROCR_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1
export CDNA2_NANO=1 VLLM_PLUGINS=cdna2_nano VLLM_ROCM_USE_AITER=0
python3 -B -m scripts.mi210.nano_full device /model /plan.json /results/run --end "$END_EPOCH" \
  --reference /reference.json --sha256 "$REFERENCE_SHA256" --depth 0
~~~

The CPU path verifies every file and uses the independent PyTorch text model. Compare up to eight tokens per prompt twice, with identical greedy IDs and stop reasons and a maximum absolute log probability error of 0.10 per token. For the December recheck use the [shared diagnostic and native MTP commands](mi210-recheck.md#one-target-load-and-a-profile) in place of the original depth-zero example. Each optional depth needs a clean untraced serial receipt and the clean traced serial directory with both digests. Pass one checks accepted target state through a real rollback. Live draft-cache internals still need separate evidence.

1. Verify the checkpoint receipt and plugin identity. Use TP1, eager BF16, one sequence, a 4,096-token window, no prefix caching and no draft. Record free and peak HBM at idle, weight load, cache allocation, prefill and decode. Confirm all 58,504 target tensors loaded on device without CPU offload. Stop on insufficient headroom, fallback, missing tensors or OOM.
2. Check fixed English, French, code, maths and JSON prompts against the frozen target reference. Require identical greedy tokens and stops, finite scores within the predeclared tolerances and clean state on repetition. Keep the first divergence. Missing reference evidence leaves parity open.
3. Only after parity, run `cdna2_nano_mtp` with depths 1, 2 and 3 in separate admitted starts using the same files, shared vocabulary and 2,081 draft tensors. Require identical committed streams and verify KV and recurrent state after each rollback. Count contiguous acceptances and opportunities by position, corrections and bonus tokens. Report emitted tokens per verification, first-token latency, decode rate and peak HBM for each arm. Keep synthetic draft results separate.

Keep adaptive depth and longer contexts for follow-up. Collect redacted results separately from Mini, confirm all workers have exited and verify provider shutdown under the parent plan. Keep serving defaults unchanged.
