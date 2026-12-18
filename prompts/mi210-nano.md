# Mistral 5 Nano on one MI210

**Stage 7 · 18 December 2026.** Run four component checks in the [next separately authorised session](mi210-next.md) after the Mini study and [Small and Ergo](mi210-components.md). Use the same MI210 and a fresh offline container. This handoff gives no permission to start or extend a rental. Keep the Mini packages, selection decisions and serving defaults unchanged. Flash stays on CPU.

## Admission and time

- Require a complete Mini device study including BF16 256K. In the original Mini extraction, run `scripts.mini_study.audit(out)` on the full evidence directory, check for `complete` and record the SHA-256 of the audited `summary.json`. The [Nano runner](../scripts/mi210/nano_study.py) reuses [Mini admission checks](../scripts/mi210/component_study.py) on that read-only summary. A new Mini manifest or plan needs review and a fresh Nano package if its identity is missing from the allowlist. The [18 December result](../runs/wiline-mi210-20261218T001300Z-study/collected/mini/summary.json) stopped at the long check and cannot admit Nano.
- Wait for the previous containers to exit. Confirm the GPU is healthy and idle. Keep the parent supervisor lock, heartbeat, telemetry, independent watchdog and earliest authorised end. Small and Ergo numerical results are independent. Stop on a runtime or health failure.
- Budget **30 minutes from the first Nano transfer**. Both component stages together need more than 140 minutes left to fit their full windows and the 75-minute reserve. At Nano start require **more than 105 minutes**. Record `NANO_START_EPOCH` once before transfer and use the existing `END_EPOCH`, both in UTC seconds. Enforce the earlier of start plus 30 minutes and end minus 75 minutes externally, even if a kernel stalls.
- Check remaining transfer, evidence and disk allowances before copying anything. Allow **1,667,866,097 bytes** for the four files below, plus transport overhead. Transfer, extraction, setup and input checks must leave more than 20 minutes in the Nano window. If the stage cannot fit, skip it and record why. No extension, second GPU or retry.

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
| [Source archive and locks](../runs/nano-mi210/final/nano.zip) | `7e1f40e45a590d0698ec39cf9ac1eed5dca35b2f537b8e1368e3c163b0131b46` |
| [Input manifest](../runs/nano-mi210/private/inputs.json) | `8cb783ceda376aa7d0efcaf8bf017c5726e1e7264f3cd52820a660e38e034182` |
| [Fixture](../runs/nano-mi210/private/vectors.npz) | `2ea12e1598f653b3ac56ccff62c06473c1eb3272cd9e3722bc6e8a15a22a6b6d` |
| [Output matrix](../staging/mistral5/nano/full-draft/segment-06.bin) | `6c8d08f29f11bf0f67b9ab23ca9711079cfe15b9bcd2cd811066e351947f836d` |

The [fixture builder](../scripts/mi210/nano_inputs.py) uses the [pinned Nano draft](../cdna2/data/mistral5-nano-full.lock.json), token 512 and a seeded synthetic target state. It saves the first projection, selected expert weights and gains, three draft hidden states, winning scores and a separate synthetic recurrent control. Keep the private arrays and output matrix outside the code archive. Leave all other model weights on the desktop.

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

1. Verify the archive digest against the table before extraction. Under the session supervisor, use a network-disabled container from the [pinned stock image](../cdna2/data/runtime.lock.json) with vLLM 0.35.0, ROCm 10.1, Triton 3.9.0 and one visible gfx90a MI210. Keep writable caches and results outside the extraction.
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

4. Require `complete` and all four checks. Review the device and software identities, parent digest, timings, numerical errors and peak allocated bytes. Keep `summary.json` and `summary.sha256` together. Preserve partial results and private diagnostics on failure. Stop at the first mismatch, timeout or runtime error. A skipped job, missing receipt or CPU rehearsal leaves device verification open. Collect reviewed evidence and confirm shutdown under the parent plan.

## Future target and acceptance study

Stage 7 measures component correctness and latency. It cannot measure speculative acceptance. A separate target study needs verified full weights, target parity, memory preflight and its own hardware plan. [Nano weights alone occupy an estimated 58.94 GiB](../MISTRAL-5.md#memory-planning) before runtime workspaces and caches on a 64 GiB die.

Compare target-only greedy generation against Nano's native multi-token prediction at depths 1, 2 and 3 on fixed English, French, code, maths and JSON prompts. Require identical committed token streams and check KV and recurrent state after every rollback. Count the contiguous accepted prefix, proposals and opportunities by position, corrections and bonus tokens separately. Report acceptance by position, emitted tokens per verification, first-token latency, decode throughput and peak HBM. Test adaptive depth only after measuring the fixed depths. Keep Mini's DSpark results separate.
