# Flash draft verification on real histories · 27 December 2026

The [aligned screen](2026-12-27-flash-aligned.md#mi210-parity-results) passed a streamed target and a separate synthetic draft on one MI210. The planned reverse-order repeat, job 12519, was cancelled while pending with zero elapsed time to use the next allocation for real-history verification. There is one clean pass of the earlier workload.

## Scope

[The new command](../../src/vllm_cdna2/models/mistral5_flash/real_draft.py) replays the [code and French histories](2026-12-27-flash-cpu.md#additional-target-histories) at speculative depths one through three. The CPU histories supply verified final target rows. The device applies the full vocabulary head to those rows and predicts the target-only continuation. It runs the official draft with all 512 experts addressable, feeding each proposal and resulting hidden state into the next slot. The target transformer and its cache stay outside this experiment. These two short histories cannot estimate deployment acceptance or speed.

The code revision is `17f7132363c2399298d6283f3b475cc30a219b3b`. The wheel SHA256 is `46a6719d6ff6033b984eb8bddcb131de4b1f6a495fa2aef60c9195ed3cf8661e`. The runtime image SHA256 is `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The Flash revision remains `418b84aa0a1f4c912fe220f544f515a44b259389`. The new cache-only operation stops after appending the BF16 draft KV row. Normal draft execution retains its previous arithmetic.

## Checks

1. Bind each trace to the history and tensor hashes, model revision, tokenizer, prompt, target manifest and vocabulary decisions. Generate CPU controls with six threads in the pinned Linux runtime and check every round against the independent prepared and sparse CPU replay. Since both references are frozen, use the login CPU's 16-lane attention order on the GPU. The live synthetic draft's host probe is specific to its separate control.
2. Require exact ordered routes, proposal IDs and final emitted tokens. Compare the full logits, hidden and KV rows against the CPU controls. Require finite values, relative L2 ≤ 0.01, peak absolute logit difference ≤ 0.1 and absolute selected log-probability error ≤ 0.1 nat. The independent CPU history validation retains its 0.0001 nat limit and schema-specific score calculation.
3. On rejection, emit only the accepted prefix and the target correction. On full acceptance, include the target bonus. In either case keep only the first new KV row, whose input used a real target pair. Rebuild subsequent committed rows from the target states, including after an accepted proposal. Require exact equality with an independent clean device cache.
4. After each rejection, also test abandoning speculation for the entire rest of the trace. Append the target-only suffix and verify the full committed draft cache, including the final row. Count eligible proposals only through the first rejection. Exclude corrections, bonuses and target-only tails from accepted proposals.

The installed wheel passed Ruff, 98 focused Flash tests, 428 pinned runtime CPU tests and all ten GitHub checks. The expanded run including shared ordered tests passed 126 tests. Both CPU controls matched the independent rounds at every depth. A separate installed-wheel replay matched every stored logit, hidden and KV value exactly.

## Reproduction

Use fresh private output paths for each trace. Keep the staged draft and both history directories read-only. The first two commands using the module run on the login CPU. Run the final command inside a single MI210 Slurm allocation with one visible device. Use the same verified image and wheel. The sample assumes the CPU control file is available at the same path for both stages.

| History | Manifest SHA256 | CPU control SHA256 from this run |
| --- | --- | --- |
| Code | `b629e468971f7171375f76e028626a54a6d9f5247825f9976969085b6ae8c620` | `8de7f58de68a07b0659d4d9f79356d0b01e34e2bc48f6ed1558b530f2f27d989` |
| French | `d681a8a5b310bfea9822d500682ac52314a9f494b2df0b1dbc32fb96d802757f` | `188b069b39941c895e0712a6b2b45cafdacbf242aa3a23b3b3532ee4d4f6a5fd` |

~~~sh
module=vllm_cdna2.models.mistral5_flash.real_draft
export ATEN_CPU_CAPABILITY=avx2 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
control="$PRIVATE/check.safetensors"
python -m "$module" "$FLASH" "$HISTORY" "$control" --mode capture --manifest "$manifest"
ref=(--manifest "$manifest" --reference "$control" --sha256 "$(sha256sum "$control" | cut -d' ' -f1)")
python -m "$module" "$FLASH" "$HISTORY" "$PRIVATE/cpu.json" --mode cpu "${ref[@]}"
python -m "$module" "$FLASH" "$HISTORY" "$PRIVATE/mi210.json" --mode mi210 "${ref[@]}"
~~~

Use the SHA256 recorded at capture when transferring the CPU reference. Verify the pinned manifest before using either report. [Job 12527 passed](2026-12-28-flash-draft-results.md) on one MI210 with six CPUs and a 20-minute limit. Each prompt stops at its first mismatch. Omit the new device command to return to the verified offline CPU workflow. Keep serving disabled.
