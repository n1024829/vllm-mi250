# M2.2 · Allocated Nano worker handoff · 22 December 2026

The bounded runner now retains inherited ROCr, HIP, CUDA and ordinal masks. A Slurm job with no assignment or only empty masks fails before launch. The existing standalone device-zero default remains available on the dedicated host. Seven CPU checks exercise these cases. The Windows wheel passed offline preparation against the complete staged Nano checkpoint. All four archived digest groups matched and a clean installation verified the kit.

| Local artifact | SHA256 |
| --- | --- |
| Wheel | `2fbdf210e499d886015ebe5c8222cd186f8b1eb3634c9c65a37363551b6addc3` |
| Manifest | `539f5ef2024c4ac659f386a443abc7da2ae6da32ac44c06475d193b71fde550d` |

Use this checkout for both the [sealed inputs](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline) and the installed wheel. Rebuild in the pinned Linux runtime. Record actual commit, image, wheel and manifest hashes. Run the offline check with CPU mode and no visible devices. Run the device step only inside a Slurm job with one assigned MI250 die. Preserve the scheduler masks and job ID inside the image, including when using clean environment mode. Keep the two tokenizer files mounted as described in the kit launcher. Use fresh evidence paths outside Git. Set STOP_EPOCH to the Unix deadline within the allocation. Start with all unrelated experiment flags unset.

~~~sh
M=vllm_cdna2.models.mistral5_nano.run_4k
VLLM_TARGET_DEVICE=cpu python -m "$M" check "$MODEL" "$KIT" "$MANIFEST_SHA256"
~~~

For the separate device job use

~~~sh
set -eu
unset VLLM_TARGET_DEVICE TRITON_INTERPRET
test -n "$SLURM_JOB_ID"
M=vllm_cdna2.models.mistral5_nano.run_4k
python -u -m "$M" run "$MODEL" "$KIT" "$MANIFEST_SHA256" "$EVIDENCE/$RUN_ID" \
  --approved-run "$RUN_ID" --stop-epoch "$STOP_EPOCH" --focus mtp-1
~~~

Allow 90 minutes for the [long MTP diagnostic](2026-12-22-nano-long-mtp.md). Require real acceptance, rejection beyond eight decisions followed by correct continuation, exact live state and a successful diagnostic receipt. For the separate paired campaign use a new run ID and deadline, omit `--focus mtp-1` and reserve a further 90 minutes. Incomplete work or a single direction cannot establish performance.

Stop at any failed control, unsupported device, visibility mismatch or insufficient budget. Require two repeatable passes per engine, matching IDs and finishes, each score within 0.10 nat, mixed requests, HTTP and 4K recovery. Check status.json and report both launch orders with medians and ranges after parity. For rollback remove speculation and restart the eager target with empty caches. Require health and a known completion. Keep serving disabled and the PR in draft pending Linux checks and hardware review.

## Desktop verification

Tested code `1f6c535a182f42c14457fe8a58758b03e141809f`. The updated worker and graph integration were rechecked with the wheel above. Ruff, static vLLM APIs, wheel inspection, bare imports and fixture verification passed. Windows CPU passed 761 with six Linux skips and a missing Bash launcher failure. Draft CPU passed 463 with one required Linux skip. Repeat both tiers and runtime CPU in the pinned Linux environment before qualification.
