# M2.16 · Allocated Nano worker handoff · 22 December 2026

The bounded runner now retains inherited ROCr, HIP, CUDA and ordinal masks. A Slurm job with no assignment or only empty masks fails before launch. The existing standalone device-zero default remains available on the dedicated host. Seven CPU checks exercise these cases. The Windows wheel passed offline preparation against the complete staged Nano checkpoint. All four archived digest groups matched and a clean installation verified the kit.

| Local artifact | SHA256 |
| --- | --- |
| Wheel | `b3fba457ded8c89c08bec526b247c2991b2b99450300c24df161101e1a6d97b6` |
| Manifest | `d55b8db535552ef875c787d920c18fefda50f55489861ff16918fbae31f5e7dd` |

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
  --approved-run "$RUN_ID" --stop-epoch "$STOP_EPOCH" --campaign "$CAMPAIGN"
~~~

Set CAMPAIGN separately to `qualify-conv`, `qualify-rms`, `qualify-wave` or `qualify-softmax`. Allow 90–120 minutes each. Require [peer isolation](https://github.com/n1024829/vllm-mi250/pull/7) before combining prefill work. Only after conv, RMS and wave each pass on the same wheel allow `qualify-stack` for another 90–120 minutes. Keep softmax separate. Require measured dispatch, rollback counters and the [full paired protocol](2026-12-21-nano-model-comparison.md).

Stop at any failed control, unsupported device, visibility mismatch or insufficient budget. Require two repeatable passes per engine, matching IDs and finishes, each score within 0.10 nat, mixed requests, HTTP and 4K recovery. Check status.json and report both launch orders with medians and ranges after parity. For rollback clear every kernel switch, restore the combined control, verify zero extra dispatch and then clear graph and prefill for eager operation. Require health and a known completion. Keep serving disabled and the PR in draft pending Linux checks and hardware review.

## Desktop verification

Tested code `a56f3ef2c5f3cac59d0df754c7b0935e3a1b7694`. The updated worker and graph integration were rechecked with the wheel above. Ruff, static vLLM APIs, wheel inspection, bare imports and fixture verification passed. Windows CPU passed 779 with six Linux skips and a missing Bash launcher failure. Draft CPU passed 480 with one required Linux skip. Repeat both tiers and runtime CPU in the pinned Linux environment before qualification.
