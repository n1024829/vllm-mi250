# F · Prepare the fusion A decode decision

Follow the [shared CPU instructions](README.md#shared-instructions-for-every-task). Work on `codex/cpu-fusion`. This task can start immediately.

**Determine whether fusion A merits its own end-to-end trial and rehearse that decision on the current Mini parity code.** The three component variants already matched 14/14 fixtures each. A was faster on seven of eight direct A versus activation-only shapes, but the one-token NVFP4 result was close. Keep B separate.

Read [component results](../mi210-diagnostics.md#component-results), [fusion protocol](../../MINI-FUSION.md), `scripts/mi210/expert_steps.py`, `scripts/fusion_cost.py`, `scripts/fusion_dry.py` and `scripts/fusion_bench.py`.

1. Build a CPU-only analysis of the earlier component samples if available. Compare A with its own in-process control and the direct activation-only comparison separately by format and token count. Report paired medians, win counts, variability and evidence gaps. If only published summaries are available, do not reconstruct artificial measured pairs.
2. Calculate the per-token time saving needed to improve 35.54 tokens/s by 5% and separately to match 37.61. Label this as a sensitivity calculation. Use matching trace counts only where evidenced. Never add isolated kernel savings together as a throughput prediction. The full-model benchmark requires fresh matched controls.
3. Exercise the existing dry harness with a new local control and A, or a synthetic fixture if build dependencies are missing. Add tests at and around the 5% gain, lower confidence bound, first-token latency and memory limits. Check stale control identity, changed prerequisite files, omitted model cases, a wrong engine order and a result that passes timing but fails correctness. Keep synthetic output ineligible for deployment.
4. List the exact prerequisites for an eventual A trial and whether the current fusion checks cover the five original reasoning controls. Document any missing comparison or mismatched test inventory for H. Leave the shared fusion and prefill checkers untouched.

**Own only** `scripts/cpu_fusion.py`, `tests/tiers/cpu/test_cpu_fusion.py` and `prompts/parallel-cpu/results/F-fusion.md`. Run your new tests plus `tests/tiers/cpu/test_mini_fusion.py`. Give a clear recommendation for A, activation-only or neither.
