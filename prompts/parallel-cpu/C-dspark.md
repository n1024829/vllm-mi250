# C · Separate DSpark context storage from missing draft execution

Follow the [shared CPU instructions](README.md#shared-instructions-for-every-task). Work on `codex/cpu-dspark`. This task can start immediately.

**Resolve the remaining evidence question before spending device time on DSpark.** Can an observer distinguish an intentional request for zero proposals from a missing callback on a real seven-proposal step?

Read [the handoff](../dspark-handoff.md#admission-and-order), `scripts/dspark_skip.py`, `cdna2/draft_evidence.py`, `scripts/dspark_pair.py`, `scripts/dspark_fake.py` and `scripts/dspark_device.py`. The desktop witness already covers an intermediate chunk and a known terminal step. The follow-up driver records requested steps. The original comparison must still reject unexplained missing execution.

1. Reproduce the existing witness on the local pinned vLLM source when available. Extend it in a separate CPU harness to follow a complete request through first chunk, final prefill, recovery, live verification and termination. Include natural EOS, length cap, rejection, full acceptance and two requests ending at different times. Distinguish a zero-proposal request from seven proposals with zero accepted.
2. Compare the original and diagnostic verifiers on the same events. Track requested count, phase, width, request ownership, stored context, callbacks and counters. Derive each classification from observed data. Flag any distinction the current fields cannot prove. Do not infer zero from a null callback or count context storage as live graph replay.
3. Test missing or inconsistent requested counts, mixed batches, out-of-order events, stale worker IDs, missing recovery, wrong width, a live eager fallback and a false terminal event. Exercise the normal passing path too. Keep the public comparison, positive acceptance requirement, cache restriction and admission gates unchanged.
4. Recommend the smallest additional observation for the future cache-off smoke test. Show which failures must stop comparison and which remain unresolved. Report synthetic and historical results separately.

**Own only** `scripts/cpu_dspark.py`, `tests/tiers/cpu/test_cpu_dspark.py` and `prompts/parallel-cpu/results/C-dspark.md`. Run your new tests plus `test_dspark_desktop.py` and `test_mini_parity.py` from the CPU tier. Keep any NumPy-dependent witness optional.
