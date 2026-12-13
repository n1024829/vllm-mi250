# E · Stress-test paired expert prefill

Follow the [shared CPU instructions](README.md#shared-instructions-for-every-task). Work on `codex/cpu-prefill`. This task can start immediately and does not depend on the scheduler study.

**Identify where pairing expert tiles is worth testing on an MI210.** The [existing experiment](../../MINI-PREFILL.md) already has a wheel builder, compiler results, interpreter checks and a synthetic benchmark. Extend its coverage to realistic chunk sequences and adverse routing. Keep the scheduler budget fixed at 512.

1. Read `scripts/prefill_stage.py`, `scripts/prefill_interpret.py`, `scripts/prefill_compile.py`, `scripts/prefill_bench.py` and `tests/inkling_helpers/prefill_device.py`. Build a CPU model of the actual planner and dispatch boundaries, cross-checked against the generated code or its interpreter. Model 255/256, 511/512/513, 1,024 and 3,840 input tokens. Show each chunk, fallback and expected launch count across loop visits. Include padded, mixed, batched decode and speculative requests, which must stay on the control path.
2. Exercise uniform, skewed, dispersed and deliberately odd expert runs with deterministic seeds. Check W13 token indexing versus W2 routed rows, unique writes, stale tails, both packed formats and no cross-expert reuse. Include an injected bad leader and a lost tail. Report active and inactive programs, logical weight loads, leftover tiles and the planning cost required to break even. Label all estimates and assumptions.
3. If cached tools are available, build a fresh parity control and paired wheel, then rerun the pinned gfx90a compilation and existing artefact checks. Compare register use, spills and decode executable hashes. Use a private compiler cache. If the toolchain is unavailable, continue the CPU checks and flag the gap.
4. Recommend a minimal device screen and stop conditions including the entire planner, W13, activation, W2 and combine. No hardware speedup can be inferred from a reduction in logical loads.

**Own only** `scripts/cpu_prefill.py`, `tests/tiers/cpu/test_cpu_prefill.py` and `prompts/parallel-cpu/results/E-prefill.md`. Run your new tests plus `tests/tiers/cpu/test_mini_prefill.py`. Record any dispatch or arithmetic defect with a minimal reproducible case.
