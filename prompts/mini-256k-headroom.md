# Prepare the next Mini MI210 test on CPU

Prepare and verify a private BF16-only test package for one future MI210 run. The question is whether 16 extra model positions prevent shortened DSpark verification blocks on the original warm 256K workload while preserving retrieval, replay and output accounting. Work offline in this checkout. Leave WiLine stopped. This task grants no permission to rent, start, connect, transfer, publish, change serving defaults or execute generated output. The previous deadline and guest timer permission have expired.

Read the [18 December diagnostic report](../runs/wiline-mi210-20261218T102200Z-diag/REPORT.md), its adjacent `bound.py` and `bound.json`, the [original r2 report](../runs/wiline-mi210-20261218T001300Z-study/REPORT.md), [study design](../MINI-STUDY.md) and [earlier handoff](../runs/cpu18/HANDOFF.md). Use the latest diagnostic evidence where the older plans differ. Preserve existing edits and frozen evidence. Use fresh private directories under `runs/`. Flag missing inputs or unverifiable evidence explicitly.

## Establish the regression

The original 262,912-position window exactly fit 262,144 history tokens, a 512-token suffix and 256 outputs. All outputs were accounted for. The last four scheduled widths were 6, 2, 3 and 2. The retained trace lacks per-call target replay proof. At 4K, the exact-fit control reproduced two non-graph target calls. Increasing the window from 4,096 to 4,112 passed both short GPU cases. The 3,840-token prompt matched through output 249 by slice hashes. Different slicing left the last seven tokens unresolved.

1. Write failing tests first. Reproduce the exact-fit failure and the short fix on CPU. Independently check the bound against the pinned scheduler, including the sample reserve, pending steps, rejection, rollback, final zero-proposal step, slot reuse and concurrent drains. Verify the one-pending-step assumption for the planned configuration. Preserve the exact-fit failure as a regression.
2. Add a request-level digest over ordered committed token IDs independent of streaming boundaries. Test identical sequences split differently and mutations in the final seven tokens. Compare retained outputs only if the underlying IDs exist. Otherwise record parity as unknown and prepare a short paired replay for the next boot. Keep raw IDs private. Report sampled differences separately from scheduling failures.

## Build one opt-in long candidate

Start from [the short diagnostic](../scripts/mini_diagnostic.py) and [the long driver](../scripts/mini_study_driver.py). Prepare a separately labelled **262,928-position** configuration. Change only the available window. Check worker guards, launch arguments, page rounding, KV capacity, memory, trace validation, package reconstruction and supervisor admission. Preserve the stock 262,912 plan and all existing replay checks. Give no throughput credit for spare positions or padding.

- Keep packed NVFP4 W13/W2, BF16 target and draft caches, seven greedy proposals, standard rejection and the original sampled target settings. Mixed INT8 failed GPU accuracy. Exclude it, sampler comparisons and unrelated component jobs.
- Require recovery, isolation, known answer and the 32 → 24 → 16 → 8 drain. Preserve the 4,096-token scheduler budget, 16,384 retention and 168-row multi-reader cap. Check 16K reuse before one cold 256K fill. Verify all retrieval answers, repeated tokens, score tolerances and expected cache hits.
- Exercise the original 512-token warm C1 suffix first. Then use fresh 32-token branches at C1 and C4 with seeds 121705 and 121706. Require 262,144 hits per changed branch and 256 committed outputs per measured request. Keep cold fill, warm suffix and branch metrics separate.
- Correlate scheduler, worker, draft, actual target replay and returns by request and phase. Fail closed on missing evidence, fallback, short blocks, stale ownership, preemption, bad hits, excess rows or incomplete output. Save a redacted first-failure record. Never promote diagnostic timings or infer target replay from draft replay.

## Check and hand off

Run focused regressions, the full CPU suite and synthetic end-to-end success and failure cases. Exercise timeouts, insufficient time, failed recovery and corrupted packages. Fix failures on CPU and rerun the affected checks. Freeze a fresh BF16-only archive, verify its SHA-256 and manifest independently, rehearse from a clean extraction and check the tree again. Document any remaining device-only uncertainties.

Write a private `HANDOFF.md` with the decision to proceed or defer, exact commands, hashes, test counts, expected observations, stop conditions and a proposed UTC budget. Allow 165 minutes for one long configuration plus 75 minutes for collection and shutdown, **plus** startup, preflight and any short replays. Four hours alone leaves no startup margin. Require fresh user approval, reconciled billing, verified shutdown protection and one supervisor before a later boot. Stop early and verify provider shutdown after collection. End this preparation task with the GPU still stopped.
