# B · Check independent Mini score evidence

Follow the [shared CPU instructions](README.md#shared-instructions-for-every-task). Work on `codex/cpu-reference`. This task can start immediately.

**Build a read-only preflight for the independent score package.** Determine what can be checked from real files today and list exactly what an external producer and reviewer still need to provide.

Read [Independent reference](../../REVIEW-RUNBOOK.md#independent-reference), `cdna2/oracle.py`, `cdna2/qualification.py`, `configs/oracle.example.json` and `scripts/review-reference.py`. The existing validator checks structure. A reviewer still has to authenticate provenance and calibration.

1. Add a standalone offline command taking explicit local paths for the producer source, calibration material, metadata, raw logits and score file. Check actual file digests against declarations, recompute greedy hashes, and reuse the existing oracle functions to reconstruct and compare scores where possible. Explain absent evidence by component. Do not search private directories for credentials or upload anything.
2. Verify both historical inputs and at least one distinct held-out sequence. Check ordered prefixes, unpadded vocabulary, finite values, exact greedy continuation, EOS handling, FP32 head metadata and recipe identity. Separate what the raw teacher-forced rows prove from what needs an independent greedy trace. Bound memory while processing rows.
3. Test changed bytes with stale hashes, omitted or reordered rows, duplicate cases, wrong dimensions, non-finite values, EOS followed by more tokens, and a self-labelled diagnostic. Use generated fixtures and the example metadata to show what remains blocked. No synthetic or local CPU output can certify independence. Never create a fake reviewer attestation or change the oracle validator.
4. Produce a short checklist of missing artefacts, including which stage comparisons need external calibration. If real material is absent, still finish the checker and tests.

**Own only** `scripts/cpu_reference.py`, `tests/tiers/cpu/test_cpu_reference.py` and `prompts/parallel-cpu/results/B-reference.md`. Run your new tests and the oracle-related cases in `tests/tiers/cpu/test_review.py`. Include a redacted example of a blocked result.
