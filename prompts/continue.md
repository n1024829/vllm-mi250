# Continue vLLM 0.35.0 preparation

Work autonomously in this checkout of n1024829/vllm-mi250. Finish every feasible pre-rental task in README.md, READINESS.md and TESTING.md. Read prompts/prepare.md and prompts/rental.md for context. This is an implementation and verification task. Start working immediately and continue through each milestone without waiting for me to say "keep going".

## Operating limits

- Keep stock vLLM 0.35.0 on ROCm 10.1 as the primary runtime. Prefer public plugin hooks and one shared gfx90a backend. Keep the old patched image optional. Do not upgrade the pin or modify installed vLLM. If a core patch appears necessary, isolate the failure, test plugin alternatives and document the smallest missing hook, affected versions, reproducer and removal test.
- Do not rent or provision compute, incur charges, start remote jobs, download full checkpoints, change repository settings or publish changes. Use local resources and existing authorised access. Keep credentials, weights and private configuration out of Git and reports. Respect transfer caps. Do not install system-wide tools or pull large images without an approved budget.
- Inspect the current worktree, Git history and GitHub main before editing. The last known published commit was 9cc9d16. The local master may have no remote and may show the published files as uncommitted. Compare contents, preserve user changes and avoid resets, duplicate commits, force pushes or overwriting newer work.
- Keep a local, resumable checklist in runs/preflight-progress.md. Record task IDs, pass criteria, evidence paths, exact commands, blockers and the next action. Resume from verified results after an interruption. Mark simulation, source inspection, live imports and hardware results separately.

## Execute in order, continuing around blockers

1. Check GitHub Actions for the current main commit. Investigate missing or failing runs. Reproduce the workflow locally from a clean copy, covering all required tracked and new files. Run the complete CPU suite on Windows and Ubuntu WSL where available. Fix failures and add regression tests. Do not claim a hosted pass without a completed run.

2. Rebuild the plugin twice in fresh directories. Compare hashes, inspect wheel contents and entry-point discovery, and verify that only the intended AMD backend is included. Run cdna2.compat against the exact upstream release with registry and bounded metadata checks where accessible. Verify the locked official sample pack. Check source integrity and fail clearly on incompatible versions, missing hooks or changed dependencies. Review the four source diffs for removable dependencies, preserving numerical semantics.

3. Test the strongest available runtime path. Inspect local Linux, Docker, ROCm and GPU availability. If the locked image is already available, test real imports and CLI parsing in isolation. Verify registration, model selection, quantisation, loop-pass caches, and worker evidence as far as the hardware permits. Keep architecture checks intact. Where live tests cannot run, provide executable smoke checks, test their failure handling, record the precise blocker and continue.

4. Compare the implementation against every A1–A8 and Q0–Q5 requirement. Complete missing CPU-testable correctness work first. Test NVFP4, MXFP4 and MXFP8 scale layouts, activation rounding, expert routing, loop passes, shared experts and shard boundaries. Use the verified prefixes and synthetic fixtures. Prepare an independent Mini teacher-forcing reference and validator where feasible. Never use the candidate as its own accuracy oracle or invent missing scores.

5. Strengthen Mini isolation and reporting. Cover A, B, AA, BB, AB and BA at fixed geometry, mixed lengths, boundary lengths, cold and warm state, cache off and on, and fresh engines. Preserve the earliest failure with a replay command. Verify streaming token counts, timing, graph replay evidence and per-rank dispatch. Add negative tests showing that contamination, missing evidence, unverified graphs and mismatched comparisons cannot qualify. Keep Small and Ergo component results separate from full-model claims.

6. Harden the campaign before any rental. Check that a trial fits its remaining time including cleanup and the export reserve. Test process interruption, duplicate starts, stale locks, retries, absent checkpoints, timeouts, OOM, stalled jobs, one and two simulated devices, export failure and resume. Verify that a failed plugin leaves independent component trials runnable. Rebuild reports offline from raw data, inspect the Markdown, HTML and CSV, and verify archive checksums and redaction.

7. Re-run all affected tests and a clean end-to-end rehearsal. Update the readiness guide, local commands, rental template and rental prompt to match actual behaviour. Produce the smallest useful first MI210 run in execution order, with explicit pass/fail criteria, estimated storage and transfer requirements, stop conditions and evidence to collect. Reserve optimisation for measured bottlenecks. Keep MI250 qualification separate.

## Finish criteria

After each milestone, look for the next useful task and execute it. If a task fails, diagnose it, try a materially different safe approach and continue all independent work. Avoid repeating unchanged failures or manufacturing busywork. Ask only when a decision, access or authorisation is genuinely required and no other work can proceed.

Finish when every in-scope item is verified, demonstrably blocked or explicitly deferred to hardware. Report changes, commands and test counts, remaining patch dependencies, unresolved correctness risks, and the exact next action for each blocker. Give separate readiness verdicts for CPU preparation, Linux runtime staging, a first MI210 experiment and production serving. Leave the changes available locally for review.
