# Working in this repository

Check the [roadmap milestones](ROADMAP.md#milestones) and live GitHub issues, branches and PRs before picking work. Report progress as model output, correctness, capacity and measured speed. A PR or a submitted job alone is not a result.

## Claim and complete issues

- **Leave the backlog unassigned.** Creating, prioritising or scheduling issues never reserves them. Split larger outcomes into independently reviewable child issues in at most one milestone each. Leave tracking parents and future steps unassigned.
- **[Claim the issue when starting or resuming work](CONTRIBUTING.md#starting-and-pausing-work).** Check assignees, handovers, branches, open PRs and running jobs. As the first step of implementation, investigation or qualification, run `python scripts/start_issue.py N` or assign yourself on GitHub and verify the claim. Do this before editing or submitting a job. Stop on any overlap or unconfirmed assignment. Repeat for each task as it starts, never in bulk.
- **Keep the claim current.** Stay assigned while working, monitoring jobs or following up on review. If work is parked or handed back, record the branch, commit, evidence, blocker and next step, then unassign yourself from the issue and any parked draft. The next contributor claims it when resuming.
- **[Check the work queue](CONTRIBUTING.md#work-queue).** Include unassigned `waiting-for-gpu` issues in automatic scheduling. Reserve `blocked` for a concrete unresolved prerequisite. Reassess affected issues and PRs after dependencies finish or allocations end, and check stale blockers before declaring the queue empty. Update handovers without reserving work.
- **Keep PRs in draft until qualified.** Record outstanding tests and use the same waiting or blocked status as the issue. Remove queue labels on resumption. Mark completed issues `ready-for-review` and their PRs ready. Continue independent work while awaiting review.
- **Coordinate concurrent work.** Each PR implements exactly one issue and closes it with `Closes #N`. Use `Refs #N` only for related context or a parent tracking issue. Group experiments, diagnostics, tests, repairs and retries on that issue's branch. Record dependencies and shared-interface changes on the issue. Follow the [shared kernel handoff](CONTRIBUTING.md#shared-kernel-handoff). Recheck against current main before final qualification.
- **One PR delivers one [reviewable outcome](CONTRIBUTING.md#milestones-issues-and-prs).** Assign it to yourself and set the milestone. Link the issue and include baseline, scope, dependencies, evidence and rollback. Start isolated experiments from a clean commit before opening a PR. Coordinate one writer per branch and one operator per GPU experiment. Preserve other work and never force-push. Use a separate worktree for integration tests if needed.
- You can try a bounded optimisation before profiling. Follow the [inference policy](ROADMAP.md#roadmap) for official decoders. State a hypothesis and baseline, isolate the change behind an opt-in flag and declare the comparison before testing. For an experiment round, record negative results, remove rejected paths and explain the decision. Do not promote an unverified change to a default.
- Run the smallest relevant checks during iteration. Commit and record the revision, run the experiment, inspect failures, repair and repeat on the same branch. Push useful checkpoints and the exact candidate before qualification. Keep a short sanitised log on the existing PR. Avoid standalone tooling and planning unless it unblocks a concrete experiment.
- Read relevant [architecture decisions](docs/decisions/README.md). Preserve [publisher precision](docs/decisions/0001-preserve-publisher-precision.md), notices, checkpoint identifiers, lock hashes and the root allowlist. Prefer shared kernels, lazy GPU imports, CPU contracts and numerical tests. If evidence challenges a decision, link it and explain why.

## Numerical qualification

Follow [ADR 0002](docs/decisions/0002-numerical-qualification.md) for Nano, Flash and Inkling 2 Mini. Use the acceptance criteria in the [roadmap](ROADMAP.md#numerical-qualification) and the relevant milestone.

- **Reference is the default.** Preserve existing model limits, exact checks and failure records. Keep the reference runnable for rollback.
- **Opt-in performance experiments** may change reduction order with FP32 accumulation. Preserve publisher precision, routing semantics, cache isolation and target verification. Check dispatch and invariants first. Stop on unexplained drift or a broken invariant.
- For Nano experiments outside these modes, follow [ADR 0003](docs/decisions/0003-nano-format-quality.md). Register a separate software comparison before opening fresh results. Preserve all prior verdicts. A research pass cannot satisfy a production gate or establish hardware equivalence.
- Label early timings **diagnostic** and record differences alongside them. Before claiming a gain, pass the declared quality checks on held-out workloads, including long histories where relevant. Never turn an exact failure into a pass by changing the threshold afterwards.
- For Nano, follow the [MI210 performance priorities](ROADMAP.md#mi210-performance-priorities) and [screening procedure](CONTRIBUTING.md#performance-experiments). [ADR 0005](docs/decisions/0005-nano-performance-qualification.md) is a proposal. Existing numerical and deployment checks remain in force.

## GPU access

Use [the AMD Slurm rules](CONTRIBUTING.md#gpu-access). Submit project GPU work to **MI210 only**. No routine per-run approval or independent review is required for isolated development jobs. MI250 availability never gates MI210 work. Defer only MI250-specific claims. Use direct Slurm submissions when the installed controller cannot express the test. Never start a mixed or MI250-pinned batch.

**[Isolate Slurm jobs](CONTRIBUTING.md#slurm-node-isolation) across both contributors, all sessions and every model.** Never place a separate CPU-only allocation on a GPU job's node. Request `--exclusive` for GPU benchmarks where permitted. Use disjoint nodes or verified `afterany` dependencies for conflicting jobs. Check placement at startup and accounting afterwards.

Treat SIGKILL within a few seconds of another allocation ending on the same node as a suspected infrastructure failure. Preserve the failed run. A fresh isolated retry may change placement only and must keep the original gates and retry limits.

Automatic scoped repairs are allowed. On the login host, use at most 16 logical CPUs in total across all sessions. Run at nice +15 or lower priority and obey stricter site limits. Run heavy work on compute nodes or CI. Never run GPUs on the login host.

## GPU qualification before merge

- For each ready PR, use one independent model session to [review the current revision](CONTRIBUTING.md#review-and-merge). Each contributor may choose the model and tool. Record the verdict on the PR.
- Keep incomplete work in draft. Before requesting merge, run the [full checks](CONTRIBUTING.md#before-review) and require one independent reviewer and squash merge. Do not merge without authorisation.
- Qualify GPU correctness, performance, memory and serving changes on representative hardware for the claimed workload, including opt-in paths, dependencies and profiles. Verify the changed path executed. CPU tests, compilation and short screens alone cannot qualify a full workload. Explain any GPU exemption for docs, tooling or CPU-only changes and cite original evidence for device claims.
- Link dated results with the tested commit, image, wheel, hardware, settings, coverage, limits and rollback. Recheck affected tests after relevant code, configuration or integration changes. Documentation-only updates do not invalidate results. Pass the applicable numerical checks before qualification timings. Report both launch orders, median and spread. Require two clean passes and rollback before enabling a new model. Keep incomplete claims in draft.

After GPU qualification work for a PR is complete, remove unnecessary Apptainer sandboxes, temporary rootfs directories and `.sif` images from the run directory. Keep evidence, logs, image hashes and build records; images remain rebuildable from the recorded commit.

## Privacy and anti-doxxing rules

- **No PII:** Never include real names, personal email addresses, physical addresses, phone numbers or IP addresses in source code, tests, logs or documentation.
- **Sanitize local paths:** Strip local machine usernames and absolute directory paths (for example `/Users/yourname/...`) from error logs, build scripts and config files.
- **Use dummy data:** Always use RFC-compliant mock data (for example `@example.com`, `555-0100`, `192.0.2.1`) for fixtures, seed scripts and examples.
