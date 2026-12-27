# Working in this repository

Start with the [roadmap milestones](ROADMAP.md#milestones), the issue assigned to you in the active milestone and live GitHub PRs. Report progress as model output, correctness, capacity and measured speed. A PR or a submitted job alone is not a result.

## Work on the assigned outcome

- **Work against one bounded issue and milestone at a time.** Each issue is a deliverable assigned to one owner and at most one milestone. Each PR closes one issue with `Fixes #N`. Group experiments, diagnostics, tests, repairs and retries on that issue's branch.
- **One primary outcome per contributor.** Drafts, parked branches and issues waiting on hardware or a dependency do not consume a slot. **Keep at most one non-draft PR per author awaiting the other contributor's review**; use draft only when work is not ready for review.
- **One PR delivers one [reviewable outcome](CONTRIBUTING.md#milestones-issues-and-prs).** Assign it to its owner and set the milestone. Link the issue and include baseline, scope, dependencies, evidence and rollback. Start isolated experiments from a clean commit before opening a PR. Coordinate one writer per branch and one operator per GPU experiment. Preserve other work and never force-push. Use a separate worktree for integration tests if needed.
- If a PR is blocked on unavailable hardware or a distant dependency, close it while retaining the branch and issue, and reopen or rework when unblocked. Keep incomplete work in draft only while actively progressing.
- Each contributor owns integration and optimisation work. You can try a bounded optimisation before profiling. Follow the [inference policy](ROADMAP.md#roadmap) for official decoders. State a hypothesis and baseline, isolate the change behind an opt-in flag and declare the comparison before testing. For an experiment round, record negative results, remove rejected paths and explain the decision. Do not promote an unverified change to a default.
- Run the smallest relevant checks during iteration. Commit and record the revision, run the experiment, inspect failures, repair and repeat on the same branch. Push useful checkpoints and the exact candidate before qualification. Keep a short sanitised log on the existing PR. Avoid standalone tooling and planning unless it unblocks a concrete experiment.
- Read relevant [architecture decisions](docs/decisions/README.md). Preserve [publisher precision](docs/decisions/0001-preserve-publisher-precision.md), notices, checkpoint identifiers, lock hashes and the root allowlist. Prefer shared kernels, lazy GPU imports, CPU contracts and numerical tests. If evidence challenges a decision, link it and explain why.

## Numerical qualification

Follow [ADR 0002](docs/decisions/0002-numerical-qualification.md) for Nano, Flash and Inkling 2 Mini. Use the acceptance criteria in the [roadmap](ROADMAP.md#numerical-qualification) and the relevant milestone. Mobocop owns kernel changes. n1024829 owns shared quality criteria and the Flash draft comparison.

- **Reference is the default.** Preserve existing model limits, exact checks and failure records. Keep the reference runnable for rollback.
- **Opt-in performance experiments** may change reduction order with FP32 accumulation. Preserve publisher precision, routing semantics, cache isolation and target verification. Check dispatch and invariants first. Stop on unexplained drift or a broken invariant.
- Label early timings **diagnostic** and record differences alongside them. Before claiming a gain, pass the declared quality checks on held-out workloads, including long histories where relevant. Never turn an exact failure into a pass by changing the threshold afterwards.

## GPU access

Use [the AMD Slurm rules](CONTRIBUTING.md#gpu-access). Submit project GPU work to **MI210 only**. No routine per-run approval or independent review is required for isolated development jobs. MI250 availability never gates MI210 work. Defer only MI250-specific claims. Use direct Slurm submissions when the installed controller cannot express the test. Never start a mixed or MI250-pinned batch.

Automatic scoped repairs are allowed. Limit login-host work to four logical CPUs in total at nice +15 or lower priority, subject to stricter site limits. Run heavy work on compute nodes or CI. Never run GPUs on the login host.

## GPU qualification before merge

- Keep incomplete work in draft. Before requesting merge, run the [full checks](CONTRIBUTING.md#before-review) and require one independent reviewer and squash merge. Do not merge without authorisation.
- Qualify GPU correctness, performance, memory and serving changes on representative hardware for the claimed workload, including opt-in paths, dependencies and profiles. Verify the changed path executed. CPU tests, compilation and short screens alone cannot qualify a full workload. Explain any GPU exemption for docs, tooling or CPU-only changes and cite original evidence for device claims.
- Link dated results with the tested commit, image, wheel, hardware, settings, coverage, limits and rollback. Recheck affected tests after relevant code, configuration or integration changes. Documentation-only updates do not invalidate results. Pass the applicable numerical checks before qualification timings. Report both launch orders, median and spread. Require two clean passes and rollback before enabling a new model. Keep incomplete claims in draft.

After GPU qualification work for a PR is complete, remove unnecessary Apptainer sandboxes, temporary rootfs directories and `.sif` images from the run directory. Keep evidence, logs, image hashes and build records; images remain rebuildable from the recorded commit.

## Privacy and anti-doxxing rules

- **No PII:** Never include real names, personal email addresses, physical addresses, phone numbers or IP addresses in source code, tests, logs or documentation.
- **Sanitize local paths:** Strip local machine usernames and absolute directory paths (for example `/Users/yourname/...`) from error logs, build scripts and config files.
- **Use dummy data:** Always use RFC-compliant mock data (for example `@example.com`, `555-0100`, `192.0.2.1`) for fixtures, seed scripts and examples.
