# Working in this repository

Our immediate goal is verified Mistral 5 Nano generation on two MI210s. See the [active milestones and owners](ROADMAP.md#mini-and-mistral-5-ownership). Report progress as model output, correctness, capacity and measured speed. A PR or a submitted job alone is not a result.

## Work on the existing milestone

- **At most five open PRs across the repository, including drafts.** Check GitHub and the roadmap first. Reuse the owner's branch for related experiments, diagnostics, tests, repairs, documentation and retries. Never create a PR per task, run or hypothesis. During consolidation open no new PRs. A free slot is not a reason to invent work.
- A milestone can span several roadmap IDs and commits. Start isolated experiments from a clean commit before opening a PR. Coordinate one writer per branch and one operator per GPU experiment. Preserve other work and never force-push. Use a separate worktree for integration tests if needed.
- Each contributor owns integration and optimisation work. Speculative optimisation is welcome without prior profiling. State a hypothesis and baseline, isolate the change behind an opt-in flag, test correctness, then measure it. Keep negative results brief. Do not promote an unverified change to a default.
- Run the smallest relevant checks during iteration. Commit and record the revision, run the experiment, inspect failures, repair and repeat on the same branch. Push useful checkpoints and the exact candidate before qualification. Keep a short sanitised log in the existing PR. Avoid standalone tooling and planning unless they unblock a concrete experiment.
- Read relevant [architecture decisions](docs/decisions/README.md). Preserve [publisher precision](docs/decisions/0001-preserve-publisher-precision.md), notices, checkpoint identifiers, lock hashes and the root allowlist. Prefer shared kernels, lazy GPU imports, CPU contracts and numerical tests. If evidence challenges a decision, link it and explain why.

## GPU access

Use [the AMD Slurm rules](CONTRIBUTING.md#gpu-access). Submit project GPU work to **MI210 only**. No routine per-run approval or independent review is required for isolated development jobs. MI250 availability never gates MI210 work. Defer only MI250-specific claims. Use direct Slurm submissions when the installed controller cannot express the test. Never start a mixed or MI250-pinned batch.

Automatic scoped repairs are allowed. Limit login-host work to four logical CPUs in total at nice +15 or lower priority, subject to stricter site limits. Run heavy work on compute nodes or CI. Never run GPUs on the login host.

## GPU qualification before merge

- Keep incomplete work in draft. Before requesting merge, run the [full checks](CONTRIBUTING.md#before-review) and require one independent reviewer and squash merge. Do not merge without authorisation.
- Qualify GPU correctness, performance, memory and serving changes on representative hardware for the claimed workload, including opt-in paths, dependencies and profiles. Verify the changed path executed. CPU tests, compilation and short screens alone cannot qualify a full workload. Explain any GPU exemption for docs, tooling or CPU-only changes and cite original evidence for device claims.
- Link dated results with the tested commit, image, wheel, hardware, settings, coverage, limits and rollback. Recheck affected tests after relevant code, configuration or integration changes. Documentation-only updates do not invalidate results. Check parity before timing and report both launch orders, median and spread. Require two clean passes and rollback before enabling a new model. Keep incomplete claims in draft.

After GPU qualification work for a PR is complete, remove unnecessary Apptainer sandboxes, temporary rootfs directories and `.sif` images from the run directory. Keep evidence, logs, image hashes and build records; images remain rebuildable from the recorded commit.

## Privacy and anti-doxxing rules

- **No PII:** Never include real names, personal email addresses, physical addresses, phone numbers or IP addresses in source code, tests, logs or documentation.
- **Sanitize local paths:** Strip local machine usernames and absolute directory paths (for example `/Users/yourname/...`) from error logs, build scripts and config files.
- **Use dummy data:** Always use RFC-compliant mock data (for example `@example.com`, `555-0100`, `192.0.2.1`) for fixtures, seed scripts and examples.
