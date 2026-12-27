# Contributing

## Milestones, issues and PRs

Work is organised as GitHub milestones, issues and pull requests.

- A **milestone** is a [roadmap objective](ROADMAP.md#milestones) whose description holds its exit criteria. Milestones have no due dates. GitHub tracks progress from its issues and pull requests.
- An **issue** is the smallest independently reviewable deliverable, with a definition of done, acceptance criteria and at most one milestone. Record scope, non-goals, dependencies and acceptance evidence there. Do not duplicate milestone or roadmap status in the issue. If an outcome needs several increments, split it into separately claimable sub-issues under a parent or tracking issue. A tracking issue is closed only when all its acceptance criteria pass, not by a partial PR.
- A **pull request** implements exactly one issue and closes it with `Closes #N`. Use `Refs #N` only for a parent or tracking issue or other related context, never instead of the closing link. Assign the PR to yourself and set the milestone. Keep it short-lived; land increments behind opt-in flags rather than keeping a multi-week integration PR.

Before claiming an unassigned issue, check current assignments, branches and open PRs. Recheck the claim before coding and resolve any overlap before pushing. Record dependencies and shared-interface changes on the issue. Claim an issue by assigning yourself and work on it until complete. If an issue is blocked on hardware or a dependency, mark it `blocked`, record what is outstanding and continue with another issue or PR. Start from main on `dev/<outcome>` unless the issue names an existing branch; keep existing branch names. Use an outcome in the title, such as “Reduce Nano time to first token”. Keep roadmap IDs and priorities in the issue body or labels, not in the title.

If you park work indefinitely, leave the commit, evidence and next step on the issue and branch, then release the assignee or explicitly hand over the claim. Recheck against current main before final qualification.

- **Open PRs when they are ready.** Any number of PRs may be open per contributor, including drafts and PRs awaiting hardware. Progress at pace; there is no PR count limit and waiting PRs do not block new work.
- **Keep blocked work moving.** A PR missing required hardware qualification stays in draft with the `blocked` label and the outstanding check stated on the PR. An issue waiting on a dependency records the blocker and `blocked` label on the issue. A fully qualified PR awaiting review can stay ready. All three cases allow independent work to continue.
- **Review does not gate starting new work.** Request review when a PR is ready for the other contributor and continue with other work while waiting. Never force-push.

### Shared kernel handoff

Agree on shapes, layouts, routing order, scale layout, flags, scratch and fixed comparison controls before changing a shared interface. Preserve [publisher weights](docs/decisions/0001-preserve-publisher-precision.md). Hand over the tested revision, wheel and image identities, fixture IDs, parity, rollback and job ID. Hold the kernel fixed when comparing speculative strategies and disable speculation when comparing kernels. Check correctness before any speed claim. Recheck evidence after integration.

The description should give a reviewer what they need to decide whether the work is complete.

- Link the issue and milestone. State the baseline, intended result, scope, dependencies and rollback.
- Track experiments, implementation, diagnostics, repairs and validation as checklist items and commits on that PR. Keep tested revisions and evidence links when updating the summary.
- Report correctness, timings, resource costs, regressions and rollback against the same control. Record what changed and what remains untested.

An experiment round can finish with a measured negative result. Preserve reproducible evidence, remove rejected implementations and explain what to retain. Close the investigation only if that answers its stated question. Apply the usual checks and review to the retained changes. A later round needs a distinct question and should refer to the earlier decision.

One contributor writes each branch. The other can test an exact commit in an isolated worktree and send back a result. Agree who submits each job. Share the commit, interface, fixtures, flags and rollback. Preserve branches and receipts when parking work. Check the issue and milestone before reusing a closed PR, which may never have merged.

## Development loop

1. Pick a model result or a bounded optimisation hypothesis. Experiments can precede profiling. Follow the [official decoder policy](ROADMAP.md#roadmap). Keep a working baseline and change one variable at a time.
2. Run focused tests and commit locally. An isolated GPU experiment can run before opening a PR or requesting review. Record the exact source used. Push shared checkpoints to the same branch. Use a clean, published revision for final qualification.
3. Inspect actual outputs and Slurm accounting. Repair failures on the same branch. Retry after a relevant change, respecting run-specific limits. Continue independent work while waiting. Prefer existing tools or direct Slurm over new infrastructure.
4. Update one short log with date, commit, job, hardware, image and wheel identity, settings, result and next action. Link durable findings in docs/research where useful. Keep raw logs, credentials, checkpoints and private inputs outside Git. Report failures and narrow coverage honestly.

## Before review

Run the complete suite on the integrated candidate before merge. Reuse verified CI results for the same revision and environment. During iteration select the relevant subset. Use Python 3.11 or later. Install CPU PyTorch first for draft tests. From the checkout run

~~~sh
python -m pip install -e '.[test,draft,mistral5,dev]'
pre-commit install
git config blame.ignoreRevsFile .git-blame-ignore-revs
ruff check
ruff format --check
python -m pytest --tier cpu
python -m pytest --tier draft_cpu
uv build
~~~

Run runtime_cpu in the pinned image when available. Use --tier for collection isolation. Report missing coverage, uncertainties, pass thresholds, rollback and estimated GPU minutes before marking an item ready-gpu. Docs-only changes need no GPU.

## GPU access

Submit project GPU jobs, including retries, through `sbatch` on the AMD cluster with **only the MI210 partition** (`--partition=MI210`). Confirm the partition, device count and memory entitlement before launch. Use `srun` only inside the allocation, respect site limits and run exclusively on assigned compute devices. Keep both ranks on one node for the current TP2 studies. Check existing jobs and receipts before submitting. Never wait for MI250, claim MI250 results from MI210, or launch a batch that can route there. Preserve device-specific evidence and defer only the unavailable hardware comparison.

Routine isolated AMD Slurm tests require no per-job approval or separate pre-run review. This supersedes older blanket PR, review and approval instructions for those experiments. Preserve technical prerequisites, pinned images and wheels, checkpoint integrity, resource budgets, stop conditions, process isolation and rollback. Review privileged, shared deployment or access changes separately. Other GPU use, including interactive allocations, other clusters and rentals, still requires explicit per-run approval.

Automatic repairs are permitted within the assigned outcome. On the login host use at most four logical CPUs across all work at nice +15 or lower priority and obey stricter site limits. Use compute allocations or CI for heavy builds, tests and checkpoint preparation. Keep private data on permitted infrastructure. Verify the installed controller's limits and repair setting. If unsuitable, use the direct development loop without changing shared settings.

## Review and merge

Require the CPU, draft, lint, import, build, hygiene and pinned API checks plus one reviewer before squash merge. Follow [GPU qualification before merge](AGENTS.md#gpu-qualification-before-merge). For performance claims compare matched inputs, pass the applicable [numerical checks](docs/decisions/0002-numerical-qualification.md) first and report both launch orders, medians, spread, regressions and rollback. Label any earlier timing diagnostic. Keep main wheel-buildable. Separate mechanical moves, numerical changes and formatting.

For a formatting-only or move-only PR, add the full SHA of the resulting squash commit on main to `.git-blame-ignore-revs` in the next relevant outcome PR. Include a comment describing the change. Leave mixed commits visible so blame retains functional changes. Verify the file with `git blame --ignore-revs-file .git-blame-ignore-revs -- CONTRIBUTING.md`.

New models need architecture, locked weights, tokenizer, precision, a CPU oracle, speculative status and a model page. Keep serving disabled until two clean GPU passes and rollback. Start with common kernels. Model-specific fusion may be explored speculatively. Measure its effect before recommending adoption. Preserve numerical bounds and put experiments behind explicit flags. Change defaults only after qualification.
