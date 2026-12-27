# Contributing

## One PR per outcome

Choose a [roadmap outcome](ROADMAP.md#mini-and-mistral-5-ownership). Check live open PRs and assignees across both contributors before starting a branch or opening a PR.

- **Allow up to six development PRs, at most three per contributor.** Count every draft and any PR still undergoing implementation, experiments or substantive fixes against its owner.
- **Independent review** allows up to two additional PRs across the repository. Count only completed, non-draft PRs awaiting independent review or merge. If both review slots are full, a completed PR continues to use its owner's development slot.
- **Eight open PRs maximum.** Count each PR once. If review uncovers more development, return the PR to draft and count it against its owner again. Pause new starts until the owner is within the limit. Keep any displaced work and evidence on its existing branch.

Reuse the existing branch for the same outcome. Queue additional outcomes as GitHub issues assigned to the named owner. When there is capacity, start new work from main on `dev/<outcome>` and link the issue from the draft. Keep existing branch names.

Use an outcome in the title, such as “Reduce Nano time to first token”. Assign the PR to its owner. The description should give a reviewer what they need to decide whether the work is complete.

- State the baseline, intended result, scope, dependencies and relevant roadmap IDs.
- Track experiments, implementation, diagnostics, repairs and validation as checklist items and commits on that PR. Keep tested revisions and evidence links when updating the summary.
- Report correctness, timings, resource costs, regressions and rollback against the same control. Record what changed and what remains untested.

An experiment round can finish with a measured negative result. Remove rejected implementations, keep reproducible evidence and explain what to retain. Apply the usual checks and review to the retained changes. A later round needs a distinct question and should refer to the earlier decision.

One contributor writes each branch. The other can test an exact commit in an isolated worktree and send back a result. Agree who submits each job. Share the commit, interface, fixtures, flags and rollback. Preserve branches and receipts when parking work. Check the roadmap before reusing a closed PR, which may never have merged.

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
