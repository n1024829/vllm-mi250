# Contributing

## Milestones, issues and PRs

Work is organised as GitHub milestones, issues and pull requests.

- A **milestone** is a [roadmap objective](ROADMAP.md#milestones) whose description holds its exit criteria. Milestones have no due dates. GitHub tracks progress from its issues and pull requests.
- An **issue** is the smallest independently reviewable deliverable, with a definition of done, acceptance criteria and at most one milestone. Record scope, non-goals, dependencies and acceptance evidence there. Do not duplicate milestone or roadmap status in the issue. If an outcome needs several increments, split it into separately claimable sub-issues under a parent or tracking issue. A tracking issue is closed only when all its acceptance criteria pass, not by a partial PR.
- A **pull request** implements exactly one issue and closes it with `Closes #N`. Use `Refs #N` only for a parent or tracking issue or other related context, never instead of the closing link. Assign the PR to yourself and set the milestone. Keep it short-lived; land increments behind opt-in flags rather than keeping a multi-week integration PR.

### Work queue

Both contributors and all autonomous sessions use the same states across models. Preserve priority, milestone and unrelated labels. Use at most one of the three status labels on each item.

| State | How to recognise it | Next action |
| --- | --- | --- |
| Available | Unassigned issue with no status label | Check the latest handover and claim it when work starts. |
| Waiting for a GPU | `waiting-for-gpu` on the issue and any draft PR | The next test can run under the current access rules. Include it in automatic scheduling even when another job occupies the node. |
| Blocked | `blocked` with a specific unresolved prerequisite | Link the dependency, missing permission, technical failure or decision and state what will clear it. |
| Active | An operator has claimed the issue | Remove queue labels when resuming. Keep ownership through submission, monitoring and evidence checks. |
| Ready for review | `ready-for-review` on the issue and a non-draft PR | Review the exact revision. Keep completed work out of the experiment queue, including negative results. |

Use `is:issue is:open no:assignee -label:blocked -label:ready-for-review` for available work, including GPU candidates. Check existing branches, PRs and Slurm receipts before claiming. Reuse the same PR. For an eligible GPU candidate, claim and verify ownership immediately before starting work, then follow [Slurm node isolation](#slurm-node-isolation). A queued or running job already has an operator. Never submit a duplicate.

When a dependency finishes or a GPU allocation ends, reassess affected issues and PRs. Before declaring the queue empty, also inspect open `blocked` items and parked drafts. Check the latest evidence and whether the required revision is usable. If a bounded diagnostic can run, name its scope and retain later qualification gates explicitly. Remove stale holds on both records, replace outdated handover text and record the next step. Leave unclaimed work unassigned. Never clear another operator's claim or bypass a failed check, sealed evaluation, retry limit or hardware restriction.

### Starting and pausing work

**An assignee means work is under way.** Create issues unassigned. Use milestones, priorities and dependencies to plan the queue. Leave tracking issues and future steps unassigned when starting a child issue.

1. **Check for overlap.** Read the issue and handover, then check assignees, branches, open PRs and any jobs or receipts. Coordinate with an existing operator before proceeding, even if you share a GitHub account.
2. **Claim just the issue you are starting.** From the checkout, run `python scripts/start_issue.py N` with the issue number as your first step when starting or resuming work. Do this before investigation, edits or GPU submission. The command uses the current GitHub CLI account and repository, adds only your login and verifies the result. If using a fork, set `GH_REPO` to the upstream repository. You can also assign yourself directly on GitHub and refresh to verify.
3. **Verify ownership.** Proceed only when you are the sole assignee on the open issue. GitHub allows concurrent assignments. If two people claim the same issue, stop, agree who continues and have the other contributor remove their own claim. Recheck before pushing. Record dependencies and shared-interface changes on the issue.
4. **Release parked work.** Keep your claim while working, monitoring jobs or following up on review. When you stop work on an open issue, record the branch, revision, evidence, outstanding checks and next step. Apply the [work queue](#work-queue) status and remove yourself from the issue and any parked draft. Leave the issue open and preserve the branch. Whoever resumes claims it then.

### Branches and review

Start from main on `dev/<outcome>` unless the issue names an existing branch. Keep existing branch names. Use an outcome in the title, such as “Reduce Nano time to first token”. Keep roadmap IDs and priorities in the issue body or labels. Recheck against current main before final qualification.

- **Open PRs when they are ready.** Any number of PRs may be open per contributor, including drafts and PRs awaiting hardware. Progress at pace; there is no PR count limit and waiting PRs do not block new work.
- **Keep unfinished PRs in draft.** List the remaining checks. Use the [work queue](#work-queue) to distinguish a scheduling wait from a technical blocker. Keep the issue and PR current when a job starts, finishes or is handed back.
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

1. Pick a model result or a bounded optimisation hypothesis and [claim the issue when starting](#starting-and-pausing-work). Experiments can precede profiling. Follow the [official decoder policy](ROADMAP.md#roadmap). Keep a working baseline and change one variable at a time.
2. Run focused tests and commit locally. An isolated GPU experiment can run before opening a PR or requesting review. Record the exact source used. Push shared checkpoints to the same branch. Use a clean, published revision for final qualification.
3. Inspect actual outputs and Slurm accounting. Repair failures on the same branch. Retry after a relevant change, respecting run-specific limits. Continue independent work while waiting. Prefer existing tools or direct Slurm over new infrastructure.
4. Update one short log with date, commit, job, hardware, image and wheel identity, settings, result and next action. Link durable findings in docs/research where useful. Keep raw logs, credentials, checkpoints and private inputs outside Git. Report failures and narrow coverage honestly.

### Performance experiments

Use one outcome issue, branch and short experiment log for related variants, repairs and negative results. Keep separate deliverables independently reviewable. Reuse the installed worker and existing runners. Keep an exact rollback configuration and identify the strongest qualified control for each workload.

1. **Screen on development inputs.** Declare the workload, changed operation, expected time or memory saving and stop rule. Check dispatch, invariant and numerical requirements under [ADR 0002](docs/decisions/0002-numerical-qualification.md#when-to-time-a-candidate). Report how many requests exercised the change and check fallback separately. Use diagnostic timing to retire changes too small to matter. Leave sealed inputs untouched.
2. **Integrate once per workload.** Test retained changes together in the installed plugin. Attribute interactions with focused comparisons. Keep prefill, short decode, longer decode and concurrent serving results separate. A private graph result alone cannot qualify a configuration.
3. **Qualify the finalist.** Run every required check on the integrated revision, including fresh quality inputs where required, both launch orders, two clean passes and rollback. Keep any stronger per-issue requirements, registered comparisons, retry limits and previous failures. Screening never waives a merge check.

For each comparison record queue wait, allocated GPU-hours (sum allocated GPU count × elapsed hours per allocation, counting each allocation once), failed or retried allocation cost, dispatch coverage, peak memory and the change in request time or capacity. Separate infrastructure failures from numerical and performance results. Mark unavailable counters explicitly. Reuse the [allocation verifier](#mi210-allocation-verification) where applicable and retain independent accounting checks. Automate shared data collection in the runner used by the experiment.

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

Run runtime_cpu in the pinned image when available. Use --tier for collection isolation. Report missing coverage, uncertainties, pass thresholds, rollback and estimated GPU minutes before marking an item `waiting-for-gpu`. Docs-only changes need no GPU.

## GPU access

Submit project GPU jobs, including retries, through `sbatch` on the AMD cluster with **only the MI210 partition** (`--partition=MI210`). Confirm the partition, device count and memory entitlement before launch. Use `srun` only inside the allocation, respect site limits and run exclusively on assigned compute devices. Keep both ranks on one node for the current TP2 studies. Check existing jobs and receipts before submitting. Never wait for MI250, claim MI250 results from MI210, or launch a batch that can route there. Preserve device-specific evidence and defer only the unavailable hardware comparison.

Routine isolated AMD Slurm tests require no per-job approval or separate pre-run review. This supersedes older blanket PR, review and approval instructions for those experiments. Preserve technical prerequisites, pinned images and wheels, checkpoint integrity, resource budgets, stop conditions, process isolation and rollback. Review privileged, shared deployment or access changes separately. Other GPU use, including interactive allocations, other clusters and rentals, still requires explicit per-run approval.

Automatic repairs are permitted within the assigned outcome. On the login host, use at most 16 logical CPUs in total across all sessions. Run at nice +15 or lower priority and obey stricter site limits. Use compute allocations or CI for heavy builds, tests and checkpoint preparation. Keep private data on permitted infrastructure. Verify the installed controller's limits and repair setting. If unsuitable, use the direct development loop without changing shared settings.

### Slurm node isolation

Both contributors must coordinate across all accounts, sessions and models. Keep separate CPU-only and GPU allocations off the same node for their entire lifetimes, including builds, diagnostics and cleanup. CPU work inside the GPU allocation is fine.

1. **Before submission**, check running and pending jobs for both contributors with `squeue`. Include CPU-only jobs and check the nodes available to each partition. Request `sbatch --exclusive` for GPU benchmarks wherever site policy permits. Preserve the approved GPU count, partition and resource budget.
2. **Separate conflicting jobs.** Use disjoint node sets or serialise with `--dependency=afterany:<jobid>[:<jobid>...]` covering every conflicting allocation. Verify the submitted dependency and placement constraints with `scontrol show job`. A queue snapshot alone cannot prevent a later collision. If isolation is unavailable, defer the job. Keep any existing success dependencies in force.
3. **Verify the run.** Check actual placement at startup. Afterwards use `sacct` to compare node lists, start and end times, states and exit codes across allocations, including CPU jobs. Record the job IDs and isolation evidence on the PR. Reject overlapping or unverifiable runs as evidence of isolated performance.

If a job receives SIGKILL within a few seconds of another allocation ending on the same node, flag a **suspected infrastructure failure**. Record the time gap and check for timeout, memory and cancellation evidence. Timing alone cannot identify the cause. Keep the original failure and partial records separate.

Where the run protocol permits, changing to verified isolation is sufficient for a fresh retry. Record the placement change before submission. Restart from clean workers and caches with the same revision, inputs, settings, numerical checks, timing criteria, stop conditions and rollback. Never pool interrupted samples, retry a numerical failure on this basis or bypass a retry limit or sealed evaluation.

#### MI210 allocation verification

For fresh exclusive single-GPU Nano runs on a 64-CPU node, use [the interval check](scripts/slurm_isolation.py) in both the receipt reader and independent audit. Pin its revision and the adapter before submission. Keep the startup, queue, receipt, hash and experiment checks. Run `python -m pytest --tier cpu tests/cpu/test_slurm_isolation.py` and the local fault suite first.

- Save the original all-user, all-partition queue and allocation snapshots, including CPU jobs, earlier starts and retained terminal rows. Use the full accounting window and an independent fresh query. Verify visibility, command success, cluster, time zone and completeness. Expand node lists with Slurm. Match each allocated queue row uniquely to accounting by job, partition, state, actual start and nodes, plus actual end for terminal rows. Stop on ambiguity, truncation, requeues, unsupported rows or missing evidence. Never infer separation from queue disappearance.
- Import `Allocation` and `verify_isolation` from `scripts.slurm_isolation`. Build the expected successful target independently from the verified receipt. Pass both complete post-run accounting snapshots to `verify_isolation(target, recorded, audit)` as sequences of allocations before deduplication. Use decimal job ID strings, canonical expanded node tuples, actual UTC epoch seconds, full state, exit code and allocated CPU and GPU counts. Require explicit evidence for zero GPUs. A pending job has empty placement and no actual times, exit or resources. A running job has no actual end or final exit. Never use submit, eligible or predicted times.
- Require the unique target in both snapshots. Every other allocation sharing a node must end strictly before the target starts or start strictly after it ends. A pending record must resolve in the audit. Count the whole recorded second for a separate failed CPU-only job on that node with nonzero exit status and equal start and end. Reject all other nonpositive durations. Touching seconds fail.
- Stop on any exception or disagreement. Preserve both snapshots and the original verdict. Never rescore a stopped run with a revised verifier. A fresh attempt requires its own registration within the existing limits.

## Review and merge

For each ready PR, the contributor chooses one independent model reviewer. Use a separate session that did not implement the change. Any model or tool is eligible, including a Codex subagent such as Sol or Terra. No specific GitHub account is required. If no independent reviewer is available, leave review pending.

Give the reviewer the base, head SHA and evidence. Ask for a read-only review of the diff, tests, qualification and rollback. Record the reviewer, head SHA, findings and explicit verdict (accept or request changes) in the PR description or a comment. Resolve blockers and have the same reviewer check any updated head before merge. Acceptance by the independent reviewer satisfies the independent review step. It does not grant GitHub approval, waive branch protections or authorise a merge.

Require the CPU, draft, lint, import, build, hygiene and pinned API checks plus one reviewer before squash merge. Follow [GPU qualification before merge](AGENTS.md#gpu-qualification-before-merge). For performance claims compare matched inputs, pass the applicable [numerical checks](docs/decisions/0002-numerical-qualification.md) first and report both launch orders, medians, spread, regressions and rollback. Label any earlier timing diagnostic. Keep main wheel-buildable. Separate mechanical moves, numerical changes and formatting.

For a formatting-only or move-only PR, add the full SHA of the resulting squash commit on main to `.git-blame-ignore-revs` in the next relevant outcome PR. Include a comment describing the change. Leave mixed commits visible so blame retains functional changes. Verify the file with `git blame --ignore-revs-file .git-blame-ignore-revs -- CONTRIBUTING.md`.

New models need architecture, locked weights, tokenizer, precision, a CPU oracle, speculative status and a model page. Keep serving disabled until two clean GPU passes and rollback. Start with common kernels. Model-specific fusion may be explored speculatively. Measure its effect before recommending adoption. Preserve numerical bounds and put experiments behind explicit flags. Change defaults only after qualification.
