# Contributing

Claim an ID in [ROADMAP.md](ROADMAP.md) and branch from main. Use one item per branch with feat/<id>-<slug>, perf/<id>-<slug>, fix/<id>-<slug>, docs/<slug> or models/<name>/<slug>. Agents can claim work, maintain the roadmap and open draft PRs. Keep results, checkpoints and private inputs outside Git.

## Before review

Use Python 3.11 or later. Install CPU PyTorch first for draft tests. From the checkout run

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

Agents have standing approval for all project GPU batch jobs submitted with `sbatch` on the AMD cluster. Submit tests, benchmarks, profiling runs, job arrays and retries as needed without asking the user again. This includes `srun` steps within those jobs. The project sets no cap on job count or cumulative GPU time.

Respect site policy, quotas and Slurm limits. Use only the GPUs assigned to the job. Never run GPU workloads on login nodes. Obtain explicit approval for each GPU run outside this scope, including interactive allocations, other clusters and paid rentals.

For covered jobs, this policy supersedes per-run approval requests in older research notes and runbooks. Keep required run IDs, evidence checks, timeouts and stop conditions. The [pre-test branch and draft PR requirements](AGENTS.md#gpu-qualification-before-merge) still apply.

Use the pinned image and wheel. Check correctness first, then compare matched inputs in both launch orders. Report median, spread, hardware, profile flags, rejected alternatives and remaining uncertainties. Link dated evidence in the PR.

## Review and merge

Require the CPU, draft, lint, import, build, hygiene and pinned API checks plus one reviewer before squash merge. Require GPU evidence for device claims and production changes. Keep main wheel-buildable. Separate mechanical moves, numerical changes and formatting.

For a formatting-only or move-only PR, add the full SHA of the resulting squash commit on main to `.git-blame-ignore-revs` in a follow-up PR. Include a comment describing the change. Leave mixed commits visible so blame retains functional changes. Verify the file with `git blame --ignore-revs-file .git-blame-ignore-revs -- CONTRIBUTING.md`.

New models need architecture, locked weights, tokenizer, precision, a CPU oracle, speculative status and a model page. Keep serving disabled until two clean GPU passes and rollback. Start with common kernels. Document a measured gap for model-specific fusion. Preserve numerical bounds and put experiments behind explicit flags. Change defaults only after qualification.
