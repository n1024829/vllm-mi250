# Working in this repository

Claim a roadmap ID and use one branch from main following [CONTRIBUTING.md](CONTRIBUTING.md). Keep work scoped. Preserve user work, source notices, checkpoint identifiers and lock hashes. Keep root files within the repository allowlist and put dated findings in docs/research. Keep raw evidence outside Git.

Use lazy GPU imports and runtime flags. Reuse common kernels. Add CPU contracts and numerical tests. Run Ruff, the wheel build, pytest --tier cpu and pytest --tier draft_cpu. Run runtime_cpu in the pinned runtime when available. Record uncertainties, success criteria, estimated minutes and rollback before marking ready-gpu.

GPU use is remote and requires explicit approval for each run. Check parity before timing. Report both launch orders, median and spread in the PR. Keep experimental paths opt-in. Require two clean passes and rollback for new models. Follow review and squash merge requirements. Agents may update the roadmap and open draft PRs.

Maintain the [next GPU run plan](docs/plans/next-gpu-run.md) when proposing device work. Link roadmap IDs and record prerequisites, priorities, time estimates, success criteria and fallback steps. After each run, archive the completed plan and results in docs/research, update the [research index](docs/guides/workflow.md) and refresh the plan at the same path. Approval applies to one run only.
