# Working in this repository

Claim a roadmap ID and use one branch from main following [CONTRIBUTING.md](CONTRIBUTING.md). Keep work scoped. Preserve user work, source notices, checkpoint identifiers and lock hashes. Keep root files within the repository allowlist and put dated findings in docs/research. Keep raw evidence outside Git.

Read the relevant [architecture decision records](docs/decisions/README.md) before proposing or implementing architectural changes. For weight formats and conversion, follow [ADR 0001](docs/decisions/0001-preserve-publisher-precision.md). If new evidence warrants revisiting a decision, link the record and explain what changed.

Use lazy GPU imports and runtime flags. Reuse common kernels. Add CPU contracts and numerical tests. Run Ruff, the wheel build, pytest --tier cpu and pytest --tier draft_cpu. Run runtime_cpu in the pinned runtime when available. Record uncertainties, success criteria, estimated minutes and rollback before marking ready-gpu.

GPU use is remote and requires explicit approval for each run. Check parity before timing. Report both launch orders, median and spread in the PR. Keep experimental paths opt-in. Require two clean passes and rollback for new models. Follow review and squash merge requirements. Agents may update the roadmap and open draft PRs.
